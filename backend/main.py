"""
FastAPI Main Application for the AI Resume Analyzer.

Security posture:
- Authentication (JWT + bcrypt) with per-user data scoping.
- Rate limiting and Gemini cost controls.
- Upload signature/MIME/size validation; encrypted/malformed handling.
- Raw resume content is stored only when STORE_RAW_RESUME is explicitly enabled.
- Generic client-facing errors; secrets and resume contents are never logged.
"""

import os
import sys
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.config import settings, validate_settings, ConfigError
from backend.database import (
    init_db, get_db, Analysis, Finding, JobDescription, User, dumps, loads, utcnow,
)
from backend.schemas import (
    AnalysisResponse,
    AnalysisListItem,
    BatchAnalysisItem,
    SectionScores,
    SkillGapAnalysis,
    BulletRewrite,
    RegisterRequest,
    LoginRequest,
    TokenResponse,
    UserResponse,
)
from backend.extractor import extract_text_from_upload
from backend.ats_engine import ats_engine
from backend.gemini_analyzer import (
    analyze_resume_with_gemini,
    GeminiAnalysisError,
    GeminiRateLimitError,
    GeminiTimeoutError,
    get_usage_stats,
)
from backend.hybrid_matcher import hybrid_matcher
from backend.report import build_report_data, render_report
from backend.security import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user,
    require_auth,
    rate_limiter,
    client_key,
    cost_limiter,
)

# ---------------------------------------------------------------------------
# Logging (metadata only -- never resume text or secrets)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=settings.log_level,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("resume_ai")

MAX_RESUME_TEXT_CHARS = settings.max_resume_chars
MAX_JD_CHARS = settings.max_jd_chars


def _remove_analyses(db: Session, records: list[Analysis]) -> None:
    """Remove linked job text only when its last reference has gone."""
    linked = {(row.user_id, row.job_description_id) for row in records
              if row.job_description_id is not None}
    for record in records:
        db.delete(record)
    db.flush()
    for owner, job_id in linked:
        db.query(JobDescription).filter(
            JobDescription.id == job_id,
            JobDescription.user_id == owner,
            ~JobDescription.analyses.any(),
        ).delete(synchronize_session=False)


def purge_expired() -> int:
    """Delete analyses older than RETENTION_DAYS (0 = disabled). Returns count."""
    if settings.retention_days <= 0:
        return 0
    cutoff = utcnow() - timedelta(days=settings.retention_days)
    # Import here to avoid a circular import at module load.
    from backend.database import SessionLocal
    db = SessionLocal()
    try:
        expired = db.query(Analysis).filter(Analysis.created_at < cutoff).all()
        _remove_analyses(db, expired)
        db.commit()
        if expired:
            logger.info("retention purge removed %d analyses older than %d days",
                        len(expired), settings.retention_days)
        return len(expired)
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        validate_settings(settings)
    except ConfigError as e:
        logger.error("Configuration error: %s", e)
        raise
    init_db()
    purge_expired()
    logger.info("Startup complete; database initialised.")
    yield
    logger.info("Shutdown complete.")


app = FastAPI(
    title="AI Resume Analyzer API",
    description="Hybrid resume analyzer: FastAPI + TF-IDF ATS + optional Gemini structured analysis.",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)


# ---------------------------------------------------------------------------
# Security headers middleware
# ---------------------------------------------------------------------------
@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    if settings.is_production:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


# ---------------------------------------------------------------------------
# Rate limiting middleware (per client IP)
# ---------------------------------------------------------------------------
@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    if settings.rate_limit_enabled and request.url.path.startswith("/api/") \
            and request.url.path not in ("/api/health",):
        if not rate_limiter.allow(client_key(request)):
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Please slow down."},
            )
    return await call_next(request)


# ---------------------------------------------------------------------------
# Error handlers (generic messages; details logged server-side only)
# ---------------------------------------------------------------------------
@app.exception_handler(GeminiRateLimitError)
async def gemini_rate_limit_handler(request: Request, exc: GeminiRateLimitError):
    logger.error("Gemini rate limit on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=429, content={"detail": "AI analysis is busy. Try again shortly."})


@app.exception_handler(GeminiTimeoutError)
async def gemini_timeout_handler(request: Request, exc: GeminiTimeoutError):
    logger.error("Gemini timeout on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=504, content={"detail": "AI analysis timed out. Please retry."})


@app.exception_handler(GeminiAnalysisError)
async def gemini_error_handler(request: Request, exc: GeminiAnalysisError):
    logger.error("Gemini analysis error on %s: %s", request.url.path, exc)
    return JSONResponse(status_code=502, content={"detail": "AI analysis failed. Please try again later."})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s: %s", request.url.path, type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


def _validate_lengths(resume_text: str, job_description: Optional[str]) -> None:
    if resume_text and len(resume_text) > MAX_RESUME_TEXT_CHARS:
        raise HTTPException(status_code=413, detail=f"Resume text exceeds {MAX_RESUME_TEXT_CHARS} characters.")
    if job_description and len(job_description) > MAX_JD_CHARS:
        raise HTTPException(status_code=413, detail=f"Job description exceeds {MAX_JD_CHARS} characters.")


def _charge_gemini(user: User) -> None:
    """Enforce Gemini cost caps. No-op when Gemini is not configured (demo)."""
    if not settings.gemini_configured():
        return
    if not cost_limiter.check_and_charge(user.id):
        logger.warning("gemini cost cap hit user=%s", user.id)
        raise HTTPException(status_code=429, detail="AI analysis quota reached. Please try again later.")


# ---------------------------------------------------------------------------
# Auth endpoints
# ---------------------------------------------------------------------------
@app.post("/api/auth/register", response_model=TokenResponse)
def register(payload: RegisterRequest, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    if db.query(User).filter(User.email == email).first():
        # Generic message to avoid account enumeration.
        raise HTTPException(status_code=400, detail="Registration could not be completed.")
    try:
        user = User(email=email, password_hash=hash_password(payload.password), is_active=True)
    except ValueError:
        raise HTTPException(status_code=400, detail="Password does not meet requirements.")
    db.add(user)
    db.commit()
    db.refresh(user)
    return TokenResponse(access_token=create_access_token(user.id),
                         expires_in=settings.access_token_expire_minutes * 60)


@app.post("/api/auth/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)):
    email = payload.email.strip().lower()
    user = db.query(User).filter(User.email == email, User.is_active.is_(True)).first()
    # Always run a verify to reduce timing/enumeration signal.
    ok = verify_password(payload.password, user.password_hash) if user else False
    if not user or not ok:
        raise HTTPException(status_code=401, detail="Invalid credentials.")
    return TokenResponse(access_token=create_access_token(user.id),
                         expires_in=settings.access_token_expire_minutes * 60)


@app.get("/api/auth/me", response_model=UserResponse)
def me(user: User = Depends(get_current_user)):
    return UserResponse(id=user.id, email=user.email)


# ---------------------------------------------------------------------------
# Public metadata endpoints (no secrets, no content)
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "gemini_api_configured": settings.gemini_configured(),
        "demo_mode_allowed": settings.allow_demo_mode,
        "model": settings.gemini_model,
        "auth_required": settings.auth_required,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/gemini/usage")
def gemini_usage(user: User = Depends(require_auth)):
    """Cumulative Gemini API/token usage (aggregate counts only, no secrets). Requires auth."""
    return {"usage": get_usage_stats(), "model": settings.gemini_model}


@app.get("/api/sample")
def get_sample_data():
    sample_jd_path = os.path.join(BASE_DIR, "data", "job_description.txt")
    sample_resume_path = os.path.join(BASE_DIR, "data", "resumes", "resume1.txt")
    jd_text = ""
    resume_text = ""
    if os.path.exists(sample_jd_path):
        with open(sample_jd_path, "r", encoding="utf-8") as f:
            jd_text = f.read()
    if os.path.exists(sample_resume_path):
        with open(sample_resume_path, "r", encoding="utf-8") as f:
            resume_text = f.read()
    return {
        "job_title": "Senior Software Engineer",
        "job_description": jd_text,
        "resume_name": "resume1.txt",
        "resume_text": resume_text,
    }


# ---------------------------------------------------------------------------
# Analysis endpoints (authenticated + user-scoped)
# ---------------------------------------------------------------------------
@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_resume(
    file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
    job_description: Optional[str] = Form(None),
    job_title: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Analyze a resume against an optional job description (user-scoped)."""
    extracted_text = ""
    filename = "pasted_resume.txt"

    if file is not None:
        extraction = await extract_text_from_upload(file)
        extracted_text = extraction.text
        filename = extraction.filename
        extraction_warnings = extraction.warnings
    elif resume_text and resume_text.strip():
        extracted_text = resume_text.strip()
        filename = "pasted_resume.txt"
        extraction_warnings = None
    else:
        raise HTTPException(status_code=400, detail="Please upload a resume (PDF/DOCX/TXT) or paste resume text.")

    _validate_lengths(extracted_text, job_description)
    _charge_gemini(user)

    has_jd = bool(job_description and job_description.strip())
    logger.info("analyze start user=%s file=%s resume_len=%d has_jd=%s",
                user.id, filename, len(extracted_text), has_jd)

    ats_result = {"ats_percentage": None, "matched_terms": []}
    if has_jd:
        ats_result = ats_engine.compute_ats_match(extracted_text, job_description)
    ats_pct = ats_result.get("ats_percentage")

    gemini_data = await analyze_resume_with_gemini(
        resume_text=extracted_text,
        job_description=job_description,
        job_title=job_title,
    )

    demo_mode = bool(gemini_data.get("demo_mode", False))
    scoring_method = gemini_data.get("scoring_method") or (
        "demo_heuristic_average" if demo_mode else "gemini_structured"
    )

    # Persist keyword/semantic signals for the downloadable report (best-effort).
    keyword_match = ats_pct
    semantic_match = None
    semantic_whole_doc = None
    if has_jd:
        try:
            _hybrid = hybrid_matcher.match(extracted_text, job_description)
            keyword_match = _hybrid.get("keyword_match", ats_pct)
            semantic_match = _hybrid.get("semantic_match")
            semantic_whole_doc = _hybrid.get("semantic_whole_doc")
        except Exception as e:  # noqa: BLE001
            logger.warning("hybrid signals unavailable for report: %s", type(e).__name__)

    jd_record = None
    if has_jd:
        jd_record = JobDescription(user_id=str(user.id), title=job_title or "Job Description",
                                   text=job_description.strip())
        db.add(jd_record)
        db.flush()

    skill_gaps = gemini_data.get("skill_gaps", {})
    analysis_record = Analysis(
        user_id=str(user.id),
        file_name=filename,
        job_description_id=jd_record.id if jd_record else None,
        score=gemini_data["overall_score"],
        ats_score=ats_pct,
        keyword_match=keyword_match,
        semantic_match=semantic_match,
        semantic_whole_doc=semantic_whole_doc,
        summary=gemini_data["summary"],
        section_scores=dumps(gemini_data.get("section_scores")),
        key_strengths=dumps(gemini_data.get("key_strengths", [])),
        recommended_skills=dumps(skill_gaps.get("recommended_skills", [])),
        demo_mode=demo_mode,
        message=gemini_data.get("message"),
        scoring_method=scoring_method,
        raw_resume_text=extracted_text[:8000] if settings.store_raw_resume else None,
    )
    db.add(analysis_record)
    db.flush()

    for rw in gemini_data.get("bullet_rewrites", []):
        db.add(Finding(
            analysis_id=analysis_record.id,
            type="weak_bullet",
            section=rw.get("section", "Experience"),
            text=rw.get("original", ""),
            suggestion=f"{rw.get('rewrite', '')} || REASON: {rw.get('reason', '')}",
        ))

    for sk in skill_gaps.get("matched_skills", []):
        db.add(Finding(analysis_id=analysis_record.id, type="skill_matched", section="Skills", text=sk))

    for sk in skill_gaps.get("missing_skills", []):
        db.add(Finding(
            analysis_id=analysis_record.id,
            type="skill_missing",
            section="Skills",
            text=sk,
            suggestion=f"Consider gaining demonstrable experience with {sk}",
        ))

    db.commit()
    db.refresh(analysis_record)

    logger.info("analyze done user=%s id=%s score=%s ats=%s demo=%s",
                user.id, analysis_record.id, analysis_record.score, ats_pct, demo_mode)

    judged = "demo_heuristic" if demo_mode else "llm_judgment"
    score_provenance = {
        "overall_score": {
            "value": gemini_data["overall_score"],
            "source": judged,
            "note": ("Heuristic demo average of real signals; not an AI assessment." if demo_mode
                     else "Generated by the LLM; not mathematically verified."),
        },
        "section_scores": {
            "source": judged,
            "note": ("Heuristic demo sub-scores." if demo_mode
                     else "LLM-generated judgments; not mathematically verified."),
        },
        "ats_score": {
            "value": ats_pct,
            "source": "measured",
            "note": "TF-IDF cosine similarity(resume, JD) * 100.",
        } if ats_pct is not None else None,
        "note": ("Measured = computed mathematically from text. LLM judgment = generated by the model "
                 "and not mathematically verified. Demo = heuristic preview."),
    }

    return AnalysisResponse(
        id=analysis_record.id,
        file_name=filename,
        overall_score=gemini_data["overall_score"],
        ats_score=ats_pct,
        semantic_match=semantic_match,
        semantic_whole_doc=semantic_whole_doc,
        summary=gemini_data["summary"],
        key_strengths=gemini_data.get("key_strengths", []),
        section_scores=SectionScores(**gemini_data["section_scores"]),
        skill_gaps=SkillGapAnalysis(**gemini_data["skill_gaps"]),
        bullet_rewrites=[BulletRewrite(**rw) for rw in gemini_data.get("bullet_rewrites", [])],
        raw_resume_text=extracted_text if settings.store_raw_resume else None,
        created_at=analysis_record.created_at.strftime("%b %d, %Y %I:%M %p"),
        demo_mode=demo_mode,
        message=gemini_data.get("message"),
        scoring_method=scoring_method,
        usage=gemini_data.get("usage"),
        prompt_injection_detected=gemini_data.get("prompt_injection_detected"),
        score_provenance=score_provenance,
        extraction_warnings=extraction_warnings,
    )


@app.post("/api/hybrid-match")
async def hybrid_match(
    file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
    job_description: str = Form(...),
    user: User = Depends(get_current_user),
):
    """
    Hybrid job-suitability matching (TF-IDF + skills + semantic + experience).
    A job-suitability heuristic, NOT a real ATS score or a quality measure.
    """
    extracted_text = ""
    extraction_warnings = None
    if file is not None:
        extraction = await extract_text_from_upload(file)
        extracted_text = extraction.text
        extraction_warnings = extraction.warnings
    elif resume_text and resume_text.strip():
        extracted_text = resume_text.strip()
    else:
        raise HTTPException(status_code=400, detail="Provide a resume file or resume_text.")

    if not job_description or not job_description.strip():
        raise HTTPException(status_code=400, detail="A job description is required.")
    _validate_lengths(extracted_text, job_description)

    logger.info("hybrid-match start user=%s resume_len=%d jd_len=%d", user.id, len(extracted_text), len(job_description))
    try:
        result = hybrid_matcher.match(extracted_text, job_description)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    logger.info("hybrid-match done user=%s overall=%s semantic_available=%s",
                user.id, result["overall_job_match"], result["semantic_available"])
    return result


@app.post("/api/analyze-batch", response_model=List[BatchAnalysisItem])
async def analyze_batch(
    files: List[UploadFile] = File(...),
    job_description: str = Form(...),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Recruiter batch mode: score and rank multiple resumes against one JD.

    Ranking uses the deterministic hybrid score (TF-IDF + skills + semantic +
    experience), never the Gemini LLM score. Gemini's overall_score is
    displayed separately and clearly labelled as an LLM-generated judgment.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided for batch analysis.")
    if len(files) > settings.max_batch_files:
        raise HTTPException(status_code=413, detail=f"At most {settings.max_batch_files} files per batch.")
    if not job_description or not job_description.strip():
        raise HTTPException(status_code=400, detail="A job description is required for batch analysis.")
    if len(job_description) > MAX_JD_CHARS:
        raise HTTPException(status_code=413, detail=f"Job description exceeds {MAX_JD_CHARS} characters.")

    results: List[BatchAnalysisItem] = []
    for file in files:
        hybrid_score: Optional[int] = None
        gemini_score: Optional[int] = None
        summary = ""
        top_skills: List[str] = []
        matched_count = 0
        missing_count = 0
        extraction_warnings = None
        err: Optional[str] = None

        try:
            text, filename = await extract_text_from_upload(file)
            extraction_warnings = None
            _validate_lengths(text, None)

            # --- Deterministic hybrid score (used for ranking) ---
            try:
                hybrid_res = hybrid_matcher.match(text, job_description)
                hybrid_score = int(round(hybrid_res.get("overall_job_match", 0) or 0))
                gaps = hybrid_res.get("skill_gaps", {}) or {}
                matched_count = len(gaps.get("matched_skills", []))
                missing_count = len(gaps.get("missing_skills", []))
                top_skills = gaps.get("matched_skills", [])[:5]
            except Exception as e:  # noqa: BLE001
                logger.warning("hybrid match failed user=%s file=%s: %s",
                               user.id, file.filename, type(e).__name__)

            # --- Gemini assessment (LLM judgment, not used for ranking) ---
            try:
                _charge_gemini(user)
                gemini_res = await analyze_resume_with_gemini(text, job_description)
                gemini_score = int(gemini_res.get("overall_score", 0) or 0)
                if not summary:
                    summary = gemini_res.get("summary", "")
                if not top_skills:
                    gaps = gemini_res.get("skill_gaps", {}) or {}
                    top_skills = gaps.get("matched_skills", [])[:5]
                    matched_count = len(gaps.get("matched_skills", []))
                    missing_count = len(gaps.get("missing_skills", []))
            except GeminiAnalysisError as e:
                logger.warning("gemini analysis failed user=%s file=%s: %s",
                               user.id, file.filename, e)
                # Gemini failure is NOT fatal; hybrid score still available.
                if not summary:
                    summary = "AI analysis unavailable."
            except Exception as e:  # noqa: BLE001
                logger.warning("gemini analysis error user=%s file=%s: %s",
                               user.id, file.filename, type(e).__name__)
                if not summary:
                    summary = "AI analysis unavailable."

            ats_res = ats_engine.compute_ats_match(text, job_description)

            results.append(BatchAnalysisItem(
                file_name=filename,
                hybrid_score=hybrid_score,
                gemini_score=gemini_score,
                score_source="hybrid_deterministic" if hybrid_score is not None else "gemini_llm",
                ats_score=ats_res.get("ats_percentage"),
                summary=summary,
                top_skills=top_skills,
                matched_skills_count=matched_count,
                missing_skills_count=missing_count,
                error=None,
                extraction_warnings=extraction_warnings,
            ))
        except HTTPException:
            raise
        except Exception as e:  # noqa: BLE001
            logger.error("batch item failed user=%s file=%s: %s",
                         user.id, file.filename, type(e).__name__)
            results.append(BatchAnalysisItem(
                file_name=file.filename or "unknown",
                hybrid_score=None,
                gemini_score=None,
                score_source=None,
                ats_score=None,
                summary="Processing error.",
                top_skills=[],
                matched_skills_count=0,
                missing_skills_count=0,
                error="Processing error.",
                extraction_warnings=None,
            ))

    # Deterministic ranking: hybrid score descending, then filename ascending.
    # Items without a hybrid score sink below scored items; errors rank last.
    def _sort_key(item: BatchAnalysisItem):
        # Error items always last.
        if item.error:
            return (2, item.file_name)
        # Items with hybrid score rank by hybrid score desc, then filename.
        if item.hybrid_score is not None:
            return (0, -item.hybrid_score, item.file_name)
        # Items with only Gemini score rank below hybrid-scored items.
        if item.gemini_score is not None:
            return (1, -item.gemini_score, item.file_name)
        # No score at all -> bottom.
        return (2, item.file_name)

    results.sort(key=_sort_key)
    for idx, item in enumerate(results, start=1):
        item.rank = idx
    return results


# ---------------------------------------------------------------------------
# History endpoints (authenticated + user-scoped)
# ---------------------------------------------------------------------------
@app.get("/api/history", response_model=List[AnalysisListItem])
def get_history(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """List the authenticated user's analyses (most recent first)."""
    records = (
        db.query(Analysis)
        .filter(Analysis.user_id == str(user.id))
        .order_by(Analysis.created_at.desc())
        .limit(50)
        .all()
    )
    return [
        AnalysisListItem(
            id=r.id,
            file_name=r.file_name,
            score=r.score,
            ats_score=r.ats_score,
            created_at=r.created_at.strftime("%b %d, %Y %I:%M %p"),
            summary=r.summary,
            job_title=(r.job_desc.title if r.job_desc else None),
        )
        for r in records
    ]


@app.get("/api/history/{analysis_id}", response_model=AnalysisResponse)
def get_analysis_detail(analysis_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Retrieve a stored analysis owned by the authenticated user."""
    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == str(user.id))
        .first()
    )
    if not record:
        # Do not disclose existence of other users' records.
        raise HTTPException(status_code=404, detail="Analysis record not found.")

    findings = db.query(Finding).filter(Finding.analysis_id == analysis_id).all()

    rewrites: List[BulletRewrite] = []
    matched_skills: List[str] = []
    missing_skills: List[str] = []

    for f in findings:
        if f.type == "weak_bullet":
            parts = f.suggestion.split(" || REASON: ") if f.suggestion else ["", ""]
            rewrites.append(BulletRewrite(
                original=f.text,
                rewrite=parts[0],
                reason=parts[1] if len(parts) > 1 else "",
                section=f.section or "Experience",
            ))
        elif f.type == "skill_matched":
            matched_skills.append(f.text)
        elif f.type == "skill_missing":
            missing_skills.append(f.text)

    section_scores = loads(record.section_scores) or {
        "impact_and_metrics": record.score,
        "skills_alignment": record.score,
        "structure_and_formatting": record.score,
        "role_relevance": record.score,
    }
    key_strengths = loads(record.key_strengths) or []
    recommended = loads(record.recommended_skills) or []

    return AnalysisResponse(
        id=record.id,
        file_name=record.file_name,
        overall_score=record.score,
        ats_score=record.ats_score,
        semantic_match=record.semantic_match,
        semantic_whole_doc=record.semantic_whole_doc,
        summary=record.summary or "Resume analysis record.",
        key_strengths=key_strengths,
        section_scores=SectionScores(**section_scores),
        skill_gaps=SkillGapAnalysis(
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            recommended_skills=recommended,
        ),
        bullet_rewrites=rewrites,
        raw_resume_text=record.raw_resume_text,
        created_at=record.created_at.strftime("%b %d, %Y %I:%M %p"),
        demo_mode=bool(record.demo_mode),
        message=record.message,
        scoring_method=record.scoring_method,
    )


@app.get("/api/history/{analysis_id}/report.pdf")
def download_report(analysis_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Render a professional PDF report from the stored analysis (user-scoped)."""
    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == str(user.id))
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    findings = db.query(Finding).filter(Finding.analysis_id == analysis_id).all()
    data = build_report_data(record, findings)
    pdf = render_report(data)
    logger.info("report generated user=%s id=%s bytes=%d", user.id, analysis_id, len(pdf))
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="resume-report-{analysis_id}.pdf"'},
    )


@app.delete("/api/history/{analysis_id}")
def delete_analysis(analysis_id: int, db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Delete one of the authenticated user's analyses and its findings."""
    record = (
        db.query(Analysis)
        .filter(Analysis.id == analysis_id, Analysis.user_id == str(user.id))
        .first()
    )
    if not record:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    _remove_analyses(db, [record])
    db.commit()
    logger.info("deleted analysis user=%s id=%s", user.id, analysis_id)
    return {"status": "success", "message": f"Deleted analysis #{analysis_id}"}


@app.delete("/api/history")
def clear_history(db: Session = Depends(get_db), user: User = Depends(get_current_user)):
    """Delete all analyses belonging to the authenticated user."""
    records = db.query(Analysis).filter(Analysis.user_id == str(user.id)).all()
    _remove_analyses(db, records)
    db.commit()
    logger.info("cleared history user=%s count=%d", user.id, len(records))
    return {"status": "success", "deleted": len(records)}


_FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")
if os.path.isdir(_FRONTEND_DIST):
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse

    _ASSETS_DIR = os.path.join(_FRONTEND_DIST, "assets")
    if os.path.isdir(_ASSETS_DIR):
        app.mount("/assets", StaticFiles(directory=_ASSETS_DIR), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        dist_root = os.path.realpath(_FRONTEND_DIST)
        candidate = os.path.realpath(os.path.join(dist_root, full_path)) if full_path else ""
        if candidate and candidate.startswith(dist_root + os.sep) and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(os.path.join(dist_root, "index.html"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)