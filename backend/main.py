"""
FastAPI Main Application for AI Resume Analyzer.
Connects:
- Document extraction (PDF / DOCX / TXT)
- ATS Keyword Engine (TF-IDF & Cosine Similarity from src/)
- Gemini AI Deep Analysis (Structured JSON scoring, skill gaps, weak bullet STAR rewrites)
- SQLite / PostgreSQL persistence via SQLAlchemy
"""

import os
import sys
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to sys.path
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from backend.database import init_db, get_db, Analysis, Finding, JobDescription
from backend.schemas import (
    AnalysisResponse,
    AnalysisListItem,
    BatchAnalysisItem,
    SectionScores,
    SkillGapAnalysis,
    BulletRewrite
)
from backend.extractor import extract_text_from_upload
from backend.ats_engine import ats_engine
from backend.gemini_analyzer import analyze_resume_with_gemini

app = FastAPI(
    title="AI Resume Analyzer API",
    description="Full-stack AI Resume Analyzer powered by Gemini API, FastAPI, and Classical ATS TF-IDF matching",
    version="2.0.0"
)

# Enable CORS for React frontend (Vite port 5173, Next.js port 3000, etc.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/api/health")
def health_check():
    gemini_key = os.getenv("GEMINI_API_KEY")
    has_key = bool(gemini_key and gemini_key.strip() and gemini_key != "YOUR_GEMINI_API_KEY")
    return {
        "status": "healthy",
        "gemini_api_configured": has_key,
        "model": os.getenv("GEMINI_MODEL", "gemini-4-hydrogen"),
        "timestamp": datetime.utcnow().isoformat()
    }


@app.get("/api/sample")
def get_sample_data():
    """Returns bundled sample job description and resume for instant testing."""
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
        "resume_text": resume_text
    }


@app.post("/api/analyze", response_model=AnalysisResponse)
async def analyze_resume(
    file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
    job_description: Optional[str] = Form(None),
    job_title: Optional[str] = Form(None),
    db: Session = Depends(get_db)
):
    """
    Main endpoint: Uploads and analyzes a resume against an optional job description.
    Returns:
    - Overall score (0-100) & section breakdown
    - ATS keyword match percentage & top matched terms
    - Skill gaps (matched vs missing)
    - Before/after rewrites for the 3 weakest bullet points
    - Recruiter summary & strengths
    """
    extracted_text = ""
    filename = "pasted_resume.txt"

    if file:
        extracted_text, filename = await extract_text_from_upload(file)
    elif resume_text and resume_text.strip():
        extracted_text = resume_text.strip()
        filename = "pasted_resume.txt"
    else:
        raise HTTPException(status_code=400, detail="Please upload a resume file (PDF/DOCX) or paste resume text.")

    # 1. Compute Classical ATS TF-IDF match (if job description provided)
    ats_result = {"ats_percentage": None, "matched_terms": []}
    if job_description and job_description.strip():
        ats_result = ats_engine.compute_ats_match(extracted_text, job_description)

    # 2. Deep Gemini Reasoning & Analysis
    gemini_data = await analyze_resume_with_gemini(
        resume_text=extracted_text,
        job_description=job_description,
        job_title=job_title
    )

    # Blend ATS score into final output if available
    ats_pct = ats_result.get("ats_percentage")

    # 3. Store in Database
    # Save job description if provided
    jd_record = None
    if job_description and job_description.strip():
        jd_record = JobDescription(
            title=job_title or "Job Description",
            text=job_description.strip()
        )
        db.add(jd_record)
        db.flush()

    analysis_record = Analysis(
        file_name=filename,
        job_description_id=jd_record.id if jd_record else None,
        score=gemini_data["overall_score"],
        ats_score=ats_pct,
        summary=gemini_data["summary"],
        raw_resume_text=extracted_text[:8000]
    )
    db.add(analysis_record)
    db.flush()

    # Save findings (bullet rewrites, skills, strengths)
    for rw in gemini_data.get("bullet_rewrites", []):
        db.add(Finding(
            analysis_id=analysis_record.id,
            type="weak_bullet",
            section=rw.get("section", "Experience"),
            text=rw.get("original", ""),
            suggestion=f"{rw.get('rewrite', '')} || REASON: {rw.get('reason', '')}"
        ))

    skill_gaps = gemini_data.get("skill_gaps", {})
    for sk in skill_gaps.get("matched_skills", []):
        db.add(Finding(
            analysis_id=analysis_record.id,
            type="skill_matched",
            section="Skills",
            text=sk,
            suggestion=None
        ))

    for sk in skill_gaps.get("missing_skills", []):
        db.add(Finding(
            analysis_id=analysis_record.id,
            type="skill_missing",
            section="Skills",
            text=sk,
            suggestion=f"Recommend adding demonstrable projects or certifications in {sk}"
        ))

    db.commit()
    db.refresh(analysis_record)

    return AnalysisResponse(
        id=analysis_record.id,
        file_name=filename,
        overall_score=gemini_data["overall_score"],
        ats_score=ats_pct,
        summary=gemini_data["summary"],
        key_strengths=gemini_data.get("key_strengths", []),
        section_scores=SectionScores(**gemini_data["section_scores"]),
        skill_gaps=SkillGapAnalysis(**gemini_data["skill_gaps"]),
        bullet_rewrites=[BulletRewrite(**rw) for rw in gemini_data.get("bullet_rewrites", [])],
        raw_resume_text=extracted_text,
        created_at=analysis_record.created_at.strftime("%b %d, %Y %I:%M %p"),
        demo_mode=gemini_data.get("demo_mode", False),
        message=gemini_data.get("message")
    )


@app.post("/api/analyze-batch", response_model=List[BatchAnalysisItem])
async def analyze_batch(
    files: List[UploadFile] = File(...),
    job_description: str = Form(...),
    db: Session = Depends(get_db)
):
    """
    Recruiter Batch Mode: Upload multiple resumes against one job description.
    Scores and ranks candidates.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided for batch analysis.")

    results = []
    for file in files:
        try:
            text, filename = await extract_text_from_upload(file)
            ats_res = ats_engine.compute_ats_match(text, job_description)
            gemini_res = await analyze_resume_with_gemini(text, job_description)

            gaps = gemini_res.get("skill_gaps", {})
            results.append(BatchAnalysisItem(
                file_name=filename,
                overall_score=gemini_res["overall_score"],
                ats_score=ats_res.get("ats_percentage"),
                summary=gemini_res.get("summary", ""),
                top_skills=gaps.get("matched_skills", [])[:5],
                matched_skills_count=len(gaps.get("matched_skills", [])),
                missing_skills_count=len(gaps.get("missing_skills", []))
            ))
        except Exception as e:
            results.append(BatchAnalysisItem(
                file_name=file.filename or "unknown",
                overall_score=0,
                ats_score=0.0,
                summary=f"Processing error: {str(e)}",
                top_skills=[],
                matched_skills_count=0,
                missing_skills_count=0
            ))

    # Sort descending by score
    results.sort(key=lambda x: x.overall_score, reverse=True)
    return results


@app.get("/api/history", response_model=List[AnalysisListItem])
def get_history(db: Session = Depends(get_db)):
    """Fetches list of previously analyzed resumes."""
    records = db.query(Analysis).order_by(Analysis.created_at.desc()).limit(50).all()
    return [
        AnalysisListItem(
            id=r.id,
            file_name=r.file_name,
            score=r.score,
            ats_score=r.ats_score,
            created_at=r.created_at.strftime("%b %d, %Y %I:%M %p"),
            summary=r.summary
        )
        for r in records
    ]


@app.get("/api/history/{analysis_id}", response_model=AnalysisResponse)
def get_analysis_detail(analysis_id: int, db: Session = Depends(get_db)):
    """Retrieves full analysis and findings by ID."""
    record = db.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Analysis record not found.")

    findings = db.query(Finding).filter(Finding.analysis_id == analysis_id).all()

    rewrites = []
    matched_skills = []
    missing_skills = []

    for f in findings:
        if f.type == "weak_bullet":
            parts = f.suggestion.split(" || REASON: ") if f.suggestion else ["", ""]
            rw = parts[0]
            reason = parts[1] if len(parts) > 1 else ""
            rewrites.append(BulletRewrite(
                original=f.text,
                rewrite=rw,
                reason=reason,
                section=f.section or "Experience"
            ))
        elif f.type == "skill_matched":
            matched_skills.append(f.text)
        elif f.type == "skill_missing":
            missing_skills.append(f.text)

    # Heuristic section scores reconstruct if not explicitly stored
    base_s = record.score
    return AnalysisResponse(
        id=record.id,
        file_name=record.file_name,
        overall_score=record.score,
        ats_score=record.ats_score,
        summary=record.summary or "Resume analysis record.",
        key_strengths=[
            f"Verified matched competencies in {', '.join(matched_skills[:3]) if matched_skills else 'core domain'}",
            "Strong career progression documented in findings"
        ],
        section_scores=SectionScores(
            impact_and_metrics=min(100, max(40, base_s - 5)),
            skills_alignment=min(100, max(40, base_s + 5)),
            structure_and_formatting=min(100, max(50, base_s)),
            role_relevance=base_s
        ),
        skill_gaps=SkillGapAnalysis(
            matched_skills=matched_skills,
            missing_skills=missing_skills,
            recommended_skills=[]
        ),
        bullet_rewrites=rewrites,
        raw_resume_text=record.raw_resume_text,
        created_at=record.created_at.strftime("%b %d, %Y %I:%M %p"),
        demo_mode=False
    )


@app.delete("/api/history/{analysis_id}")
def delete_analysis(analysis_id: int, db: Session = Depends(get_db)):
    """Deletes an analysis record and its findings."""
    record = db.query(Analysis).filter(Analysis.id == analysis_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Analysis record not found.")
    db.delete(record)
    db.commit()
    return {"status": "success", "message": f"Deleted analysis #{analysis_id}"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
