"""
Gemini AI Resume Analysis Module using the official google-genai SDK.

Key behaviours:
- Real analysis is only attempted when a Gemini API key is configured.
- If the SDK is missing or no key is configured, an explicitly-labelled *demo*
  heuristic analysis is returned (``demo_mode=True``) -- and only when demo mode
  is enabled via ``ALLOW_DEMO_MODE``.
- If a real API call fails (bad key, quota, network, invalid JSON, ...), the
  failure is surfaced as :class:`GeminiAnalysisError`; it is never silently
  converted into a successful-looking demo analysis.
- The demo heuristic never invents achievements, metrics, employers or
  qualifications. Bullet rewrites are clearly-labelled templates with
  placeholders, and only real resume lines are used as the "before" text.
"""

import os
import json
import re
import logging
from typing import Optional, Dict, Any, List

from backend.schemas import (
    GeminiStructuredAnalysis,
    SectionScores,
    SkillGapAnalysis,
    BulletRewrite,
)

logger = logging.getLogger(__name__)

# A real, current Gemini model. Override with GEMINI_MODEL if needed.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

# Demo mode is on by default so the app is usable without a key, but it can be
# disabled for deployments that must never return heuristic results.
ALLOW_DEMO_MODE = os.getenv("ALLOW_DEMO_MODE", "true").strip().lower() in ("1", "true", "yes", "on")

_PLACEHOLDER_KEYS = ("", "YOUR_GEMINI_API_KEY", "YOUR_API_KEY", "your_gemini_api_key_here")


class GeminiAnalysisError(Exception):
    """Raised when a real Gemini analysis cannot be completed."""


def get_gemini_client():
    """Return an authenticated Gemini client, or ``None`` if unavailable."""
    try:
        from google import genai  # noqa: F401
    except ImportError:
        return None

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key.strip() in _PLACEHOLDER_KEYS:
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key.strip())
    except Exception as e:  # pragma: no cover - depends on SDK
        logger.warning("Failed to initialize Gemini client: %s", type(e).__name__)
        return None


def extract_json_from_text(raw_text: str) -> Optional[dict]:
    """Extract a JSON object from text, tolerating markdown code fences."""
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                return None
    return None


def _build_prompt(resume_text: str, job_description: Optional[str], job_title: Optional[str]) -> str:
    jd_block = job_description[:6000] if job_description else (
        "General Software / Data / Tech Industry role based on resume trajectory"
    )
    return f"""You are a Principal Technical Recruiter and Executive Hiring Coach with 15+ years of experience at top tech companies.

Analyze this candidate's resume critically against the provided job description (or general industry standards if none provided).

Resume Content:
\"\"\"
{resume_text[:12000]}
\"\"\"

Target Job / Role: {job_title or 'Relevant Tech Industry Standard'}
Job Description:
\"\"\"
{jd_block}
\"\"\"

Requirements:
1. Overall Score: 0 to 100 based on modern hiring benchmarks.
2. Section Breakdown Scores (0-100 each):
   - impact_and_metrics: How well achievements are quantified (%, $, latency, scale, users).
   - skills_alignment: Overlap with target role skills and modern industry expectations.
   - structure_and_formatting: Clean hierarchy, strong bullet construction, action verbs.
   - role_relevance: Relevance of work history and project depth.
3. Executive Summary: 2-3 concise, high-signal sentences summarizing candidate's level, core strengths, and biggest opportunity.
4. Key Strengths: 3-4 specific standout highlights.
5. Skill Gap Analysis:
   - matched_skills: Skills verified in the resume matching the role.
   - missing_skills: Essential skills required by the job that are absent.
   - recommended_skills: 3-5 high-value complementary skills to learn or highlight.
6. Bullet Rewrites: Locate the top 3 weakest, most vague, or task-oriented bullets in the resume. Provide high-impact before/after rewrites using the STAR formula (Action Verb + Context/Task + Quantifiable Result) along with the specific recruiter rationale.

CRITICAL - DO NOT FABRICATE:
- Use ONLY information present in the resume. Never invent achievements, metrics, employers, job titles, degrees, certifications or qualifications.
- If a specific metric is unknown, use a clearly-marked placeholder such as "[X%]" or "[N users]" instead of making up a number.
- Every "original" bullet must be copied verbatim from the resume.

Return the response adhering strictly to the JSON schema.
"""


async def analyze_resume_with_gemini(
    resume_text: str,
    job_description: Optional[str] = None,
    job_title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run deep resume analysis via the Gemini API.

    Raises:
        GeminiAnalysisError: if a real analysis was attempted and failed.
    """
    client = get_gemini_client()

    if not client:
        if not ALLOW_DEMO_MODE:
            raise GeminiAnalysisError(
                "Gemini is not configured and demo mode is disabled (ALLOW_DEMO_MODE=false)."
            )
        logger.info("Gemini not configured; returning demo analysis (demo_mode=True).")
        return generate_demo_fallback_analysis(resume_text, job_description, job_title)

    try:
        from google.genai import types

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=_build_prompt(resume_text, job_description, job_title),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=GeminiStructuredAnalysis.model_json_schema(),
                temperature=0.2,
            ),
        )

        response_text = getattr(response, "text", "") or ""
        parsed_dict = extract_json_from_text(response_text)
        if not parsed_dict:
            raise GeminiAnalysisError("Gemini returned a response that was not valid JSON.")

        structured_data = GeminiStructuredAnalysis.model_validate(parsed_dict)
        data = structured_data.model_dump()
        data["demo_mode"] = False
        data["message"] = None
        data["scoring_method"] = "gemini_structured"
        return data

    except GeminiAnalysisError:
        raise
    except Exception as e:
        # Do NOT fall back to a demo analysis here: a real failure must be visible.
        logger.error("Gemini analysis failed: %s", type(e).__name__)
        raise GeminiAnalysisError(f"Gemini analysis failed ({type(e).__name__}).") from e


def _count_metric_signals(text: str) -> int:
    """Count simple, real quantification signals in the resume text."""
    patterns = [
        r"\d+(?:\.\d+)?\s*%",
        r"\$\s?\d",
        r"\b\d+(?:\.\d+)?\s?(?:k|m|bn|million|billion|thousand)\b",
        r"\b\d+\s+(?:users|customers|requests|ms|seconds|minutes|hours|days|records|transactions)\b",
    ]
    return sum(len(re.findall(p, text, flags=re.IGNORECASE)) for p in patterns)


def _extract_candidate_lines(resume_text: str, limit: int = 3) -> List[str]:
    """Return real resume lines that look like achievement bullets."""
    lines = []
    for raw in resume_text.splitlines():
        line = raw.strip(" -*•\t")
        if len(line) > 35 and not line.lower().startswith(("references", "objective")):
            lines.append(line)
        if len(lines) >= limit:
            break
    return lines


def generate_demo_fallback_analysis(
    resume_text: str,
    job_description: Optional[str] = None,
    job_title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Produce an explicitly-labelled heuristic analysis (demo mode).

    The score is a transparent average of four 0-100 sub-scores derived from
    real, checkable signals in the resume text. No achievements, metrics,
    employers or qualifications are invented.
    """
    resume_lower = resume_text.lower()

    common_skills = [
        "python", "javascript", "typescript", "react", "fastapi", "sql", "postgresql",
        "docker", "kubernetes", "aws", "git", "rest api", "machine learning", "nlp",
        "ci/cd", "node.js", "c++", "c#", ".net", "data science", "pandas", "pytorch",
        "tensorflow",
    ]
    matched = [s for s in common_skills if s in resume_lower]

    missing: List[str] = []
    if job_description:
        jd_lower = job_description.lower()
        missing = [s for s in common_skills if s in jd_lower and s not in resume_lower]

    # --- Explainable sub-scores from real signals -------------------------
    metric_signals = _count_metric_signals(resume_text)
    impact_and_metrics = min(100, 40 + metric_signals * 10)

    skills_alignment = min(100, len(matched) * 12)

    line_count = len([l for l in resume_text.splitlines() if l.strip()])
    structure_and_formatting = min(100, 50 + min(line_count, 20))

    role_relevance = min(100, len(matched) * 12)

    section_scores = SectionScores(
        impact_and_metrics=impact_and_metrics,
        skills_alignment=skills_alignment,
        structure_and_formatting=structure_and_formatting,
        role_relevance=role_relevance,
    )
    overall_score = int(round(
        (impact_and_metrics + skills_alignment + structure_and_formatting + role_relevance) / 4
    ))

    # --- Bullet rewrites: templates only, real "before" lines -------------
    candidate_lines = _extract_candidate_lines(resume_text, limit=3)
    templates = [
        ("Experience", "Action verb + what you built + verified result (e.g. [X%] faster, [N] users)."),
        ("Experience", "Action verb + the problem you owned + measurable outcome (use [placeholder] if unknown)."),
        ("Projects", "Action verb + technology used + real, verifiable impact (do not invent numbers)."),
    ]
    rewrites: List[BulletRewrite] = []
    for i, line in enumerate(candidate_lines):
        section, template = templates[i % len(templates)]
        rewrites.append(
            BulletRewrite(
                original=line,
                rewrite=f"[TEMPLATE - replace with your real details] {template}",
                reason=(
                    "Demo mode cannot verify real metrics, so this is a structure template, "
                    "not a claim about your work. Fill in only details you can prove."
                ),
                section=section,
            )
        )

    summary = (
        "Demo mode (heuristic, not an AI assessment): "
        f"{len(matched)} skill(s) detected by keyword overlap"
        + (f" against the job description; {len(missing)} requested skill(s) not found." if job_description else ".")
        + " Configure GEMINI_API_KEY for a full recruiter-style analysis."
    )

    key_strengths = []
    if matched:
        key_strengths.append(f"Keyword-detected skills: {', '.join(matched[:5])}.")
    key_strengths.append("Add quantified, verifiable results to strengthen impact (demo cannot infer these).")

    return {
        "overall_score": overall_score,
        "section_scores": section_scores.model_dump(),
        "summary": summary,
        "key_strengths": key_strengths,
        "skill_gaps": SkillGapAnalysis(
            matched_skills=matched[:8],
            missing_skills=missing[:5],
            recommended_skills=[],
        ).model_dump(),
        "bullet_rewrites": [r.model_dump() for r in rewrites],
        "demo_mode": True,
        "message": (
            "Demo mode active: GEMINI_API_KEY is not configured, so this is a heuristic "
            "preview, not a real AI analysis."
        ),
        "scoring_method": "demo_heuristic_average",
    }