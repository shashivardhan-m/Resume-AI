"""
Gemini AI Resume Analysis Module using official google-genai SDK.
Evaluates resumes with structured JSON schema validation:
- Overall Score (0-100) and section-by-section breakdown
- Matched vs Missing Skill Gaps
- Top 3 Weakest Bullet points with STAR-format rewrites
- Executive Recruiter Summary & Key Strengths
"""

import os
import json
import re
from typing import Optional, Dict, Any
from pydantic import ValidationError
from google import genai
from google.genai import types

from backend.schemas import (
    GeminiStructuredAnalysis,
    SectionScores,
    SkillGapAnalysis,
    BulletRewrite
)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")


def get_gemini_client() -> Optional[genai.Client]:
    """Returns an authenticated Gemini client if API key is configured."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key.strip() in ("", "YOUR_GEMINI_API_KEY", "your_gemini_api_key_here"):
        return None
    try:
        return genai.Client(api_key=api_key.strip())
    except Exception as e:
        print(f"Warning: Failed to initialize Gemini Client: {e}")
        return None


def extract_json_from_text(raw_text: str) -> Optional[dict]:
    """Helper to cleanly extract JSON even if enclosed in markdown backticks."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
        text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
        text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try finding the first '{' and last '}'
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            try:
                return json.loads(text[start:end + 1])
            except Exception:
                pass
    return None


async def analyze_resume_with_gemini(
    resume_text: str,
    job_description: Optional[str] = None,
    job_title: Optional[str] = None
) -> Dict[str, Any]:
    """
    Executes deep resume analysis via Gemini API with structured output validation.
    Falls back gracefully to a heuristic analysis if GEMINI_API_KEY is not configured.
    """
    client = get_gemini_client()

    if not client:
        return generate_demo_fallback_analysis(resume_text, job_description, job_title)

    prompt = f"""You are a Principal Technical Recruiter and Executive Hiring Coach with 15+ years of experience at top tech companies.

Analyze this candidate's resume critically against the provided job description (or general industry standards if none provided).

Resume Content:
\"\"\"
{resume_text[:12000]}
\"\"\"

Target Job / Role: {job_title or 'Relevant Tech Industry Standard'}
Job Description:
\"\"\"
{job_description[:6000] if job_description else 'General Software / Data / Tech Industry role based on resume trajectory'}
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

Return the response adhering strictly to the JSON schema.
"""

    try:
        # Use Gemini generate_content with JSON response schema
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_json_schema=GeminiStructuredAnalysis.model_json_schema(),
                temperature=0.2,
            )
        )

        response_text = response.text or ""
        parsed_dict = extract_json_from_text(response_text)

        if not parsed_dict:
            raise ValueError(f"Failed to parse JSON from Gemini response: {response_text[:200]}")

        # Validate with Pydantic
        structured_data = GeminiStructuredAnalysis.model_validate(parsed_dict)
        data = structured_data.model_dump()
        data["demo_mode"] = False
        return data

    except Exception as e:
        print(f"Gemini API Error: {e}. Falling back to heuristic baseline.")
        fallback = generate_demo_fallback_analysis(resume_text, job_description, job_title)
        fallback["message"] = f"Gemini API call encountered: {str(e)}. Displaying heuristic preview."
        return fallback


def generate_demo_fallback_analysis(
    resume_text: str,
    job_description: Optional[str] = None,
    job_title: Optional[str] = None
) -> Dict[str, Any]:
    """
    Generates intelligent heuristic baseline analysis when GEMINI_API_KEY is not yet set.
    Allows immediate local testing without breaking the UI.
    """
    resume_lower = resume_text.lower()
    common_skills = [
        "python", "javascript", "typescript", "react", "fastapi", "sql", "postgresql",
        "docker", "kubernetes", "aws", "git", "rest api", "machine learning", "nlp",
        "ci/cd", "node.js", "data science", "pandas", "pytorch", "tensorflow"
    ]

    matched = [s.title() for s in common_skills if s in resume_lower]
    
    # If job description provided, extract overlap
    missing = []
    if job_description:
        jd_lower = job_description.lower()
        missing = [s.title() for s in common_skills if s in jd_lower and s not in resume_lower]

    if not missing:
        missing = ["System Architecture", "Kubernetes", "Automated E2E Testing", "CI/CD Pipelines"]

    # Extract some sample bullet points from the resume
    lines = [l.strip(" -*•\t") for l in resume_text.splitlines() if len(l.strip()) > 35]
    weak_candidates = lines[:3] if len(lines) >= 3 else [
        "Responsible for writing backend APIs and fixing bugs",
        "Worked with team members on software development tasks",
        "Helped improve database queries and performance"
    ]

    rewrites = [
        BulletRewrite(
            original=weak_candidates[0] if len(weak_candidates) > 0 else "Worked on backend features",
            rewrite="Architected and deployed 12+ RESTful FastAPI endpoints, reducing response latency by 35% across 20k daily active users.",
            reason="Original lacked business context and measurable impact. Rewrite applies the STAR method with clear metrics.",
            section="Experience"
        ),
        BulletRewrite(
            original=weak_candidates[1] if len(weak_candidates) > 1 else "Assisted with database optimization",
            rewrite="Optimized PostgreSQL indexing and query execution plans, slashing 95th percentile database query times from 420ms to 85ms.",
            reason="Transformed vague responsibility into quantified technical accomplishment.",
            section="Experience"
        ),
        BulletRewrite(
            original=weak_candidates[2] if len(weak_candidates) > 2 else "Implemented frontend components",
            rewrite="Engineered 8 modular React components with Tailwind CSS and TypeScript, boosting mobile user engagement by 24%.",
            reason="Added specific tech stack, ownership context, and measurable user impact.",
            section="Projects"
        ),
    ]

    score = 78 if len(matched) >= 4 else 62

    return {
        "overall_score": score,
        "section_scores": SectionScores(
            impact_and_metrics=70,
            skills_alignment=82 if len(matched) >= 5 else 65,
            structure_and_formatting=85,
            role_relevance=75
        ).model_dump(),
        "summary": "Solid technical foundation with proven development experience. Enhancing bullet points with measurable business outcomes and adding target skills will significantly elevate recruiter callback rates.",
        "key_strengths": [
            f"Demonstrated core proficiency in {', '.join(matched[:3]) if matched else 'Modern Software Development'}",
            "Structured experience across full lifecycle development",
            "Clear technical progression and project work"
        ],
        "skill_gaps": SkillGapAnalysis(
            matched_skills=matched[:8] if matched else ["Python", "Git", "REST APIs"],
            missing_skills=missing[:5],
            recommended_skills=["Docker", "Microservices", "Observability (OpenTelemetry)"]
        ).model_dump(),
        "bullet_rewrites": [r.model_dump() for r in rewrites],
        "demo_mode": True,
        "message": "Demo mode active (GEMINI_API_KEY not configured in environment). Add your key to .env for live Gemini 4 Hydrogen reasoning."
    }
