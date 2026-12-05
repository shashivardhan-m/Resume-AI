"""
Pydantic Schemas for Resume Analysis, Gemini Structured Output, and API contracts.
Guarantees strict schema validation for LLM responses.

The Gemini schema is intentionally rich so the model must ground every
recommendation in evidence from the resume/JD and must never fabricate metrics,
employers, certifications or qualifications.
"""

from typing import List, Dict, Optional
from pydantic import BaseModel, Field


class BulletRewrite(BaseModel):
    original: str = Field(..., description="The original weak resume bullet point (copied verbatim)")
    rewrite: str = Field(..., description="High-impact STAR rewrite; uses [insert verified metric] placeholders, never invented numbers")
    reason: str = Field(..., description="Why the original was weak and what improved")
    section: Optional[str] = Field("Experience", description="Resume section where bullet belongs")
    suggested_action_verbs: List[str] = Field(default_factory=list, description="Stronger action verbs to consider")
    metric_to_measure: Optional[str] = Field(None, description="What the user should measure to quantify this bullet")
    evidence: Optional[str] = Field(None, description="Quote/line from the resume showing why this bullet is weak")


class SkillGapAnalysis(BaseModel):
    matched_skills: List[str] = Field(default_factory=list, description="Skills present in both resume and job description")
    missing_skills: List[str] = Field(default_factory=list, description="Critical skills in job description missing from resume")
    recommended_skills: List[str] = Field(default_factory=list, description="Related modern skills to enhance the candidate's profile")


class SectionScores(BaseModel):
    impact_and_metrics: int = Field(..., ge=0, le=100, description="Quantification of achievements, business impact, and metrics")
    skills_alignment: int = Field(..., ge=0, le=100, description="Match between candidate skills and target role requirements")
    structure_and_formatting: int = Field(..., ge=0, le=100, description="Readability, layout, action verb consistency, and brevity")
    role_relevance: int = Field(..., ge=0, le=100, description="Relevance of career trajectory and projects to target role")


class AchievementEvidence(BaseModel):
    achievement: str = Field(..., description="An actual achievement stated in the resume")
    evidence: str = Field(..., description="Verbatim quote/line from the resume supporting it")
    metric: Optional[str] = Field(None, description="Real metric if present in the resume, else None (never invented)")


class WeakBullet(BaseModel):
    original: str = Field(..., description="Verbatim weak bullet from the resume")
    why_weak: str = Field(..., description="Why it is weak (vague, task-oriented, no impact)")
    suggested_action_verbs: List[str] = Field(default_factory=list)
    rewrite: str = Field(..., description="STAR rewrite using [insert verified metric] placeholders")
    metric_to_measure: Optional[str] = Field(None, description="What to measure to strengthen it")
    evidence: str = Field(..., description="Quote/line showing the weakness")


class MissingSkill(BaseModel):
    skill: str = Field(..., description="Skill required by the JD but absent from the resume")
    why_it_matters: str = Field(..., description="Why this skill matters for the role")
    evidence: str = Field(..., description="JD requirement text that asks for this skill")


class RelevantProject(BaseModel):
    project: str = Field(..., description="A project from the resume relevant to the target role")
    evidence: str = Field(..., description="Verbatim project description/line from the resume")
    relevance: str = Field(..., description="Why it is relevant to the JD")


class ExperienceEvaluation(BaseModel):
    verdict: str = Field(..., description="How the candidate's experience matches the JD (e.g., meets / partially meets / below)")
    evidence: str = Field(..., description="Resume and JD evidence supporting the verdict")
    gaps: List[str] = Field(default_factory=list, description="Specific experience gaps vs the JD")


class GeminiStructuredAnalysis(BaseModel):
    overall_score: int = Field(..., ge=0, le=100, description="Comprehensive candidate match score out of 100")
    section_scores: SectionScores = Field(..., description="Detailed section-by-section breakdown scores")
    summary: str = Field(..., description="2-3 sentence executive recruiter summary of the candidate's profile")
    key_strengths: List[str] = Field(..., description="Top 3-4 notable strengths found in the resume")
    skill_gaps: SkillGapAnalysis = Field(..., description="Detailed breakdown of matched vs missing skills")
    bullet_rewrites: List[BulletRewrite] = Field(
        default_factory=list,
        max_length=5,
        description="Weakest bullet points transformed into high-impact STAR rewrites",
    )
    # --- New, evidence-grounded sections (optional so validation stays lenient) ---
    actual_achievements: List[AchievementEvidence] = Field(default_factory=list)
    weak_bullets: List[WeakBullet] = Field(default_factory=list)
    suggested_action_verbs: List[str] = Field(default_factory=list)
    missing_skills_explained: List[MissingSkill] = Field(default_factory=list)
    relevant_projects: List[RelevantProject] = Field(default_factory=list)
    experience_evaluation: Optional[ExperienceEvaluation] = Field(None)


class AnalysisResponse(BaseModel):
    id: Optional[int] = None
    file_name: str
    overall_score: int
    ats_score: Optional[float] = None  # Cosine TF-IDF keyword match %
    semantic_match: Optional[float] = None  # section-level semantic similarity %
    semantic_whole_doc: Optional[float] = None  # whole-document semantic similarity %
    summary: str
    key_strengths: List[str]
    section_scores: SectionScores
    skill_gaps: SkillGapAnalysis
    bullet_rewrites: List[BulletRewrite]
    raw_resume_text: Optional[str] = None
    created_at: Optional[str] = None
    demo_mode: bool = False
    message: Optional[str] = None
    scoring_method: Optional[str] = None
    usage: Optional[Dict] = None
    prompt_injection_detected: Optional[bool] = None
    score_provenance: Optional[Dict] = None
    extraction_warnings: Optional[List[str]] = None


class AnalysisListItem(BaseModel):
    id: int
    file_name: str
    score: int
    ats_score: Optional[float] = None
    created_at: str
    summary: Optional[str] = None
    job_title: Optional[str] = None


class BatchAnalysisItem(BaseModel):
    file_name: str
    # Deterministic hybrid score (used for ranking). Never an LLM opinion.
    hybrid_score: Optional[int] = None
    # Gemini LLM-generated score (displayed separately, clearly labelled).
    gemini_score: Optional[int] = None
    # Score used for ranking: "hybrid_deterministic" or "gemini_llm"
    score_source: Optional[str] = None
    ats_score: Optional[float] = None
    summary: str
    top_skills: List[str]
    matched_skills_count: int
    missing_skills_count: int
    error: Optional[str] = None
    extraction_warnings: Optional[List[str]] = None
    rank: Optional[int] = None  # 1-based position after deterministic sort


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=8, max_length=200)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=200)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


class UserResponse(BaseModel):
    id: int
    email: str