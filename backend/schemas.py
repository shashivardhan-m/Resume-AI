"""
Pydantic Schemas for Resume Analysis, Gemini Structured Output, and API contracts.
Guarantees strict schema validation for LLM responses.
"""

from typing import List, Dict, Optional
from pydantic import BaseModel, Field


class BulletRewrite(BaseModel):
    original: str = Field(..., description="The original weak resume bullet point")
    rewrite: str = Field(..., description="High-impact STAR format rewrite with action verbs and quantifiable results")
    reason: str = Field(..., description="Explanation of why the original was weak and what improved")
    section: Optional[str] = Field("Experience", description="Resume section where bullet belongs")


class SkillGapAnalysis(BaseModel):
    matched_skills: List[str] = Field(default_factory=list, description="Skills present in both resume and job description")
    missing_skills: List[str] = Field(default_factory=list, description="Critical skills in job description missing from resume")
    recommended_skills: List[str] = Field(default_factory=list, description="Related modern skills to enhance the candidate's profile")


class SectionScores(BaseModel):
    impact_and_metrics: int = Field(..., ge=0, le=100, description="Quantification of achievements, business impact, and metrics")
    skills_alignment: int = Field(..., ge=0, le=100, description="Match between candidate skills and target role requirements")
    structure_and_formatting: int = Field(..., ge=0, le=100, description="Readability, layout, action verb consistency, and brevity")
    role_relevance: int = Field(..., ge=0, le=100, description="Relevance of career trajectory and projects to target role")


class GeminiStructuredAnalysis(BaseModel):
    overall_score: int = Field(..., ge=0, le=100, description="Comprehensive candidate match score out of 100")
    section_scores: SectionScores = Field(..., description="Detailed section-by-section breakdown scores")
    summary: str = Field(..., description="2-3 sentence executive recruiter summary of the candidate's profile")
    key_strengths: List[str] = Field(..., description="Top 3-4 notable strengths found in the resume")
    skill_gaps: SkillGapAnalysis = Field(..., description="Detailed breakdown of matched vs missing skills")
    bullet_rewrites: List[BulletRewrite] = Field(
        ...,
        min_length=1,
        max_length=5,
        description="Top 3 weakest bullet points identified, transformed into high-impact STAR rewrites"
    )


class AnalysisResponse(BaseModel):
    id: Optional[int] = None
    file_name: str
    overall_score: int
    ats_score: Optional[float] = None  # Cosine TF-IDF keyword match %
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


class AnalysisListItem(BaseModel):
    id: int
    file_name: str
    score: int
    ats_score: Optional[float] = None
    created_at: str
    summary: Optional[str] = None


class BatchAnalysisItem(BaseModel):
    file_name: str
    overall_score: int
    ats_score: Optional[float] = None
    summary: str
    top_skills: List[str]
    matched_skills_count: int
    missing_skills_count: int
    error: Optional[str] = None
