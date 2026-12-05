"""Tests for Gemini analyzer: demo vs real, error handling, no fabrication."""
import asyncio
import importlib

import pytest

from backend import gemini_analyzer
from backend.gemini_analyzer import (
    GeminiAnalysisError,
    analyze_resume_with_gemini,
    generate_demo_fallback_analysis,
)


def _run(coro):
    return asyncio.run(coro)


def test_demo_mode_when_no_key(monkeypatch):
    monkeypatch.setattr(gemini_analyzer, "get_gemini_client", lambda: None)
    monkeypatch.setattr(gemini_analyzer, "ALLOW_DEMO_MODE", True)
    data = _run(analyze_resume_with_gemini("Python developer with Docker and AWS."))
    assert data["demo_mode"] is True
    assert data["scoring_method"] == "demo_heuristic_average"
    assert "Demo mode" in data["message"]


def test_demo_disabled_raises(monkeypatch):
    monkeypatch.setattr(gemini_analyzer, "get_gemini_client", lambda: None)
    monkeypatch.setattr(gemini_analyzer, "ALLOW_DEMO_MODE", False)
    with pytest.raises(GeminiAnalysisError):
        _run(analyze_resume_with_gemini("Some resume text."))


def test_real_api_failure_raises_not_demo(monkeypatch):
    class _Boom:
        class models:
            @staticmethod
            def generate_content(*a, **k):
                raise RuntimeError("quota exceeded")

    monkeypatch.setattr(gemini_analyzer, "get_gemini_client", lambda: _Boom())
    monkeypatch.setattr(gemini_analyzer, "ALLOW_DEMO_MODE", True)
    # Even with demo allowed, a real failure must NOT become a demo success.
    with pytest.raises(GeminiAnalysisError):
        _run(analyze_resume_with_gemini("Some resume text.", "job"))


def test_demo_does_not_invent_metrics_or_employers():
    resume = (
        "Jane Doe\n"
        "Software Engineer\n"
        "Built internal tools used by the team.\n"
        "Worked on backend services and APIs.\n"
    )
    data = generate_demo_fallback_analysis(resume, job_description=None)
    blob = (data["summary"] + " ".join(data["key_strengths"])).lower()
    # No fabricated numbers, employers or qualifications in the narrative.
    for forbidden in ("google", "amazon", "microsoft", "phd", "master's", "bachelor"):
        assert forbidden not in blob
    # No invented percentage claims like "increased by 40%".
    assert "increased by" not in blob
    assert "reduced by" not in blob


def test_demo_bullet_originals_come_from_resume():
    resume = (
        "A very long original bullet line that describes real work done here.\n"
        "Another genuine bullet line that also describes actual contributions.\n"
    )
    data = generate_demo_fallback_analysis(resume)
    assert len(data["bullet_rewrites"]) >= 1
    for rw in data["bullet_rewrites"]:
        assert rw["original"] in resume
        # Rewrites are clearly labelled templates, not invented achievements.
        assert "[TEMPLATE" in rw["rewrite"]


def test_demo_no_bullets_when_resume_has_no_lines():
    data = generate_demo_fallback_analysis("short")
    assert data["bullet_rewrites"] == []
    assert data["demo_mode"] is True


def test_validate_evidence_replaces_non_verbatim():
    from backend.gemini_analyzer import _validate_evidence_fields
    resume = "Jane Doe\nBuilt a Python API serving 10k requests.\n"
    jd = "Requirements: Python and AWS experience."
    data = {
        "actual_achievements": [
            {"achievement": "Built API", "evidence": "Built a Python API serving 10k requests.", "metric": None},
            {"achievement": "Fake", "evidence": "This never happened in the resume.", "metric": None},
        ],
        "weak_bullets": [
            {"original": "Built a Python API serving 10k requests.", "evidence": "Same line from resume", "rewrite": "x"},
            {"original": "Fake bullet not in resume", "evidence": "Also fake", "rewrite": "y"},
        ],
        "missing_skills_explained": [
            {"skill": "AWS", "why_it_matters": "cloud", "evidence": "Requirements: Python and AWS experience."},
            {"skill": "Docker", "why_it_matters": "containers", "evidence": "Docker was mentioned somewhere."},
        ],
        "relevant_projects": [
            {"project": "API", "evidence": "Built a Python API serving 10k requests.", "relevance": "backend"},
        ],
    }
    _validate_evidence_fields(data, resume, jd)
    # Verbatim evidence preserved.
    assert data["actual_achievements"][0]["evidence"] == "Built a Python API serving 10k requests."
    assert data["weak_bullets"][0]["original"] == "Built a Python API serving 10k requests."
    assert data["missing_skills_explained"][0]["evidence"] == "Requirements: Python and AWS experience."
    assert data["relevant_projects"][0]["evidence"] == "Built a Python API serving 10k requests."
    # Non-verbatim evidence replaced.
    assert data["actual_achievements"][1]["evidence"] == "[evidence not verified: not found verbatim in source text]"
    assert data["weak_bullets"][0]["evidence"] == "[evidence not verified: not found verbatim in source text]"
    assert data["weak_bullets"][1]["original"] == "[evidence not verified: not found verbatim in source text]"
    assert data["weak_bullets"][1]["evidence"] == "[evidence not verified: not found verbatim in source text]"
    assert data["missing_skills_explained"][1]["evidence"] == "[evidence not verified: not found verbatim in source text]"


def test_jd_text_cannot_validate_candidate_achievements():
    """JD requirement text must NOT validate a candidate's achievement evidence."""
    from backend.gemini_analyzer import _validate_evidence_fields, _EVIDENCE_PLACEHOLDER
    resume = "Jane Doe\nWorked on Python backend services.\n"
    jd = "Requirements: Built a Python API serving 10k requests.\n"
    # The evidence text exists ONLY in the JD, not in the resume.
    data = {
        "actual_achievements": [
            {"achievement": "Built API", "evidence": "Built a Python API serving 10k requests.", "metric": None},
        ],
    }
    _validate_evidence_fields(data, resume, jd)
    # Evidence not in resume -> replaced with placeholder.
    assert data["actual_achievements"][0]["evidence"] == _EVIDENCE_PLACEHOLDER


def test_jd_text_cannot_validate_weak_bullet_originals():
    """JD text must NOT validate a weak bullet's original resume text."""
    from backend.gemini_analyzer import _validate_evidence_fields, _EVIDENCE_PLACEHOLDER
    resume = "Jane Doe\nDid some work.\n"
    jd = "Requirements: Built scalable microservices.\n"
    data = {
        "weak_bullets": [
            {"original": "Built scalable microservices.", "rewrite": "x", "reason": "r"},
        ],
    }
    _validate_evidence_fields(data, resume, jd)
    # Original not in resume -> replaced with placeholder.
    assert data["weak_bullets"][0]["original"] == _EVIDENCE_PLACEHOLDER


def test_missing_skill_evidence_must_be_jd_only():
    """Missing-skill explanation evidence must come from the JD, not the resume."""
    from backend.gemini_analyzer import _validate_evidence_fields, _EVIDENCE_PLACEHOLDER
    resume = "Jane Doe\nKnows Python and SQL.\n"
    jd = "Requirements: AWS experience required.\n"
    # Evidence text exists in resume but not JD - should fail JD-only validation.
    data = {
        "missing_skills_explained": [
            {"skill": "AWS", "why_it_matters": "cloud", "evidence": "Knows Python and SQL."},
        ],
    }
    _validate_evidence_fields(data, resume, jd)
    # Evidence not in JD -> replaced with placeholder.
    assert data["missing_skills_explained"][0]["evidence"] == _EVIDENCE_PLACEHOLDER


def test_experience_evaluation_evidence_resume_only():
    """Experience evaluation evidence must come from resume only."""
    from backend.gemini_analyzer import _validate_evidence_fields, _EVIDENCE_PLACEHOLDER
    resume = "Jane Doe\nSenior Engineer 2020-2024.\n"
    jd = "Requirements: 5+ years experience.\n"
    data = {
        "experience_evaluation": {
            "verdict": "meets",
            "evidence": "Requirements: 5+ years experience.",
            "gaps": [],
        },
    }
    _validate_evidence_fields(data, resume, jd)
    # Evidence not in resume -> replaced with placeholder.
    assert data["experience_evaluation"]["evidence"] == _EVIDENCE_PLACEHOLDER


def test_bullet_rewrite_flagged_as_suggestion():
    """Bullet rewrites are LLM-generated suggestions requiring human verification."""
    from backend.gemini_analyzer import _validate_evidence_fields
    resume = "Jane Doe\nBuilt a Python API.\n"
    jd = "Requirements: Python experience.\n"
    data = {
        "bullet_rewrites": [
            {"original": "Built a Python API.", "rewrite": "Built a scalable Python API serving 10k requests.", "reason": "Add metrics"},
        ],
    }
    _validate_evidence_fields(data, resume, jd)
    # Original preserved (verbatim in resume)
    assert data["bullet_rewrites"][0]["original"] == "Built a Python API."
    # Rewrite flagged as unverified suggestion
    assert data["bullet_rewrites"][0]["verified"] is False
    assert "human verification" in data["bullet_rewrites"][0]["verification_note"].lower()
    assert "suggestion" in data["bullet_rewrites"][0]["verification_note"].lower()