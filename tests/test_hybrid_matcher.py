"""Unit tests for the hybrid matcher using synthetic resumes/JDs.

A deterministic fake embedding model is injected so tests are fast and
reproducible and do not require downloading a real model.
"""
import numpy as np
import pytest

from backend import hybrid_matcher as hm
from backend.hybrid_matcher import (
    HybridMatcher,
    HybridConfig,
    HybridWeights,
    extract_skills,
    extract_requirements,
    split_sections,
)


class FakeModel:
    """Deterministic bag-of-words encoder (stable across runs)."""

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        vecs = []
        for t in texts:
            v = np.zeros(32, dtype=float)
            for tok in str(t).lower().split():
                v[sum(ord(c) for c in tok) % 32] += 1.0
            n = np.linalg.norm(v)
            vecs.append(v / n if n else v)
        return np.array(vecs)


@pytest.fixture(autouse=True)
def _use_fake_model(monkeypatch):
    monkeypatch.setattr(hm, "get_embedding_model", lambda name: FakeModel())


RESUME = """Jane Doe
Senior Software Engineer
Experience
2019 - 2023 Backend Developer. Built Python FastAPI services with Docker, AWS, PostgreSQL and CI/CD.
Skills
Python, FastAPI, Docker, Kubernetes, AWS, SQL, PostgreSQL.
Education
B.S. Computer Science.
"""

JD = """Senior Python Backend Engineer
Requirements:
- 5+ years of experience with Python.
- Strong proficiency in FastAPI and REST APIs.
- Experience with Docker and Kubernetes.
- Bachelor's degree in Computer Science required.
- Familiarity with AWS and PostgreSQL.
"""


def test_extract_skills_preserves_technical_terms():
    skills = extract_skills("We use C++, C#, .NET, Node.js and CI/CD daily.")
    for s in ("c++", "c#", ".net", "node.js", "ci/cd"):
        assert s in skills


def test_exact_and_missing_skills():
    matcher = HybridMatcher(HybridConfig())
    result = matcher.match("Python and Docker developer.", "Need Python, Docker and AWS.")
    assert "python" in result["matched_skills"]
    assert "docker" in result["matched_skills"]
    assert "aws" in result["missing_skills"]
    assert result["exact_skill_match"] == pytest.approx(2 / 3 * 100, abs=0.1)


def test_components_and_weights_sum_to_one():
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    for key in ("overall_job_match", "keyword_match", "semantic_match",
                "matched_skills", "missing_skills", "experience_evidence", "requirements"):
        assert key in result
    assert 0.0 <= result["overall_job_match"] <= 100.0
    assert sum(result["weights"].values()) == pytest.approx(1.0, abs=1e-6)
    assert result["is_ats_score"] is False
    assert result["semantic_available"] is True


def test_semantic_fallback_when_model_unavailable(monkeypatch):
    monkeypatch.setattr(hm, "get_embedding_model", lambda name: None)
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    assert result["semantic_available"] is False
    assert result["semantic_match"] is None
    # Overall still computed from the remaining components.
    assert 0.0 <= result["overall_job_match"] <= 100.0
    assert "semantic" not in result["weights"] or result["weights"].get("semantic", 0) == 0.0


def test_experience_evidence_only_when_stated():
    matcher = HybridMatcher(HybridConfig())
    # JD states 5+ years; resume shows 2019-2023 (~4 years) -> not met.
    result = matcher.match(RESUME, JD)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp, "expected an experience requirement"
    assert exp[0]["experience_met"] is False
    assert result["experience_match"] is not None

    # Resume with 6 explicit years -> met.
    stronger = RESUME.replace("2019 - 2023", "6 years of experience")
    result2 = matcher.match(stronger, JD)
    exp2 = [e for e in result2["experience_evidence"] if "experience_required_years" in e]
    assert exp2[0]["experience_met"] is True


def test_no_penalty_for_personal_characteristics():
    matcher = HybridMatcher(HybridConfig())
    a = matcher.match(RESUME, JD)
    b = matcher.match(RESUME.replace("Jane Doe", "Arjun Patel"), JD)
    assert a["overall_job_match"] == b["overall_job_match"]
    assert a["matched_skills"] == b["matched_skills"]


def test_requirement_level_scores_present():
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    assert len(result["requirements"]) >= 1
    for req in result["requirements"]:
        assert "requirement_score" in req
        assert 0.0 <= req["requirement_score"] <= 100.0


def test_weights_are_configurable():
    base = HybridMatcher(HybridConfig(weights=HybridWeights(keyword=0.25, skill=0.35, semantic=0.30, experience=0.10)))
    skill_heavy = HybridMatcher(HybridConfig(weights=HybridWeights(keyword=0.0, skill=1.0, semantic=0.0, experience=0.0)))
    r1 = base.match(RESUME, JD)
    r2 = skill_heavy.match(RESUME, JD)
    assert r1["weights"] != r2["weights"]
    # Skill-heavy overall equals the skill component.
    assert r2["overall_job_match"] == pytest.approx(r2["exact_skill_match"], abs=0.1)


def test_extract_requirements_filters_headings():
    reqs = extract_requirements(JD)
    assert all(r.lower().strip(":# ") != "requirements" for r in reqs)
    assert any("python" in r.lower() for r in reqs)


def test_split_sections_marks_header():
    sections = split_sections(RESUME)
    assert "header" in sections
    assert "experience" in sections
    assert "skills" in sections