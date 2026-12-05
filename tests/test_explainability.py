"""Explainability tests: skill evidence, match types, missing-skill detail,
measured score breakdown, and measured-vs-LLM provenance."""
import numpy as np
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from backend import hybrid_matcher as hm
from backend.hybrid_matcher import HybridMatcher, HybridConfig, HybridWeights
from backend.main import app
from backend.database import init_db

init_db()
client = TestClient(app)


class FakeModel:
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
def _fake(monkeypatch):
    monkeypatch.setattr(hm, "get_embedding_model", lambda name: FakeModel())


RESUME = """Jane Doe
Experience
Built Python services and Docker images.
Skills
Python, Docker, PostgreSQL.
"""

JD = """Requirements:
- 5+ years of experience with Python.
- Experience with Docker and Kubernetes.
- Familiarity with AWS.
"""


def test_exact_skill_match_has_evidence_and_requirement():
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    by_skill = {m["skill"]: m for m in result["skill_matches"]}
    assert "python" in by_skill
    m = by_skill["python"]
    assert m["match_type"] == "exact"
    assert m["confidence"] == 1.0
    assert m["resume_evidence"] and "python" in m["resume_evidence"].lower()
    assert m["jd_requirement"] and "python" in m["jd_requirement"].lower()
    assert m["confidence_meaning"]
    assert m["why_it_matters"] and m["how_to_improve"]


def test_missing_skill_detail_explains_and_allows_false_positive():
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    missing = {m["skill"]: m for m in result["missing_skills_detail"]}
    assert "aws" in missing
    m = missing["aws"]
    assert m["jd_requirement"] and "aws" in m["jd_requirement"].lower()
    assert m["why_missing"]
    assert m["can_be_false_positive"] is True


def test_semantic_match_type_and_meaning(monkeypatch):
    matcher = HybridMatcher(HybridConfig())
    # Force a semantic-only match for Kubernetes (not present verbatim).
    monkeypatch.setattr(matcher, "_semantic", lambda sections, reqs: ([0.82], ["experience"], [0.82], "fake-model"))
    resume = "Experience\nWorked on container orchestration and deployment.\n"
    jd = "Experience with Kubernetes required."
    result = matcher.match(resume, jd)
    sem = [m for m in result["semantic_matches"] if m["skill"] == "kubernetes"]
    assert sem, "expected a semantic match for kubernetes"
    m = sem[0]
    assert m["match_type"] == "semantic"
    assert 0.0 <= m["confidence"] <= 1.0
    assert "cosine" in m["confidence_meaning"].lower()
    assert m["resume_evidence"]
    assert "kubernetes" not in result["missing_skills"]


def test_score_breakdown_is_measured_and_sums_to_overall():
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    breakdown = result["score_breakdown"]
    assert breakdown
    assert all(b["source"] == "measured" for b in breakdown)
    total = sum(b["contribution"] for b in breakdown)
    assert abs(total - result["overall_job_match"]) < 0.5
    assert result["score_provenance"]["overall_job_match"] == "measured"


def test_confidence_meaning_distinguishes_exact_vs_semantic():
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    exact = [m for m in result["skill_matches"] if m["match_type"] == "exact"][0]
    assert "exact" in exact["confidence_meaning"].lower()
    # Semantic meaning constant mentions cosine similarity.
    assert "cosine" in hm.CONFIDENCE_MEANING["semantic"].lower()


MOCK = {
    "overall_score": 80,
    "section_scores": {"impact_and_metrics": 70, "skills_alignment": 80, "structure_and_formatting": 85, "role_relevance": 75},
    "summary": "ok", "key_strengths": ["Python"],
    "skill_gaps": {"matched_skills": ["python"], "missing_skills": [], "recommended_skills": []},
    "bullet_rewrites": [], "demo_mode": False, "message": None, "scoring_method": "gemini_structured",
    "usage": {"total_tokens": 5}, "prompt_injection_detected": False,
}


def test_api_marks_llm_judgment_vs_measured():
    with patch("backend.main.analyze_resume_with_gemini", return_value=MOCK):
        r = client.post("/api/analyze", files={"file": ("r.txt", b"Python dev", "text/plain")}, data={"job_description": "python"})
        prov = r.json()["score_provenance"]
        assert prov["overall_score"]["source"] == "llm_judgment"
        assert prov["section_scores"]["source"] == "llm_judgment"
        assert prov["ats_score"]["source"] == "measured"
        client.delete(f"/api/history/{r.json()['id']}")


def test_api_demo_provenance():
    demo = dict(MOCK)
    demo["demo_mode"] = True
    demo["scoring_method"] = "demo_heuristic_average"
    with patch("backend.main.analyze_resume_with_gemini", return_value=demo):
        r = client.post("/api/analyze", data={"resume_text": "Python dev", "job_description": "python"})
        prov = r.json()["score_provenance"]
        assert prov["overall_score"]["source"] == "demo_heuristic"
        client.delete(f"/api/history/{r.json()['id']}")