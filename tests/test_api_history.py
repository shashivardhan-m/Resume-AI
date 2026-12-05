"""Tests for history persistence and input validation on the API."""
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app
from backend.database import init_db

init_db()
client = TestClient(app)

MOCK = {
    "overall_score": 81,
    "section_scores": {
        "impact_and_metrics": 70,
        "skills_alignment": 82,
        "structure_and_formatting": 88,
        "role_relevance": 75,
    },
    "summary": "ok",
    "key_strengths": ["strength-a"],
    "skill_gaps": {"matched_skills": ["python"], "missing_skills": ["go"], "recommended_skills": ["rust"]},
    "bullet_rewrites": [
        {"original": "did stuff", "rewrite": "[TEMPLATE] x", "reason": "r", "section": "Experience"}
    ],
    "demo_mode": True,
    "message": "Demo mode active.",
    "scoring_method": "demo_heuristic_average",
}


def _cleanup(analysis_id):
    client.delete(f"/api/history/{analysis_id}")


def test_history_roundtrip_preserves_actual_result():
    with patch("backend.main.analyze_resume_with_gemini", return_value=MOCK):
        files = {"file": ("resume.txt", b"Python developer. Built APIs and services.", "text/plain")}
        r = client.post("/api/analyze", files=files, data={"job_description": "python"})
        assert r.status_code == 200, r.text
        created = r.json()
        analysis_id = created["id"]
        try:
            assert created["demo_mode"] is True
            assert created["overall_score"] == 81
            assert created["scoring_method"] == "demo_heuristic_average"

            listing = client.get("/api/history").json()
            assert any(item["id"] == analysis_id for item in listing)

            detail = client.get(f"/api/history/{analysis_id}").json()
            # Faithful retrieval: no reconstruction / fabrication.
            assert detail["overall_score"] == 81
            assert detail["demo_mode"] is True
            assert detail["section_scores"]["skills_alignment"] == 82
            assert detail["skill_gaps"]["recommended_skills"] == ["rust"]
            assert detail["key_strengths"] == ["strength-a"]
            assert detail["bullet_rewrites"][0]["original"] == "did stuff"
        finally:
            _cleanup(analysis_id)

    assert client.get(f"/api/history/{analysis_id}").status_code == 404


def test_missing_input_returns_400():
    r = client.post("/api/analyze", data={"job_description": "jd"})
    assert r.status_code == 400


def test_invalid_file_extension_returns_400():
    r = client.post(
        "/api/analyze",
        files={"file": ("x.exe", b"binary", "application/octet-stream")},
        data={"job_description": "jd"},
    )
    assert r.status_code == 400


def test_oversized_resume_text_returns_413():
    big = "a" * 200001
    r = client.post("/api/analyze", data={"resume_text": big, "job_description": "jd"})
    assert r.status_code == 413