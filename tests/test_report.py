"""PDF report generation tests: short and long resumes, validity, and scoping."""
import io
from unittest.mock import patch

from fastapi.testclient import TestClient
from pypdf import PdfReader

from backend.main import app
from backend.database import init_db

init_db()
client = TestClient(app)

MOCK = {
    "overall_score": 77,
    "section_scores": {"impact_and_metrics": 70, "skills_alignment": 80,
                       "structure_and_formatting": 60, "role_relevance": 75},
    "summary": "ok",
    "key_strengths": ["Strong Python", "Delivered APIs"],
    "skill_gaps": {"matched_skills": ["python", "docker"], "missing_skills": ["kubernetes"],
                   "recommended_skills": ["terraform"]},
    "bullet_rewrites": [
        {"original": "did stuff", "rewrite": "[metric] shipped X", "reason": "vague",
         "section": "Experience", "metric_to_measure": "throughput",
         "suggested_action_verbs": ["Led", "Shipped"]}
    ],
    "demo_mode": False,
    "message": None,
    "scoring_method": "gemini_structured",
}


def _analyze(data, files=None):
    with patch("backend.main.analyze_resume_with_gemini", return_value=MOCK):
        r = client.post("/api/analyze", files=files, data=data)
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _pdf_text(content: bytes):
    reader = PdfReader(io.BytesIO(content))
    text = "\n".join((p.extract_text() or "") for p in reader.pages)
    return reader, text


def test_short_resume_report():
    aid = _analyze({"job_description": "python docker kubernetes"},
                   files={"file": ("resume.txt", b"Python developer. Built Docker images.", "text/plain")})
    try:
        r = client.get(f"/api/history/{aid}/report.pdf")
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"
        assert r.content[:4] == b"%PDF"
        reader, text = _pdf_text(r.content)
        assert reader.pages
        assert "resume.txt" in text
        assert "Overall job-match" in text
        assert "ATS keyword" in text
        assert "77" in text
        assert "python" in text.lower()
    finally:
        client.delete(f"/api/history/{aid}")


def test_long_resume_report_multipage():
    long_text = "Python developer. Built APIs and Docker images. " * 4000  # ~ 190k chars
    aid = _analyze({"resume_text": long_text, "job_description": "python docker"})
    try:
        r = client.get(f"/api/history/{aid}/report.pdf")
        assert r.status_code == 200
        reader, text = _pdf_text(r.content)
        assert len(reader.pages) >= 2
        assert "Actionable Improvement Roadmap" in text
        assert "Page 1" in text
    finally:
        client.delete(f"/api/history/{aid}")


def test_report_requires_auth_and_scoping():
    from backend.config import settings
    settings.auth_required = True
    r = client.get("/api/history/1/report.pdf")
    assert r.status_code == 401