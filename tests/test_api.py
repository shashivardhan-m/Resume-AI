from fastapi.testclient import TestClient
from unittest.mock import patch
from backend.main import app
from backend.database import Base, engine
Base.metadata.create_all(bind=engine)

client = TestClient(app)

def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200

def test_analyze_sample():
    with open("data/resumes/resume1.txt") as f:
        resume_text = f.read()
    with open("data/job_description.txt") as f:
        jd = f.read()
    mock = {"overall_score": 80, "keyword_match_score": 70, "semantic_similarity_score": 75, "formatting_score": 90, "summary": "ok", "key_strengths": [], "section_scores": {"impact_and_metrics":70,"skills_alignment":70,"structure_and_formatting":70,"role_relevance":70}, "skill_gaps": {"matched_skills":[],"missing_skills":[]}, "bullet_rewrites": [], "demo_mode": True}
    with patch("backend.main.analyze_resume_with_gemini", return_value=mock):
        files = {"file": ("resume1.txt", resume_text.encode(), "text/plain")}
        data = {"job_description": jd}
        r = client.post("/api/analyze", files=files, data=data)
        assert r.status_code == 200
        body = r.json()
        assert "overall_score" in body

def test_invalid_upload():
    r = client.post("/api/analyze", files={"file": ("x.exe", b"binary", "application/octet-stream")}, data={"job_description": "jd"})
    assert r.status_code in (400, 422, 500)
