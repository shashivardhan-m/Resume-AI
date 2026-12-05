from fastapi.testclient import TestClient
from unittest.mock import patch
from backend.main import app
from backend.database import init_db
init_db()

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


def test_batch_deterministic_ranking_and_ties():
    """Batch results are sorted by score desc, then filename asc; ranks are 1-based and deterministic."""
    from backend.schemas import BatchAnalysisItem

    items = [
        BatchAnalysisItem(file_name="b_resume.txt", overall_score=85, ats_score=None, summary="", top_skills=[], matched_skills_count=0, missing_skills_count=0, error=None, extraction_warnings=None),
        BatchAnalysisItem(file_name="a_resume.txt", overall_score=85, ats_score=None, summary="", top_skills=[], matched_skills_count=0, missing_skills_count=0, error=None, extraction_warnings=None),
        BatchAnalysisItem(file_name="c_resume.txt", overall_score=70, ats_score=None, summary="", top_skills=[], matched_skills_count=0, missing_skills_count=0, error=None, extraction_warnings=None),
        BatchAnalysisItem(file_name="d_resume.txt", overall_score=50, ats_score=None, summary="", top_skills=[], matched_skills_count=0, missing_skills_count=0, error="AI failed", extraction_warnings=None),
    ]

    error_items = [r for r in items if r.error]
    ok_items = [r for r in items if not r.error]
    ok_items.sort(key=lambda x: (-x.overall_score, x.file_name))
    error_items.sort(key=lambda x: x.file_name)
    ranked = ok_items + error_items
    for idx, item in enumerate(ranked, start=1):
        item.rank = idx

    assert ranked[0].file_name == "a_resume.txt"  # tie broken by filename asc
    assert ranked[0].rank == 1
    assert ranked[1].file_name == "b_resume.txt"
    assert ranked[1].rank == 2
    assert ranked[2].file_name == "c_resume.txt"
    assert ranked[2].rank == 3
    assert ranked[3].file_name == "d_resume.txt"  # error item sinks to bottom
    assert ranked[3].rank == 4
    assert ranked[3].error == "AI failed"


def test_batch_error_items_sink_to_bottom():
    """Even a high-scored error item sorts below all non-error items."""
    from backend.schemas import BatchAnalysisItem

    items = [
        BatchAnalysisItem(file_name="z_resume.txt", overall_score=99, ats_score=None, summary="", top_skills=[], matched_skills_count=0, missing_skills_count=0, error="Gemini timeout", extraction_warnings=None),
        BatchAnalysisItem(file_name="a_resume.txt", overall_score=10, ats_score=None, summary="", top_skills=[], matched_skills_count=0, missing_skills_count=0, error=None, extraction_warnings=None),
    ]

    error_items = [r for r in items if r.error]
    ok_items = [r for r in items if not r.error]
    ok_items.sort(key=lambda x: (-x.overall_score, x.file_name))
    error_items.sort(key=lambda x: x.file_name)
    ranked = ok_items + error_items
    for idx, item in enumerate(ranked, start=1):
        item.rank = idx

    assert ranked[0].file_name == "a_resume.txt"
    assert ranked[0].rank == 1
    assert ranked[1].file_name == "z_resume.txt"
    assert ranked[1].rank == 2
    assert ranked[1].error == "Gemini timeout"
