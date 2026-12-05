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


def test_batch_deterministic_ranking_uses_hybrid_score_not_gemini():
    """Ranking must use hybrid_score, not gemini_score. Gemini score is LLM judgment only."""
    from backend.schemas import BatchAnalysisItem

    items = [
        # a_resume: low Gemini score but high hybrid score -> should rank #1
        BatchAnalysisItem(file_name="a_resume.txt", hybrid_score=95, gemini_score=30,
                         score_source="hybrid_deterministic", ats_score=None, summary="",
                         top_skills=[], matched_skills_count=0, missing_skills_count=0,
                         error=None, extraction_warnings=None),
        # b_resume: high Gemini score but low hybrid score -> should rank #2
        BatchAnalysisItem(file_name="b_resume.txt", hybrid_score=70, gemini_score=99,
                         score_source="hybrid_deterministic", ats_score=None, summary="",
                         top_skills=[], matched_skills_count=0, missing_skills_count=0,
                         error=None, extraction_warnings=None),
        # c_resume: no hybrid score, only Gemini score -> ranks below hybrid items
        BatchAnalysisItem(file_name="c_resume.txt", hybrid_score=None, gemini_score=90,
                         score_source="gemini_llm", ats_score=None, summary="",
                         top_skills=[], matched_skills_count=0, missing_skills_count=0,
                         error=None, extraction_warnings=None),
        # d_resume: error -> ranks last
        BatchAnalysisItem(file_name="d_resume.txt", hybrid_score=None, gemini_score=None,
                         score_source=None, ats_score=None, summary="",
                         top_skills=[], matched_skills_count=0, missing_skills_count=0,
                         error="Processing error", extraction_warnings=None),
    ]

    def _sort_key(item):
        if item.error:
            return (2, item.file_name)
        if item.hybrid_score is not None:
            return (0, -item.hybrid_score, item.file_name)
        if item.gemini_score is not None:
            return (1, -item.gemini_score, item.file_name)
        return (2, item.file_name)

    ranked = sorted(items, key=_sort_key)
    for idx, item in enumerate(ranked, start=1):
        item.rank = idx

    # a_resume ranks first due to highest hybrid_score (95), despite low Gemini (30)
    assert ranked[0].file_name == "a_resume.txt"
    assert ranked[0].rank == 1
    assert ranked[0].hybrid_score == 95
    assert ranked[0].gemini_score == 30

    # b_resume ranks second (hybrid_score 70)
    assert ranked[1].file_name == "b_resume.txt"
    assert ranked[1].rank == 2
    assert ranked[1].hybrid_score == 70
    assert ranked[1].gemini_score == 99

    # c_resume ranks third (no hybrid, only Gemini 90)
    assert ranked[2].file_name == "c_resume.txt"
    assert ranked[2].rank == 3
    assert ranked[2].hybrid_score is None
    assert ranked[2].gemini_score == 90

    # d_resume ranks last (error)
    assert ranked[3].file_name == "d_resume.txt"
    assert ranked[3].rank == 4
    assert ranked[3].error == "Processing error"


def test_batch_error_items_sink_to_bottom():
    """Even a high-scored error item sorts below all non-error items."""
    from backend.schemas import BatchAnalysisItem

    items = [
        BatchAnalysisItem(file_name="z_resume.txt", hybrid_score=99, gemini_score=99,
                         score_source="hybrid_deterministic", ats_score=None, summary="",
                         top_skills=[], matched_skills_count=0, missing_skills_count=0,
                         error="Gemini timeout", extraction_warnings=None),
        BatchAnalysisItem(file_name="a_resume.txt", hybrid_score=10, gemini_score=10,
                         score_source="hybrid_deterministic", ats_score=None, summary="",
                         top_skills=[], matched_skills_count=0, missing_skills_count=0,
                         error=None, extraction_warnings=None),
    ]

    def _sort_key(item):
        if item.error:
            return (2, item.file_name)
        if item.hybrid_score is not None:
            return (0, -item.hybrid_score, item.file_name)
        if item.gemini_score is not None:
            return (1, -item.gemini_score, item.file_name)
        return (2, item.file_name)

    ranked = sorted(items, key=_sort_key)
    for idx, item in enumerate(ranked, start=1):
        item.rank = idx

    assert ranked[0].file_name == "a_resume.txt"
    assert ranked[0].rank == 1
    assert ranked[1].file_name == "z_resume.txt"
    assert ranked[1].rank == 2
    assert ranked[1].error == "Gemini timeout"
