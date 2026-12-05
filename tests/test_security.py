"""Security tests: authentication, per-user scoping, upload validation, rate
limiting, password hashing, raw-content privacy, and secret non-disclosure."""
from unittest.mock import patch
import uuid

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.config import settings
from datetime import timedelta
from backend.database import init_db, SessionLocal, User, utcnow
from backend.security import rate_limiter

init_db()
client = TestClient(app)

MOCK = {
    "overall_score": 70,
    "section_scores": {"impact_and_metrics": 70, "skills_alignment": 70,
                       "structure_and_formatting": 70, "role_relevance": 70},
    "summary": "ok",
    "key_strengths": [],
    "skill_gaps": {"matched_skills": ["python"], "missing_skills": [], "recommended_skills": []},
    "bullet_rewrites": [],
    "demo_mode": True,
    "message": None,
    "scoring_method": "demo_heuristic_average",
}


def _register(email, password="password123"):
    r = client.post("/api/auth/register", json={"email": email, "password": password})
    assert r.status_code == 200, r.text
    return r.json()["access_token"]


def _auth(token):
    return {"Authorization": f"Bearer {token}"}


def _make_analysis(token=None):
    headers = _auth(token) if token else {}
    with patch("backend.main.analyze_resume_with_gemini", return_value=MOCK):
        r = client.post(
            "/api/analyze",
            files={"file": ("resume.txt", b"Python developer built APIs.", "text/plain")},
            data={"job_description": "python"},
            headers=headers,
        )
    assert r.status_code == 200, r.text
    return r.json()["id"]


# --------------------------- Authentication ---------------------------
def test_register_login_me():
    settings.auth_required = True
    email = f"alice+{uuid.uuid4().hex[:8]}@example.com"
    token = _register(email)
    r = client.get("/api/auth/me", headers=_auth(token))
    assert r.status_code == 200
    assert r.json()["email"] == email

    r = client.post("/api/auth/login", json={"email": email, "password": "password123"})
    assert r.status_code == 200 and r.json()["access_token"]


def test_login_wrong_password_401():
    email = f"bob+{uuid.uuid4().hex[:8]}@example.com"
    _register(email)
    r = client.post("/api/auth/login", json={"email": email, "password": "wrongpass"})
    assert r.status_code == 401


def test_password_is_hashed_not_plaintext():
    email = f"carol+{uuid.uuid4().hex[:8]}@example.com"
    _register(email, "supersecret1")
    db = SessionLocal()
    try:
        user = db.query(User).filter(User.email == email).first()
        assert user.password_hash != "supersecret1"
        assert user.password_hash.startswith("$2")
    finally:
        db.close()


# --------------------------- Authorization ----------------------------
def test_unauthenticated_access_blocked_when_required():
    settings.auth_required = True
    r = client.get("/api/history")
    assert r.status_code == 401
    r = client.post("/api/analyze", data={"resume_text": "x", "job_description": "y"})
    assert r.status_code == 401


def test_cross_user_access_denied():
    settings.auth_required = True
    token_a = _register(f"dave+{uuid.uuid4().hex[:8]}@example.com")
    token_b = _register(f"erin+{uuid.uuid4().hex[:8]}@example.com")

    analysis_id = _make_analysis(token_a)

    # B cannot read A's record (404, not 403 -> no existence leak).
    assert client.get(f"/api/history/{analysis_id}", headers=_auth(token_b)).status_code == 404
    # B cannot delete A's record.
    assert client.delete(f"/api/history/{analysis_id}", headers=_auth(token_b)).status_code == 404
    # B's history does not contain A's record.
    listing = client.get("/api/history", headers=_auth(token_b)).json()
    assert all(item["id"] != analysis_id for item in listing)
    # A can still access it.
    assert client.get(f"/api/history/{analysis_id}", headers=_auth(token_a)).status_code == 200

    client.delete(f"/api/history/{analysis_id}", headers=_auth(token_a))


# --------------------------- Upload validation ------------------------
def test_invalid_pdf_signature_rejected():
    r = client.post(
        "/api/analyze",
        files={"file": ("x.pdf", b"not a real pdf", "application/pdf")},
        data={"job_description": "jd"},
    )
    assert r.status_code == 400


def test_binary_masquerading_as_text_rejected():
    r = client.post(
        "/api/analyze",
        files={"file": ("x.txt", b"abc\x00def", "text/plain")},
        data={"job_description": "jd"},
    )
    assert r.status_code == 400


def test_empty_file_rejected():
    r = client.post(
        "/api/analyze",
        files={"file": ("empty.txt", b"", "text/plain")},
        data={"job_description": "jd"},
    )
    assert r.status_code == 400


def test_disallowed_extension_rejected():
    r = client.post(
        "/api/analyze",
        files={"file": ("x.exe", b"MZbinary", "application/octet-stream")},
        data={"job_description": "jd"},
    )
    assert r.status_code == 400


# --------------------------- Rate limiting ----------------------------
def test_rate_limit_returns_429():
    settings.rate_limit_enabled = True
    rate_limiter.limit = 3
    try:
        statuses = []
        with patch("backend.main.analyze_resume_with_gemini", return_value=MOCK):
            for _ in range(5):
                r = client.post("/api/analyze", data={"resume_text": "python dev", "job_description": "python"})
                statuses.append(r.status_code)
        assert 429 in statuses
        assert statuses[0] == 200
    finally:
        rate_limiter.limit = settings.rate_limit_per_minute
        rate_limiter._hits.clear()


# --------------------------- Privacy ----------------------------------
def test_raw_resume_not_stored_by_default():
    settings.store_raw_resume = False
    analysis_id = _make_analysis()
    detail = client.get(f"/api/history/{analysis_id}").json()
    assert detail["raw_resume_text"] is None
    client.delete(f"/api/history/{analysis_id}")


def test_raw_resume_stored_when_enabled():
    settings.store_raw_resume = True
    try:
        analysis_id = _make_analysis()
        detail = client.get(f"/api/history/{analysis_id}").json()
        assert detail["raw_resume_text"] and "Python" in detail["raw_resume_text"]
        client.delete(f"/api/history/{analysis_id}")
    finally:
        settings.store_raw_resume = False


def test_secrets_not_exposed_by_health():
    settings.gemini_api_key = "SUPERSECRETKEY123"
    try:
        r = client.get("/api/health")
        body = r.json()
        assert "gemini_api_key" not in body
        assert "SUPERSECRETKEY123" not in r.text
    finally:
        settings.gemini_api_key = ""


def test_retention_purge_removes_old_analyses_only():
    from backend.database import SessionLocal, Analysis
    from backend.main import purge_expired
    from backend.database import utcnow
    from datetime import timedelta

    db = SessionLocal()
    try:
        # Old analysis (45 days ago)
        old = Analysis(
            user_id="user1", file_name="old.txt", score=50, ats_score=None,
            summary="old", key_strengths="[]", section_scores="{}",
            recommended_skills="[]", created_at=utcnow() - timedelta(days=45),
        )
        # Recent analysis (2 days ago)
        recent = Analysis(
            user_id="user1", file_name="recent.txt", score=80, ats_score=None,
            summary="recent", key_strengths="[]", section_scores="{}",
            recommended_skills="[]", created_at=utcnow() - timedelta(days=2),
        )
        db.add(old)
        db.add(recent)
        db.commit()
        old_id, recent_id = old.id, recent.id

        # Purge with 30-day retention -> old removed, recent kept.
        import backend.main as m
        m.settings.retention_days = 30
        try:
            removed = purge_expired()
            assert removed == 1
            assert db.query(Analysis).filter(Analysis.id == old_id).first() is None
            assert db.query(Analysis).filter(Analysis.id == recent_id).first() is not None
        finally:
            m.settings.retention_days = 0

        # With retention_days=0, nothing is purged.
        removed = purge_expired()
        assert removed == 0
        assert db.query(Analysis).filter(Analysis.id == recent_id).first() is not None
    finally:
        db.query(Analysis).filter(Analysis.id.in_([old_id, recent_id])).delete()
        db.commit()
        db.close()


# --------------------------- Gemini usage endpoint auth ---------------------------
def test_gemini_usage_requires_auth():
    """Unauthenticated access to /api/gemini/usage must be rejected when auth is required."""
    settings.auth_required = True
    try:
        r = client.get("/api/gemini/usage")
        assert r.status_code in (401, 403), r.text
    finally:
        settings.auth_required = False


def test_gemini_usage_authenticated():
    """Authenticated access to /api/gemini/usage succeeds with aggregate counts only."""
    settings.auth_required = True
    try:
        email = f"dave+{uuid.uuid4().hex[:8]}@example.com"
        token = _register(email)
        r = client.get("/api/gemini/usage", headers=_auth(token))
        assert r.status_code == 200, r.text
        body = r.json()
        assert "usage" in body
        assert "model" in body
        # No secrets exposed.
        assert "gemini_api_key" not in r.text
    finally:
        settings.auth_required = False