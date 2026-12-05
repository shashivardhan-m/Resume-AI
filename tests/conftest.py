"""Shared test fixtures: hermetic settings + DB reset for the security suite."""
import os
import pytest

# Ensure a clean, local SQLite database for the test session.
os.environ.setdefault("DATABASE_URL", "sqlite:///./test_resume_ai.db")


@pytest.fixture(scope="session", autouse=True)
def _reset_db():
    """Start each test session from a clean schema."""
    from backend.database import engine, Base
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)


@pytest.fixture(autouse=True)
def _hermetic_settings(monkeypatch):
    """Disable rate limiting and Gemini charging by default; tests opt in."""
    from backend.config import settings
    from backend.database import init_db
    from backend.security import rate_limiter, cost_limiter
    from backend import hybrid_matcher as hm

    init_db()
    # Stub the (expensive) hybrid matcher used inside /api/analyze.
    monkeypatch.setattr(hm.hybrid_matcher, "match", lambda resume, jd: {
        "keyword_match": 12.0, "semantic_match": 34.0, "overall_job_match": 40.0,
        "semantic_available": True, "requirements": [], "skill_matches": [],
        "semantic_matches": [], "missing_skills_detail": [], "score_breakdown": [],
        "score_provenance": {},
    })
    prev = (settings.rate_limit_enabled, settings.gemini_api_key,
            settings.auth_required, settings.store_raw_resume, settings.bcrypt_rounds)
    settings.rate_limit_enabled = False
    settings.gemini_api_key = ""
    settings.auth_required = False
    settings.store_raw_resume = False
    settings.bcrypt_rounds = 4
    rate_limiter._hits.clear()
    cost_limiter.reset()
    yield
    (settings.rate_limit_enabled, settings.gemini_api_key,
     settings.auth_required, settings.store_raw_resume, settings.bcrypt_rounds) = prev