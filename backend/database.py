"""
SQLAlchemy Database models and engine setup.
Supports SQLite (default) and PostgreSQL via DATABASE_URL.

Data model:
- analyses(id, file_name, score, ats_score, summary, section_scores,
           key_strengths, demo_mode, message, scoring_method, raw_resume_text, ...)
- findings(id, analysis_id, type, section, text, suggestion)
- job_descriptions(id, title, text)
"""

import os
import json
from datetime import datetime, timezone
from sqlalchemy import (
    create_engine, Column, Integer, String, Float, Text, DateTime, ForeignKey, Boolean, inspect, text,
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

_DEFAULT_DATABASE_URL = (
    "sqlite:////tmp/resume_ai.db" if os.getenv("VERCEL") else "sqlite:///./resume_ai.db"
)
DATABASE_URL = os.getenv("DATABASE_URL", _DEFAULT_DATABASE_URL)

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def utcnow() -> datetime:
    """Timezone-aware UTC timestamp (replaces deprecated datetime.utcnow)."""
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)
    password_hash = Column(String, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=utcnow)


class JobDescription(Base):
    __tablename__ = "job_descriptions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, default="default_user", index=True)
    title = Column(String, nullable=True)
    text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=utcnow)

    analyses = relationship("Analysis", back_populates="job_desc")


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, default="default_user", index=True)
    file_name = Column(String, nullable=False)
    job_description_id = Column(Integer, ForeignKey("job_descriptions.id"), nullable=True)
    score = Column(Integer, nullable=False)  # Overall score out of 100
    ats_score = Column(Float, nullable=True)  # TF-IDF cosine match %
    keyword_match = Column(Float, nullable=True)  # persisted keyword similarity %
    semantic_match = Column(Float, nullable=True)  # persisted semantic similarity %
    semantic_whole_doc = Column(Float, nullable=True)  # whole-document semantic similarity %
    summary = Column(Text, nullable=True)
    # Full structured result persisted so history is faithful (not reconstructed).
    section_scores = Column(Text, nullable=True)      # JSON
    key_strengths = Column(Text, nullable=True)       # JSON
    recommended_skills = Column(Text, nullable=True)  # JSON
    demo_mode = Column(Boolean, default=False, nullable=False)
    message = Column(Text, nullable=True)
    scoring_method = Column(String, nullable=True)
    raw_resume_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=utcnow)

    job_desc = relationship("JobDescription", back_populates="analyses")
    findings = relationship("Finding", back_populates="analysis", cascade="all, delete-orphan")


class Finding(Base):
    __tablename__ = "findings"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    type = Column(String, nullable=False)  # 'weak_bullet', 'skill_matched', 'skill_missing'
    section = Column(String, nullable=True)
    text = Column(Text, nullable=False)
    suggestion = Column(Text, nullable=True)

    analysis = relationship("Analysis", back_populates="findings")


# Columns added after the initial release; used to migrate old SQLite files.
_NEW_COLUMNS = {
    "section_scores": "TEXT",
    "key_strengths": "TEXT",
    "recommended_skills": "TEXT",
    "demo_mode": "BOOLEAN DEFAULT 0",
    "message": "TEXT",
    "scoring_method": "VARCHAR",
    "keyword_match": "FLOAT",
    "semantic_match": "FLOAT",
}


def _migrate_sqlite() -> None:
    """Add any missing columns to an existing SQLite ``analyses`` table."""
    if not DATABASE_URL.startswith("sqlite"):
        return
    inspector = inspect(engine)
    if "analyses" not in inspector.get_table_names():
        return
    existing = {col["name"] for col in inspector.get_columns("analyses")}
    with engine.begin() as conn:
        for column, ddl in _NEW_COLUMNS.items():
            if column not in existing:
                conn.execute(text(f'ALTER TABLE analyses ADD COLUMN {column} {ddl}'))


def init_db():
    Base.metadata.create_all(bind=engine)
    _migrate_sqlite()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def dumps(value) -> str:
    """Serialize a value to a JSON string for storage (None -> None)."""
    if value is None:
        return None
    return json.dumps(value)


def loads(value):
    """Deserialize a JSON string from storage (None/invalid -> fallback)."""
    if not value:
        return None
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None