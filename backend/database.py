"""
SQLAlchemy Database models and engine setup.
Supports SQLite (default) and PostgreSQL via DATABASE_URL.
Matches the guide's Starter Data Model:
- analyses(id, user_id, file_name, score, created_at, ...)
- findings(id, analysis_id, type, section, text, suggestion)
- job_descriptions(id, user_id, title, text)
"""

import os
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, ForeignKey
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./resume_ai.db")

# For SQLite, check_same_thread=False is needed for multi-threaded FastAPI
connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class JobDescription(Base):
    __tablename__ = "job_descriptions"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, default="default_user", index=True)
    title = Column(String, nullable=True)
    text = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    analyses = relationship("Analysis", back_populates="job_desc")


class Analysis(Base):
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, default="default_user", index=True)
    file_name = Column(String, nullable=False)
    job_description_id = Column(Integer, ForeignKey("job_descriptions.id"), nullable=True)
    score = Column(Integer, nullable=False)  # Overall Score out of 100
    ats_score = Column(Float, nullable=True)  # Classical TF-IDF Cosine Match %
    summary = Column(Text, nullable=True)
    raw_resume_text = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    job_desc = relationship("JobDescription", back_populates="analyses")
    findings = relationship("Finding", back_populates="analysis", cascade="all, delete-orphan")


class Finding(Base):
    __tablename__ = "findings"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(Integer, ForeignKey("analyses.id"), nullable=False)
    type = Column(String, nullable=False)  # 'weak_bullet', 'skill_matched', 'skill_missing', 'strength', 'section_score'
    section = Column(String, nullable=True)  # 'experience', 'skills', 'education', etc.
    text = Column(Text, nullable=False)  # Original text or item name
    suggestion = Column(Text, nullable=True)  # AI Rewrite or suggestion

    analysis = relationship("Analysis", back_populates="findings")


def init_db():
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
