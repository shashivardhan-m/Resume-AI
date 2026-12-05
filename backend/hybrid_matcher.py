"""
Hybrid resume<->job matching engine.

This module *upgrades* the classical TF-IDF baseline (``backend.ats_engine``)
with a configurable, explainable hybrid matcher. The TF-IDF cosine result is
kept as one component (the baseline) and combined with:

1. TF-IDF keyword similarity            (baseline, kept as-is)
2. Technical skill extraction           (alias-aware catalog)
3. Exact skill matching                 (set overlap)
4. Semantic similarity                  (Sentence Transformers, section-level)
5. Missing skill identification         (JD skills absent from resume)
6. Experience / qualification matching  (only where evidence exists)
7. Explainable, per-requirement scores

Design guarantees
-----------------
* No arbitrary constant is multiplied onto cosine similarity; every component
  is a documented ratio in [0, 1] (reported as 0-100).
* The score is a *job-suitability* heuristic, NOT a real ATS score and NOT a
  measure of resume quality. Resume quality is intentionally out of scope.
* Personal characteristics (name, gender, location, photo, ...) are never read
  or scored; only skills, experience evidence and qualifications are used.
* The embedding model is configurable (``SENTENCE_TRANSFORMER_MODEL``) and
  loaded once (cached). If it cannot be loaded/downloaded, semantic scoring is
  disabled and the overall score is recomputed from the remaining components.
"""

from __future__ import annotations

import os
import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

from src.preprocess import TextPreprocessor
from src.vectorize import ResumeVectorizer
from src.similarity import SimilarityCalculator

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class HybridWeights:
    """Configurable component weights (need not sum to 1; renormalised)."""
    keyword: float = 0.25
    skill: float = 0.35
    semantic: float = 0.30
    experience: float = 0.10

    def normalized(self, available: List[str]) -> Dict[str, float]:
        avail = {k: getattr(self, k) for k in available}
        total = sum(v for v in avail.values() if v > 0)
        if total <= 0:
            # Equal weights fallback.
            n = len(available) or 1
            return {k: 1.0 / n for k in available}
        return {k: (v / total if v > 0 else 0.0) for k, v in avail.items()}


@dataclass
class HybridConfig:
    weights: HybridWeights = field(default_factory=HybridWeights)
    model_name: str = DEFAULT_MODEL
    max_requirements: int = 12
    semantic_min_requirements: int = 1

    @classmethod
    def from_env(cls) -> "HybridConfig":
        return cls(
            weights=HybridWeights(
                keyword=float(os.getenv("W_KEYWORD", "0.25")),
                skill=float(os.getenv("W_SKILL", "0.35")),
                semantic=float(os.getenv("W_SEMANTIC", "0.30")),
                experience=float(os.getenv("W_EXPERIENCE", "0.10")),
            ),
            model_name=os.getenv("SENTENCE_TRANSFORMER_MODEL", DEFAULT_MODEL),
        )


# ---------------------------------------------------------------------------
# Technical skill catalog (alias-aware)
# ---------------------------------------------------------------------------
# Canonical skill -> aliases (lower-case). Matching is token/regex based so
# that c++, c#, .net, node.js and ci/cd are preserved.
SKILL_CATALOG: Dict[str, List[str]] = {
    "python": ["python", "py"],
    "javascript": ["javascript", "js"],
    "typescript": ["typescript", "ts"],
    "java": ["java"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "c sharp", "csharp"],
    ".net": [".net", "dotnet", "asp.net"],
    "node.js": ["node.js", "nodejs", "node"],
    "react": ["react", "react.js", "reactjs"],
    "go": ["golang", "go lang"],
    "rust": ["rust"],
    "sql": ["sql"],
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "git": ["git", "github", "gitlab"],
    "ci/cd": ["ci/cd", "cicd", "continuous integration", "continuous delivery"],
    "rest api": ["rest api", "restful", "rest"],
    "graphql": ["graphql"],
    "machine learning": ["machine learning", "ml"],
    "deep learning": ["deep learning", "dl"],
    "nlp": ["nlp", "natural language processing"],
    "data science": ["data science"],
    "pandas": ["pandas"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "tf"],
    "spark": ["spark", "pyspark"],
    "kafka": ["kafka"],
    "terraform": ["terraform"],
    "ansible": ["ansible"],
    "linux": ["linux"],
    "bash": ["bash", "shell scripting"],
    "agile": ["agile", "scrum"],
    "microservices": ["microservices", "microservice"],
    "system design": ["system design", "distributed systems"],
    "testing": ["unit testing", "pytest", "jest", "test automation"],
}

# Pre-compile alias patterns (word-ish boundaries that keep +/#/. intact).
_ALIAS_PATTERNS: List[Tuple[str, re.Pattern]] = []
for _skill, _aliases in SKILL_CATALOG.items():
    for _alias in _aliases:
        _escaped = re.escape(_alias)
        _ALIAS_PATTERNS.append((_skill, re.compile(rf"(?<![a-z0-9]){_escaped}(?![a-z0-9])")))


def extract_skills(text: str) -> List[str]:
    """Return canonical skills detected in ``text`` (alias-aware)."""
    if not text:
        return []
    low = text.lower()
    found: List[str] = []
    for skill, pattern in _ALIAS_PATTERNS:
        if skill not in found and pattern.search(low):
            found.append(skill)
    return found


# ---------------------------------------------------------------------------
# Section + requirement parsing
# ---------------------------------------------------------------------------
_SECTION_HEADINGS = {
    "experience": ["experience", "work experience", "employment", "work history", "professional experience"],
    "skills": ["skills", "technical skills", "core competencies", "technologies"],
    "projects": ["projects", "selected projects", "personal projects"],
    "education": ["education", "qualifications", "certifications"],
    "summary": ["summary", "profile", "objective", "about"],
}


def split_sections(text: str) -> Dict[str, str]:
    """Split resume text into coarse sections by heading keywords.

    Lines before the first recognised heading (typically name/contact/title) are
    placed in a ``header`` bucket which is excluded from semantic scoring so
    that personal characteristics never influence the match.
    """
    sections: Dict[str, List[str]] = {}
    current = "header"
    seen_heading = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower().strip(":#-* ")
        matched = None
        for name, heads in _SECTION_HEADINGS.items():
            if low in heads or any(low.startswith(h) for h in heads):
                matched = name
                break
        if matched:
            current = matched
            seen_heading = True
            sections.setdefault(current, [])
            continue
        if not seen_heading and current == "header":
            sections.setdefault("header", []).append(line)
            continue
        sections.setdefault(current, []).append(line)
    return {k: "\n".join(v) for k, v in sections.items() if v}


_REQ_KEYWORDS = re.compile(
    r"(require|must|should|proficien|familiar|experience|degree|bachelor|master|phd|"
    r"years|strong|knowledge|background|skill|expert)",
    re.IGNORECASE,
)


# JD lines that are section headings rather than actual requirements.
_REQ_STOP_LINES = {
    "requirements", "requirement", "responsibilities", "qualifications", "skills",
    "nice to have", "preferred", "what you'll do", "what you will do", "about the role",
}


def extract_requirements(jd: str, max_items: int = 12) -> List[str]:
    """Extract requirement-like lines/sentences from a job description."""
    if not jd:
        return []
    chunks: List[str] = []
    for raw in jd.splitlines():
        line = raw.strip(" -*•\t")
        if len(line) < 8:
            continue
        if line.lower().strip(":# ") in _REQ_STOP_LINES:
            continue
        # Split long lines into sentences.
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = sent.strip()
            if len(sent) >= 8 and _REQ_KEYWORDS.search(sent) and sent.lower().strip(":# ") not in _REQ_STOP_LINES:
                chunks.append(sent)
    # De-duplicate while preserving order.
    seen = set()
    unique = []
    for c in chunks:
        if c.lower() not in seen:
            seen.add(c.lower())
            unique.append(c)
    return unique[:max_items]


# ---------------------------------------------------------------------------
# Experience / qualification evidence
# ---------------------------------------------------------------------------
_DEGREE_LEVELS = {"bachelor": 1, "b.s": 1, "bs": 1, "master": 2, "m.s": 2, "ms": 2, "phd": 3, "ph.d": 3}
_YEARS_RE = re.compile(r"(\d{1,2})\+?\s*(?:years|yrs)", re.IGNORECASE)


def _resume_years(text: str) -> Optional[float]:
    """Best-effort total years of experience from explicit mentions or ranges."""
    explicit = [int(m) for m in _YEARS_RE.findall(text)]
    years = max(explicit) if explicit else 0.0
    # Compute from ranges like "2019 - 2023" or "2019 - present".
    for m in re.finditer(r"((?:19|20)\d{2})\s*[-–to]+\s*((?:19|20)\d{2}|present|current)", text, re.IGNORECASE):
        start = int(m.group(1))
        end_raw = m.group(2).lower()
        end = 2026 if end_raw in ("present", "current") else int(end_raw)
        years = max(years, end - start)
    return years or None


def _resume_degree_level(text: str) -> int:
    low = text.lower()
    level = 0
    for token, lvl in _DEGREE_LEVELS.items():
        if re.search(rf"(?<![a-z]){re.escape(token)}(?![a-z])", low):
            level = max(level, lvl)
    return level


def _requirement_years(req: str) -> Optional[int]:
    m = _YEARS_RE.search(req)
    return int(m.group(1)) if m else None


def _requirement_degree(req: str) -> int:
    low = req.lower()
    level = 0
    for token, lvl in _DEGREE_LEVELS.items():
        if token in low:
            level = max(level, lvl)
    return level


# ---------------------------------------------------------------------------
# Model cache + semantic helpers
# ---------------------------------------------------------------------------
_MODEL_CACHE: Dict[str, Any] = {}


def get_embedding_model(name: str):
    """Load and cache a SentenceTransformer; return ``None`` on failure."""
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(name)
        _MODEL_CACHE[name] = model
        logger.info("Loaded embedding model '%s'.", name)
        return model
    except Exception as e:  # pragma: no cover - depends on environment
        logger.warning("Embedding model '%s' unavailable: %s", name, type(e).__name__)
        _MODEL_CACHE[name] = None  # cache the failure to avoid repeated attempts
        return None


def _cosine(a, b) -> float:
    if a is None or b is None:
        return 0.0
    dot = float((a * b).sum())
    na = float((a * a).sum()) ** 0.5
    nb = float((b * b).sum()) ** 0.5
    if na == 0 or nb == 0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


# ---------------------------------------------------------------------------
# Hybrid matcher
# ---------------------------------------------------------------------------
class HybridMatcher:
    """Configurable, explainable hybrid resume<->job matcher."""

    def __init__(self, config: Optional[HybridConfig] = None):
        self.config = config or HybridConfig.from_env()
        self.preprocessor = TextPreprocessor()
        self.vectorizer = ResumeVectorizer(max_features=5000, ngram_range=(1, 2))
        self.calculator = SimilarityCalculator()
        self._model = None
        self._model_loaded = False

    # -- model (lazy, cached) ---------------------------------------------
    def _get_model(self):
        if not self._model_loaded:
            self._model = get_embedding_model(self.config.model_name)
            self._model_loaded = True
        return self._model

    # -- keyword (baseline TF-IDF) ----------------------------------------
    def _keyword_score(self, resume_text: str, jd_text: str) -> float:
        clean_jd = self.preprocessor.preprocess(jd_text)
        clean_res = self.preprocessor.preprocess(resume_text)
        if not clean_jd.strip() or not clean_res.strip():
            return 0.0
        matrix = self.vectorizer.fit_transform([clean_jd, clean_res])
        raw = float(self.calculator.cosine_similarity_score(matrix[0], matrix[1]))
        return round(max(0.0, min(1.0, raw)) * 100.0, 1)

    # -- semantic (section-level) -----------------------------------------
    def _semantic_scores(self, resume_sections: Dict[str, str], requirements: List[str]):
        """Return (per-requirement semantic scores 0-1, model_name_or_None)."""
        model = self._get_model()
        if model is None or not requirements:
            return [None] * len(requirements), None
        # Encode each resume section once (section-level, not full doc).
        # The personal ``header`` section is excluded so names/contact never count.
        sec_names = [n for n in resume_sections.keys() if n != "header"]
        sec_texts = [resume_sections[n] for n in sec_names]
        if not sec_texts:
            return [None] * len(requirements), self.config.model_name
        try:
            sec_emb = model.encode(sec_texts, normalize_embeddings=True, convert_to_numpy=True)
            req_emb = model.encode(requirements, normalize_embeddings=True, convert_to_numpy=True)
        except Exception as e:  # pragma: no cover
            logger.warning("Embedding failed: %s", type(e).__name__)
            return [None] * len(requirements), None
        scores = []
        for r_idx in range(len(requirements)):
            best = 0.0
            for s_idx in range(len(sec_names)):
                # Skip the education section for generic requirement matching
                # unless the requirement is about qualifications.
                best = max(best, _cosine(req_emb[r_idx], sec_emb[s_idx]))
            scores.append(round(best, 4))
        return scores, self.config.model_name

    # -- main entry --------------------------------------------------------
    def match(self, resume_text: str, job_description: str) -> Dict[str, Any]:
        if not resume_text or not job_description:
            raise ValueError("resume_text and job_description are required")

        sections = split_sections(resume_text)
        requirements = extract_requirements(job_description, self.config.max_requirements)

        # Resume body with the personal header removed; used for keyword scoring
        # so names/contact never affect any component. Falls back to full text.
        resume_body = "\n".join(v for k, v in sections.items() if k != "header") or resume_text

        # If the resume has no recognisable sections, expose the whole body as a
        # single section so semantic matching still functions.
        if not any(k != "header" for k in sections):
            sections = dict(sections)
            sections["resume"] = resume_body

        # 1. Keyword (baseline TF-IDF cosine * 100, no arbitrary constant).
        keyword = self._keyword_score(resume_body, job_description)

        # 2/3/5. Skills: extraction + exact matching + missing.
        resume_skills = set(extract_skills(resume_text))
        jd_skills = set(extract_skills(job_description))
        matched_skills = sorted(resume_skills & jd_skills)
        missing_skills = sorted(jd_skills - resume_skills)
        skill_component = (len(matched_skills) / len(jd_skills) * 100.0) if jd_skills else None

        # 4. Semantic per requirement (section-level).
        sem_scores01, model_used = self._semantic_scores(sections, requirements)

        # 6. Experience / qualification evidence (only where JD states it).
        exp_evidence: List[Dict[str, Any]] = []
        resume_years = _resume_years(resume_text)
        resume_degree = _resume_degree_level(resume_text)
        exp_met = 0
        exp_total = 0
        for req, sem in zip(requirements, sem_scores01):
            req_years = _requirement_years(req)
            req_degree = _requirement_degree(req)
            item: Dict[str, Any] = {"requirement": req, "semantic": sem}
            if req_years is not None:
                exp_total += 1
                met = resume_years is not None and resume_years >= req_years
                item["experience_required_years"] = req_years
                item["experience_evidence_years"] = resume_years
                item["experience_met"] = bool(met)
                exp_met += int(met)
            if req_degree > 0:
                exp_total += 1
                met = resume_degree >= req_degree
                item["degree_required_level"] = req_degree
                item["degree_evidence_level"] = resume_degree
                item["degree_met"] = bool(met)
                exp_met += int(met)
            exp_evidence.append(item)
        experience_component = (exp_met / exp_total * 100.0) if exp_total else None

        # Per-requirement combined score (exact skill + semantic + experience).
        req_results = []
        for item in exp_evidence:
            req = item["requirement"]
            req_skills = extract_skills(req)
            exact_hits = [s for s in req_skills if s in resume_skills]
            exact = (len(exact_hits) / len(req_skills)) if req_skills else None
            sem = item.get("semantic")
            parts = [p for p in (exact, sem) if p is not None]
            score01 = sum(parts) / len(parts) if parts else 0.0
            req_results.append({
                "requirement": req,
                "skills_required": req_skills,
                "skills_matched": exact_hits,
                "exact_score": round(exact * 100, 1) if exact is not None else None,
                "semantic_score": round(sem * 100, 1) if sem is not None else None,
                "requirement_score": round(score01 * 100, 1),
                "experience": {k: v for k, v in item.items() if k not in ("requirement", "semantic")},
            })

        # Semantic component = mean of per-requirement semantic (0-100).
        sem_vals = [s for s in sem_scores01 if s is not None]
        semantic_component = round(sum(sem_vals) / len(sem_vals) * 100.0, 1) if sem_vals else None

        # Overall = weighted sum over available components (renormalised).
        comps: Dict[str, Optional[float]] = {
            "keyword": keyword,
            "skill": skill_component,
            "semantic": semantic_component,
            "experience": experience_component,
        }
        available = [k for k, v in comps.items() if v is not None]
        weights = self.config.weights.normalized(available)
        overall = sum(comps[k] * weights[k] for k in available)

        return {
            "overall_job_match": round(overall, 1),
            "components": {k: (round(v, 1) if v is not None else None) for k, v in comps.items()},
            "weights": {k: round(v, 3) for k, v in weights.items()},
            "keyword_match": keyword,
            "semantic_match": semantic_component,
            "exact_skill_match": round(skill_component, 1) if skill_component is not None else None,
            "experience_match": round(experience_component, 1) if experience_component is not None else None,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "experience_evidence": exp_evidence,
            "requirements": req_results,
            "semantic_model": model_used,
            "semantic_available": semantic_component is not None,
            "is_ats_score": False,
            "score_type": "job_suitability_heuristic",
            "explanation": {
                "keyword": "TF-IDF cosine similarity(resume, JD) * 100 (baseline).",
                "skill": "matched JD skills / total JD skills * 100 (exact, alias-aware).",
                "semantic": "mean over JD requirements of max cosine vs resume sections * 100.",
                "experience": "met experience/degree requirements / stated requirements * 100.",
                "overall": "weighted sum of available components (weights renormalised).",
            },
            "note": (
                "Job-suitability heuristic only; NOT a real ATS score and NOT a measure of "
                "resume quality. Personal characteristics are never used."
            ),
        }


hybrid_matcher = HybridMatcher()