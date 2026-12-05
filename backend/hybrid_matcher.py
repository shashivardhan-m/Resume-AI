"""
Hybrid resume<->job matching engine with explainability.

The classical TF-IDF baseline (``backend.ats_engine``) is kept as one component.
This module adds a configurable, explainable hybrid matcher whose output is
grounded in evidence and clearly separates *measured* signals from *LLM*
judgments elsewhere in the app.

Every skill match / missing skill / score component carries:
- what was detected, where (verbatim resume evidence), which JD requirement it
  relates to, why it matters, and how to improve;
- a match type (``exact`` or ``semantic``) and a confidence/similarity measure
  whose meaning is stated explicitly.

Design guarantees
-----------------
* No arbitrary constant is multiplied onto cosine similarity; every component
  is a documented ratio in [0, 1] (reported as 0-100).
* The score is a *job-suitability* heuristic, NOT a real ATS score and NOT a
  measure of resume quality. Personal characteristics are never read or scored.
* The embedding model is configurable and cached; if it cannot load, semantic
  scoring is disabled and the overall score is recomputed from the rest.
"""

from __future__ import annotations

import os
import re
import logging
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple, Any

from src.preprocess import TextPreprocessor
from src.vectorize import ResumeVectorizer
from src.similarity import SimilarityCalculator

logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")

# Meaning strings shown in the UI next to confidence values.
CONFIDENCE_MEANING = {
    "exact": "Exact alias match (confidence 1.0): the skill name or a known alias appears verbatim in both the resume and the job description.",
    "semantic": "Semantic cosine similarity (0-1): how close the resume text is in meaning to the requirement. Higher = more similar. This is a measured embedding similarity, not a probability or a hiring decision.",
}


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class HybridWeights:
    keyword: float = 0.25
    skill: float = 0.35
    semantic: float = 0.30
    experience: float = 0.10

    def normalized(self, available: List[str]) -> Dict[str, float]:
        avail = {k: getattr(self, k) for k in available}
        total = sum(v for v in avail.values() if v > 0)
        if total <= 0:
            n = len(available) or 1
            return {k: 1.0 / n for k in available}
        return {k: (v / total if v > 0 else 0.0) for k, v in avail.items()}


@dataclass
class HybridConfig:
    weights: HybridWeights = field(default_factory=HybridWeights)
    model_name: str = DEFAULT_MODEL
    max_requirements: int = 12
    semantic_threshold: float = 0.35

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
            semantic_threshold=float(os.getenv("SEMANTIC_THRESHOLD", "0.35")),
        )


# ---------------------------------------------------------------------------
# Skill ontology (alias-aware, categorised, provenance-tracked)
# ---------------------------------------------------------------------------
from dataclasses import dataclass, field as dataclass_field


@dataclass
class SkillEntry:
    """A single skill in the ontology."""

    canonical: str
    aliases: List[str] = dataclass_field(default_factory=list)
    abbreviations: List[str] = dataclass_field(default_factory=list)
    category: str = "uncategorised"
    related: List[str] = dataclass_field(default_factory=list)


@dataclass
class SkillMatch:
    """A detected skill match with provenance."""

    canonical: str
    matched_phrase: str  # verbatim text that triggered the match
    match_type: str  # "exact" | "alias" | "abbreviation"
    evidence: str  # verbatim line from the resume containing the match
    category: str


# Canonical skill ontology. Each entry lists aliases (alternate names) and
# abbreviations (short forms). Matching is case-insensitive with word-boundary
# regexes so that "k8s" matches kubernetes but "kindergarten" does not.
SKILL_ONTOLOGY: Dict[str, SkillEntry] = {
    "python": SkillEntry("python", aliases=["py"], category="programming_language"),
    "javascript": SkillEntry(
        "javascript", aliases=["js"], category="programming_language"
    ),
    "typescript": SkillEntry(
        "typescript", aliases=["ts"], category="programming_language"
    ),
    "java": SkillEntry("java", category="programming_language"),
    "c++": SkillEntry("c++", aliases=["cpp"], category="programming_language"),
    "c#": SkillEntry("c#", aliases=["c sharp", "csharp"], category="programming_language"),
    ".net": SkillEntry(".net", aliases=["dotnet", "asp.net"], category="framework"),
    "node.js": SkillEntry("node.js", aliases=["nodejs", "node"], category="runtime"),
    "react": SkillEntry("react", aliases=["react.js", "reactjs"], category="framework"),
    "go": SkillEntry("go", aliases=["golang", "go lang"], category="programming_language"),
    "rust": SkillEntry("rust", category="programming_language"),
    "sql": SkillEntry("sql", category="database"),
    "postgresql": SkillEntry("postgresql", aliases=["postgres"], category="database"),
    "mysql": SkillEntry("mysql", category="database"),
    "mongodb": SkillEntry("mongodb", aliases=["mongo"], category="database"),
    "redis": SkillEntry("redis", category="database"),
    "docker": SkillEntry("docker", category="infrastructure"),
    "kubernetes": SkillEntry("kubernetes", aliases=["k8s"], category="infrastructure"),
    "aws": SkillEntry("aws", aliases=["amazon web services"], category="cloud"),
    "azure": SkillEntry("azure", category="cloud"),
    "gcp": SkillEntry("gcp", aliases=["google cloud"], category="cloud"),
    "git": SkillEntry("git", aliases=["github", "gitlab"], category="version_control"),
    "ci/cd": SkillEntry("ci/cd", aliases=["cicd", "continuous integration", "continuous delivery"], category="devops"),
    "rest api": SkillEntry("rest api", aliases=["restful", "rest"], category="api"),
    "graphql": SkillEntry("graphql", category="api"),
    "machine learning": SkillEntry(
        "machine learning", abbreviations=["ml"], category="ml_ai"
    ),
    "deep learning": SkillEntry("deep learning", abbreviations=["dl"], category="ml_ai"),
    "nlp": SkillEntry("nlp", aliases=["natural language processing"], category="ml_ai"),
    "data science": SkillEntry("data science", category="ml_ai"),
    "pandas": SkillEntry("pandas", category="ml_ai"),
    "pytorch": SkillEntry("pytorch", aliases=["torch"], category="ml_ai"),
    "tensorflow": SkillEntry("tensorflow", aliases=["tf"], category="ml_ai"),
    "spark": SkillEntry("spark", aliases=["pyspark"], category="data_engineering"),
    "kafka": SkillEntry("kafka", category="data_engineering"),
    "terraform": SkillEntry("terraform", category="infrastructure"),
    "ansible": SkillEntry("ansible", category="infrastructure"),
    "linux": SkillEntry("linux", category="operating_system"),
    "bash": SkillEntry("bash", aliases=["shell scripting"], category="operating_system"),
    "agile": SkillEntry("agile", aliases=["scrum"], category="methodology"),
    "microservices": SkillEntry("microservices", aliases=["microservice"], category="architecture"),
    "system design": SkillEntry("system design", aliases=["distributed systems"], category="architecture"),
    "testing": SkillEntry("testing", aliases=["unit testing", "pytest", "jest", "test automation"], category="methodology"),
}

# Build lookup: every alias/abbreviation/canonical name -> canonical skill.
_ALIAS_TO_CANONICAL: Dict[str, str] = {}
_ABBREV_TO_CANONICAL: Dict[str, str] = {}
for _canonical, _entry in SKILL_ONTOLOGY.items():
    _ALIAS_TO_CANONICAL[_canonical] = _canonical
    for _alias in _entry.aliases:
        _ALIAS_TO_CANONICAL[_alias] = _canonical
    for _abbrev in _entry.abbreviations:
        _ABBREV_TO_CANONICAL[_abbrev] = _canonical

# Compile regex patterns for all matchable forms (canonical + aliases + abbreviations).
_MATCH_PATTERNS: List[Tuple[str, str, str, re.Pattern]] = []
for _canonical, _entry in SKILL_ONTOLOGY.items():
    forms = [(_canonical, "exact")] + [(a, "alias") for a in _entry.aliases] + [(ab, "abbreviation") for ab in _entry.abbreviations]
    for _form, _match_type in forms:
        _MATCH_PATTERNS.append(
            (_canonical, _form, _match_type, re.compile(rf"(?<![a-z0-9]){re.escape(_form)}(?![a-z0-9])"))
        )


def extract_skills(text: str) -> List[str]:
    """Return canonical skill names found in ``text`` (backward compatible).

    Uses the ontology: canonical names, aliases, and abbreviations all map to
    their canonical skill. Returns deduplicated canonical names in order of
    first appearance.
    """
    return [m.canonical for m in extract_skills_detailed(text)]


def extract_skills_detailed(text: str) -> List[SkillMatch]:
    """Return detailed skill matches with provenance.

    Each match includes the canonical skill, the verbatim phrase that was
    matched, the match type (exact/alias/abbreviation), and the line of
    evidence from the text.
    """
    if not text:
        return []
    low = text.lower()
    found: Dict[str, SkillMatch] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line_low = line.lower()
        for canonical, form, match_type, pattern in _MATCH_PATTERNS:
            if canonical in found:
                continue
            if pattern.search(line_low):
                found[canonical] = SkillMatch(
                    canonical=canonical,
                    matched_phrase=form,
                    match_type=match_type,
                    evidence=line,
                    category=SKILL_ONTOLOGY[canonical].category,
                )
    return list(found.values())


def find_evidence(text: str, skill: str) -> Optional[str]:
    """Return the first verbatim line in ``text`` that mentions ``skill``."""
    if not text:
        return None
    pats = [p for canonical, _, _, p in _MATCH_PATTERNS if canonical == skill]
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if any(p.search(low) for p in pats):
            return line
    return None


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

_REQ_STOP_LINES = {
    "requirements", "requirement", "responsibilities", "qualifications", "skills",
    "nice to have", "preferred", "what you'll do", "what you will do", "about the role",
}


def extract_requirements(jd: str, max_items: int = 12) -> List[str]:
    if not jd:
        return []
    chunks: List[str] = []
    for raw in jd.splitlines():
        line = raw.strip(" -*•\t")
        if len(line) < 8:
            continue
        if line.lower().strip(":# ") in _REQ_STOP_LINES:
            continue
        for sent in re.split(r"(?<=[.!?])\s+", line):
            sent = sent.strip()
            if len(sent) >= 8 and _REQ_KEYWORDS.search(sent) and sent.lower().strip(":# ") not in _REQ_STOP_LINES:
                chunks.append(sent)
    seen = set()
    unique = []
    for c in chunks:
        if c.lower() not in seen:
            seen.add(c.lower())
            unique.append(c)
    return unique[:max_items]


def requirement_for_skill(jd: str, skill: str) -> Optional[str]:
    """Return the JD line that mentions ``skill`` (the related requirement)."""
    ev = find_evidence(jd, skill)
    return ev if ev else skill


# ---------------------------------------------------------------------------
# Experience / qualification evidence
# ---------------------------------------------------------------------------
_DEGREE_LEVELS = {"bachelor": 1, "b.s": 1, "bs": 1, "master": 2, "m.s": 2, "ms": 2, "phd": 3, "ph.d": 3}
_YEARS_RE = re.compile(r"(\d{1,2})\+?\s*(?:years|yrs)", re.IGNORECASE)


_CURRENT_YEAR = date.today().year


def _parse_date_ranges(text: str) -> List[Tuple[int, int]]:
    """Extract (start_year, end_year) ranges from text.

    "Present"/"current" maps to the current year. Overlapping/adjacent ranges
    are merged so a candidate isn't double-counted for concurrent roles.
    """
    ranges: List[Tuple[int, int]] = []
    pattern = re.compile(
        r"((?:19|20)\d{2})\s*[-–to]+\s*((?:19|20)\d{2}|present|current)", re.IGNORECASE
    )
    for m in pattern.finditer(text):
        start = int(m.group(1))
        end_raw = m.group(2).lower()
        end = _CURRENT_YEAR if end_raw in ("present", "current") else int(end_raw)
        if end < start:
            start, end = end, start
        ranges.append((start, end))
    if not ranges:
        return []
    ranges.sort()
    merged: List[Tuple[int, int]] = [ranges[0]]
    for start, end in ranges[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + 1:  # overlapping or adjacent
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _resume_years(text: str) -> Optional[float]:
    """Total years of experience from explicit statements and merged date ranges.

    Explicit "X years" statements take the max; date-range spans contribute
    their merged duration (avoids double-counting concurrent roles).
    """
    explicit = [int(m) for m in _YEARS_RE.findall(text)]
    years = max(explicit) if explicit else 0.0
    merged = _parse_date_ranges(text)
    range_years = sum(end - start for start, end in merged)
    years = max(years, float(range_years))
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
        if re.search(rf"(?<![a-z]){re.escape(token)}(?![a-z])", low):
            level = max(level, lvl)
    return level


# ---------------------------------------------------------------------------
# Model cache + semantic helpers
# ---------------------------------------------------------------------------
_MODEL_CACHE: Dict[str, Any] = {}


def get_embedding_model(name: str):
    if name in _MODEL_CACHE:
        return _MODEL_CACHE[name]
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(name)
        _MODEL_CACHE[name] = model
        logger.info("Loaded embedding model '%s'.", name)
        return model
    except Exception as e:  # pragma: no cover
        logger.warning("Embedding model '%s' unavailable: %s", name, type(e).__name__)
        _MODEL_CACHE[name] = None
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
    def __init__(self, config: Optional[HybridConfig] = None):
        self.config = config or HybridConfig.from_env()
        self.preprocessor = TextPreprocessor()
        self.vectorizer = ResumeVectorizer(max_features=5000, ngram_range=(1, 2))
        self.calculator = SimilarityCalculator()
        self._model = None
        self._model_loaded = False

    def _get_model(self):
        if not self._model_loaded:
            self._model = get_embedding_model(self.config.model_name)
            self._model_loaded = True
        return self._model

    def _keyword_score(self, resume_text: str, jd_text: str) -> float:
        clean_jd = self.preprocessor.preprocess(jd_text)
        clean_res = self.preprocessor.preprocess(resume_text)
        if not clean_jd.strip() or not clean_res.strip():
            return 0.0
        matrix = self.vectorizer.fit_transform([clean_jd, clean_res])
        raw = float(self.calculator.cosine_similarity_score(matrix[0], matrix[1]))
        return round(max(0.0, min(1.0, raw)) * 100.0, 1)

    def _semantic(self, resume_sections: Dict[str, str], requirements: List[str]):
        """Return (scores01, best_section_names, whole_doc_score01, model_name).

        scores01: per-requirement best cosine vs any resume *section*.
        best_section_names: name of the section achieving that best score.
        whole_doc_score01: per-requirement cosine vs the full resume body
            (all sections minus header, joined). This is a fallback signal that
            does not depend on section splitting quality.
        model_name: name of the embedding model, or None if unavailable.
        """
        model = self._get_model()
        if model is None or not requirements:
            return [None] * len(requirements), [None] * len(requirements), [None] * len(requirements), None
        sec_names = [n for n in resume_sections.keys() if n != "header"]
        sec_texts = [resume_sections[n] for n in sec_names]
        whole_text = "\n".join(sec_texts) if sec_texts else ""
        if not sec_texts and not whole_text:
            return [None] * len(requirements), [None] * len(requirements), [None] * len(requirements), self.config.model_name
        try:
            all_texts = sec_texts + ([whole_text] if whole_text else [])
            emb = model.encode(all_texts, normalize_embeddings=True, convert_to_numpy=True)
            req_emb = model.encode(requirements, normalize_embeddings=True, convert_to_numpy=True)
        except Exception as e:  # pragma: no cover
            logger.warning("Embedding failed: %s", type(e).__name__)
            return [None] * len(requirements), [None] * len(requirements), [None] * len(requirements), None
        n_sec = len(sec_names)
        whole_idx = n_sec  # last embedding is whole-doc, if present
        has_whole = bool(whole_text)
        scores, best, whole_scores = [], [], []
        for r_idx in range(len(requirements)):
            best_s, best_i = 0.0, 0
            for s_idx in range(n_sec):
                c = _cosine(req_emb[r_idx], emb[s_idx])
                if c > best_s:
                    best_s, best_i = c, s_idx
            scores.append(round(best_s, 4))
            best.append(sec_names[best_i] if sec_names else None)
            if has_whole:
                whole_scores.append(round(float(_cosine(req_emb[r_idx], emb[whole_idx])), 4))
            else:
                whole_scores.append(None)
        return scores, best, whole_scores, self.config.model_name

    def match(self, resume_text: str, job_description: str) -> Dict[str, Any]:
        if not resume_text or not job_description:
            raise ValueError("resume_text and job_description are required")

        sections = split_sections(resume_text)
        requirements = extract_requirements(job_description, self.config.max_requirements)
        resume_body = "\n".join(v for k, v in sections.items() if k != "header") or resume_text
        if not any(k != "header" for k in sections):
            sections = dict(sections)
            sections["resume"] = resume_body

        keyword = self._keyword_score(resume_body, job_description)

        resume_skills = set(extract_skills(resume_text))
        jd_skills = set(extract_skills(job_description))

        sem_scores, sem_sections, sem_whole, model_used = self._semantic(sections, requirements)
        # Map each requirement to its semantic score + best matching section text + whole-doc score.
        req_sem: Dict[str, Tuple[Optional[float], Optional[str], Optional[float]]] = {}
        for req, sc, sec, whole in zip(requirements, sem_scores, sem_sections, sem_whole):
            req_sem[req] = (sc, sections.get(sec) if sec else None, whole)

        # --- Skill matches (exact) + semantic coverage + missing detail ---
        skill_matches: List[Dict[str, Any]] = []
        semantic_matches: List[Dict[str, Any]] = []
        missing_detail: List[Dict[str, Any]] = []
        matched_skills: List[str] = []
        missing_skills: List[str] = []

        for skill in sorted(jd_skills):
            jd_req = requirement_for_skill(job_description, skill)
            resume_ev = find_evidence(resume_text, skill)
            if skill in resume_skills:
                matched_skills.append(skill)
                skill_matches.append({
                    "skill": skill,
                    "match_type": "exact",
                    "confidence": 1.0,
                    "confidence_meaning": CONFIDENCE_MEANING["exact"],
                    "resume_evidence": resume_ev,
                    "jd_requirement": jd_req,
                    "why_it_matters": f"The job description asks for {skill}; the resume shows it, so it is a direct match.",
                    "how_to_improve": f"Keep {skill} visible and add a concrete, verifiable example of using it.",
                })
                continue
            # Not exact: check semantic coverage via the requirement that mentions it.
            sc, best_sec_text, whole_sec_score = req_sem.get(jd_req, (None, None, None))
            if sc is not None and sc >= self.config.semantic_threshold:
                semantic_matches.append({
                    "skill": skill,
                    "match_type": "semantic",
                    "confidence": sc,
                    "confidence_meaning": CONFIDENCE_MEANING["semantic"],
                    "resume_evidence": best_sec_text,
                    "jd_requirement": jd_req,
                    "why_it_matters": f"The requirement mentions {skill}; the resume is semantically close but does not name it exactly.",
                    "how_to_improve": f"State {skill} explicitly if you have used it, with a verifiable example.",
                })
            else:
                missing_skills.append(skill)
                missing_detail.append({
                    "skill": skill,
                    "jd_requirement": jd_req,
                    "why_missing": (
                        f"'{skill}' is required by the job description but was not found verbatim in the resume"
                        + (" and no resume section was semantically close enough." if sc is not None else ".")
                    ),
                    "can_be_false_positive": True,
                })

        skill_component = (len(matched_skills) / len(jd_skills) * 100.0) if jd_skills else None

        # --- Experience / qualification evidence ---
        exp_evidence: List[Dict[str, Any]] = []
        resume_years = _resume_years(resume_text)
        resume_degree = _resume_degree_level(resume_text)
        exp_met = 0
        exp_total = 0
        for req, sem in zip(requirements, sem_scores):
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

        # --- Per-requirement combined score ---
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

        sem_vals = [s for s in sem_scores if s is not None]
        semantic_component = round(sum(sem_vals) / len(sem_vals) * 100.0, 1) if sem_vals else None
        whole_vals = [s for s in sem_whole if s is not None]
        semantic_whole_doc = round(sum(whole_vals) / len(whole_vals) * 100.0, 1) if whole_vals else None

        comps: Dict[str, Optional[float]] = {
            "keyword": keyword, "skill": skill_component,
            "semantic": semantic_component, "experience": experience_component,
        }
        available = [k for k, v in comps.items() if v is not None]
        weights = self.config.weights.normalized(available)
        overall = sum(comps[k] * weights[k] for k in available)

        # --- Measured score breakdown (no LLM judgment here) ---
        method = {
            "keyword": "TF-IDF cosine similarity(resume body, JD) * 100.",
            "skill": "exact matched JD skills / total JD skills * 100.",
            "semantic": "mean over JD requirements of max cosine vs resume sections * 100.",
            "experience": "met experience/degree requirements / stated requirements * 100.",
        }
        score_breakdown = []
        for k in available:
            score_breakdown.append({
                "component": k,
                "value": round(comps[k], 1),
                "weight": round(weights[k], 3),
                "contribution": round(comps[k] * weights[k], 2),
                "method": method[k],
                "source": "measured",
            })

        return {
            "overall_job_match": round(overall, 1),
            "components": {k: (round(v, 1) if v is not None else None) for k, v in comps.items()},
            "weights": {k: round(v, 3) for k, v in weights.items()},
            "keyword_match": keyword,
            "semantic_match": semantic_component,
            "semantic_whole_doc": semantic_whole_doc,
            "exact_skill_match": round(skill_component, 1) if skill_component is not None else None,
            "experience_match": round(experience_component, 1) if experience_component is not None else None,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            # --- Explainability additions ---
            "skill_matches": skill_matches,
            "semantic_matches": semantic_matches,
            "missing_skills_detail": missing_detail,
            "score_breakdown": score_breakdown,
            "score_provenance": {
                "overall_job_match": "measured",
                "components": "measured",
                "note": "All hybrid components are computed mathematically from text (TF-IDF cosine, set overlap, embedding cosine). None are LLM opinions.",
            },
            "experience_evidence": exp_evidence,
            "requirements": req_results,
            "semantic_model": model_used,
            "semantic_available": semantic_component is not None,
            "is_ats_score": False,
            "score_type": "job_suitability_heuristic",
            "explanation": {
                "keyword": method["keyword"], "skill": method["skill"],
                "semantic": method["semantic"], "experience": method["experience"],
                "overall": "weighted sum of available components (weights renormalised).",
            },
            "note": (
                "Job-suitability heuristic only; NOT a real ATS score and NOT a measure of "
                "resume quality. Personal characteristics are never used."
            ),
        }


hybrid_matcher = HybridMatcher()