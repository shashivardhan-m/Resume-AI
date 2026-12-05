"""Unit tests for the hybrid matcher using synthetic resumes/JDs.

A deterministic fake embedding model is injected so tests are fast and
reproducible and do not require downloading a real model.
"""
import numpy as np
import pytest

from backend import hybrid_matcher as hm
from backend.hybrid_matcher import (
    HybridMatcher,
    HybridConfig,
    HybridWeights,
    extract_skills,
    extract_skills_with_context,
    extract_requirements,
    split_sections,
)


class FakeModel:
    """Deterministic bag-of-words encoder (stable across runs)."""

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True):
        vecs = []
        for t in texts:
            v = np.zeros(32, dtype=float)
            for tok in str(t).lower().split():
                v[sum(ord(c) for c in tok) % 32] += 1.0
            n = np.linalg.norm(v)
            vecs.append(v / n if n else v)
        return np.array(vecs)


@pytest.fixture(autouse=True)
def _use_fake_model(monkeypatch):
    monkeypatch.setattr(hm, "get_embedding_model", lambda name: FakeModel())


RESUME = """Jane Doe
Senior Software Engineer
Experience
2019 - 2023 Backend Developer. Built Python FastAPI services with Docker, AWS, PostgreSQL and CI/CD.
Skills
Python, FastAPI, Docker, Kubernetes, AWS, SQL, PostgreSQL.
Education
B.S. Computer Science.
"""

JD = """Senior Python Backend Engineer
Requirements:
- 5+ years of experience with Python.
- Strong proficiency in FastAPI and REST APIs.
- Experience with Docker and Kubernetes.
- Bachelor's degree in Computer Science required.
- Familiarity with AWS and PostgreSQL.
"""


def test_extract_skills_preserves_technical_terms():
    skills = extract_skills("We use C++, C#, .NET, Node.js and CI/CD daily.")
    for s in ("c++", "c#", ".net", "node.js", "ci/cd"):
        assert s in skills


def test_exact_and_missing_skills():
    matcher = HybridMatcher(HybridConfig())
    result = matcher.match("Python and Docker developer.", "Need Python, Docker and AWS.")
    assert "python" in result["matched_skills"]
    assert "docker" in result["matched_skills"]
    assert "aws" in result["missing_skills"]
    assert result["exact_skill_match"] == pytest.approx(2 / 3 * 100, abs=0.1)


def test_components_and_weights_sum_to_one():
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    for key in ("overall_job_match", "keyword_match", "semantic_match",
                "matched_skills", "missing_skills", "experience_evidence", "requirements"):
        assert key in result
    assert 0.0 <= result["overall_job_match"] <= 100.0
    assert sum(result["weights"].values()) == pytest.approx(1.0, abs=1e-6)
    assert result["is_ats_score"] is False
    assert result["semantic_available"] is True


def test_semantic_fallback_when_model_unavailable(monkeypatch):
    monkeypatch.setattr(hm, "get_embedding_model", lambda name: None)
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    assert result["semantic_available"] is False
    assert result["semantic_match"] is None
    assert result["semantic_whole_doc"] is None
    # Overall still computed from the remaining components.
    assert 0.0 <= result["overall_job_match"] <= 100.0
    assert "semantic" not in result["weights"] or result["weights"].get("semantic", 0) == 0.0


def test_semantic_whole_doc_is_present_when_model_available():
    matcher = HybridMatcher(HybridConfig())
    result = matcher.match(RESUME, JD)
    assert result["semantic_available"] is True
    assert result["semantic_match"] is not None
    assert result["semantic_whole_doc"] is not None
    assert 0.0 <= result["semantic_whole_doc"] <= 100.0


def test_experience_evidence_only_when_stated():
    matcher = HybridMatcher(HybridConfig())
    # JD states 5+ years; resume shows 2019-2023 (~4 years) -> not met.
    result = matcher.match(RESUME, JD)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp, "expected an experience requirement"
    assert exp[0]["experience_met"] is False
    assert result["experience_match"] is not None

    # Resume with 6 explicit years -> met.
    stronger = RESUME.replace("2019 - 2023", "6 years of experience")
    result2 = matcher.match(stronger, JD)
    exp2 = [e for e in result2["experience_evidence"] if "experience_required_years" in e]
    assert exp2[0]["experience_met"] is True


def test_no_penalty_for_personal_characteristics():
    matcher = HybridMatcher(HybridConfig())
    a = matcher.match(RESUME, JD)
    b = matcher.match(RESUME.replace("Jane Doe", "Arjun Patel"), JD)
    assert a["overall_job_match"] == b["overall_job_match"]
    assert a["matched_skills"] == b["matched_skills"]


def test_requirement_level_scores_present():
    result = HybridMatcher(HybridConfig()).match(RESUME, JD)
    assert len(result["requirements"]) >= 1
    for req in result["requirements"]:
        assert "requirement_score" in req
        assert 0.0 <= req["requirement_score"] <= 100.0


def test_weights_are_configurable():
    base = HybridMatcher(HybridConfig(weights=HybridWeights(keyword=0.25, skill=0.35, semantic=0.30, experience=0.10)))
    skill_heavy = HybridMatcher(HybridConfig(weights=HybridWeights(keyword=0.0, skill=1.0, semantic=0.0, experience=0.0)))
    r1 = base.match(RESUME, JD)
    r2 = skill_heavy.match(RESUME, JD)
    assert r1["weights"] != r2["weights"]
    # Skill-heavy overall equals the skill component.
    assert r2["overall_job_match"] == pytest.approx(r2["exact_skill_match"], abs=0.1)


def test_extract_requirements_filters_headings():
    reqs = extract_requirements(JD)
    assert all(r.lower().strip(":# ") != "requirements" for r in reqs)
    assert any("python" in r.lower() for r in reqs)


def test_split_sections_marks_header():
    sections = split_sections(RESUME)
    assert "header" in sections
    assert "experience" in sections
    assert "skills" in sections


def test_skill_aliases_are_matched():
    """Known aliases map to canonical skills (js -> javascript, k8s -> kubernetes)."""
    skills = extract_skills("Experienced with JS, TS, and k8s on AWS.")
    assert "javascript" in skills
    assert "typescript" in skills
    assert "kubernetes" in skills
    assert "aws" in skills


def test_skill_abbreviations_are_matched():
    """Common abbreviations map to canonical skills (ml -> machine learning, dl -> deep learning)."""
    skills = extract_skills("ML and DL engineer with NLP experience.")
    assert "machine learning" in skills
    assert "deep learning" in skills
    assert "nlp" in skills


def test_false_positive_skill_in_unrelated_section():
    """A skill mentioned only as an interest should still be detected (catalog limitation documented)."""
    resume = """
    Interests
    - I enjoy cooking with python and gardening.
    - I like watching kubernetes documentaries.
    """
    skills = extract_skills(resume)
    # The catalog matches verbatim aliases regardless of section context.
    # This is a known limitation: skills in "interests" are treated as demonstrated.
    assert "python" in skills
    assert "kubernetes" in skills


def test_contextual_skill_mention_distinguished_from_exact():
    """Exact match requires verbatim skill/alias in both resume and JD."""
    matcher = HybridMatcher(HybridConfig(semantic_threshold=0.99))
    result = matcher.match(
        "I know javascript and react.",
        "Requirements: TypeScript and React experience."
    )
    matched = set(result["matched_skills"])
    missing = set(result["missing_skills"])
    # "react" is exact; "typescript" is missing (js != ts alias).
    assert "react" in matched
    assert "typescript" in missing


def test_duplicate_text_skills_deduplicated():
    """Same skill mentioned multiple times should appear once in matched skills."""
    result = HybridMatcher(HybridConfig()).match(
        "Python Python Python. Python is great. I love Python.",
        "Requirements: Python and Docker."
    )
    assert result["matched_skills"].count("python") == 1
    assert result["exact_skill_match"] == pytest.approx(50.0, abs=0.1)  # 1 of 2


def test_experience_uses_current_year_not_hardcoded():
    """Present/current should resolve to the actual current year, not 2026."""
    from datetime import date
    current_year = date.today().year
    resume = f"""Experience
Software Engineer
2020 - present
"""
    jd = "Requirements: 3+ years of experience."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp, "expected an experience requirement"
    # 2020 to current_year = current_year - 2020 years
    expected_years = current_year - 2020
    assert exp[0]["experience_evidence_years"] == expected_years
    assert exp[0]["experience_met"] is True


def test_overlapping_date_ranges_are_merged():
    """Concurrent roles shouldn't double-count overlapping years."""
    resume = """Experience
Software Engineer
2020 - 2023
Senior Engineer
2022 - 2024
"""  # overlaps 2022-2023
    jd = "Requirements: 5+ years of experience."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp
    # Merged range: 2020-2024 = 4 years (not 3 + 2 = 5, and not double-counted)
    assert exp[0]["experience_evidence_years"] == 4


def test_degree_matching_uses_word_boundaries():
    """Degree tokens should match whole words only, not substrings."""
    from backend.hybrid_matcher import _resume_degree_level, _requirement_degree
    # "bachelor" inside "bachelorette" should NOT match bachelor's degree level
    assert _resume_degree_level("Bachelorette party planning") == 0
    assert _resume_degree_level("Bachelor of Science in CS") == 1
    assert _resume_degree_level("Master of Arts") == 2
    # Requirement side should also use word boundaries
    assert _requirement_degree("Bachelor's degree required") == 1
    assert _requirement_degree("No degree needed") == 0


# ===== Experience extraction regression tests =====

def test_education_dates_not_counted_as_experience():
    """Dates in education section should not count as work experience."""
    from backend.hybrid_matcher import HybridMatcher, HybridConfig, _resume_years
    # Resume with education dates 2015-2019 but no experience section
    resume = """Education
2015 - 2019 Bachelor of Science in Computer Science
"""
    jd = "Requirements: 3+ years of experience."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp, "expected an experience requirement"
    # Should not find experience from education dates
    assert exp[0]["experience_evidence_years"] is None or exp[0]["experience_evidence_years"] == 0


def test_project_dates_not_counted_as_experience():
    """Dates in projects section should not count as work experience."""
    from backend.hybrid_matcher import HybridMatcher, HybridConfig
    resume = """Projects
2020 - 2021 Personal Project: Built a website
2021 - 2022 Another Project
"""
    jd = "Requirements: 2+ years of experience."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp
    # Should not find experience from project dates (no experience section)
    assert exp[0]["experience_evidence_years"] is None or exp[0]["experience_evidence_years"] == 0


def test_experience_section_dates_counted():
    """Dates in experience section SHOULD count as work experience."""
    from backend.hybrid_matcher import HybridMatcher, HybridConfig
    from datetime import date
    current_year = date.today().year
    resume = f"""Experience
2020 - 2023 Software Engineer at Company
"""
    jd = "Requirements: 3+ years of experience."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp
    # 2020-2023 = 3 years
    assert exp[0]["experience_evidence_years"] == 3
    assert exp[0]["experience_met"] is True


def test_internship_in_experience_section_counted():
    """Internships in experience section should count as experience."""
    from backend.hybrid_matcher import HybridMatcher, HybridConfig
    from datetime import date
    current_year = date.today().year
    resume = """Experience
2021 - 2022 Software Engineering Intern at Startup
"""
    jd = "Requirements: 1+ years of experience."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp
    # 2021-2022 = 1 year
    assert exp[0]["experience_evidence_years"] == 1
    assert exp[0]["experience_met"] is True


def test_overlapping_jobs_merged():
    """Concurrent roles in experience section should not double-count."""
    from backend.hybrid_matcher import HybridMatcher, HybridConfig
    resume = """Experience
2020 - 2023 Software Engineer at Company A
2022 - 2024 Senior Engineer at Company B  # overlaps 2022-2023
"""
    jd = "Requirements: 4+ years of experience."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp
    # Merged: 2020-2024 = 4 years (not 3 + 2 = 5)
    assert exp[0]["experience_evidence_years"] == 4
    assert exp[0]["experience_met"] is True


def test_current_job_uses_dynamic_year():
    """Present/current in experience section should resolve to actual current year."""
    from backend.hybrid_matcher import HybridMatcher, HybridConfig
    from datetime import date
    current_year = date.today().year
    resume = f"""Experience
2021 - present Software Engineer at Company
"""
    jd = f"Requirements: {current_year - 2021}+ years of experience."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp
    assert exp[0]["experience_evidence_years"] == current_year - 2021
    assert exp[0]["experience_met"] is True


def test_explicit_years_statement_in_experience():
    """Explicit 'X years' statement in experience section should be used."""
    from backend.hybrid_matcher import HybridMatcher, HybridConfig
    resume = """Experience
5+ years of experience building backend systems
2020 - 2022 Junior Developer
"""
    jd = "Requirements: 4+ years of experience."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    exp = [e for e in result["experience_evidence"] if "experience_required_years" in e]
    assert exp
    # Explicit "5+ years" should win over date range (2020-2022 = 2 years)
    assert exp[0]["experience_evidence_years"] == 5
    assert exp[0]["experience_met"] is True


def test_missing_experience_section_returns_unknown():
    """When no experience section exists and no dates found, return None."""
    from backend.hybrid_matcher import _resume_years
    resume = """Skills
Python, JavaScript, React
"""
    # No experience section, no date ranges
    assert _resume_years(resume) is None


def test_explicit_years_without_experience_section():
    """Explicit 'X years' in text without experience section falls back to whole text."""
    from backend.hybrid_matcher import _resume_years
    resume = "5+ years of experience in software engineering"
    # Falls back to whole text, finds explicit years
    assert _resume_years(resume) == 5


# --------------------------- Skill-context classification ---------------------------
def test_extract_skills_with_context_tags_skills_section():
    resume = """Skills
Python, JavaScript, React
Experience
Software Engineer at Acme
Used java and docker.
"""
    matches = {m.canonical: m for m in extract_skills_with_context(resume)}
    assert matches["python"].context == "skills"
    assert matches["javascript"].context == "skills"
    assert matches["react"].context == "skills"
    assert matches["java"].context == "experience"
    assert matches["docker"].context == "experience"


def test_extract_skills_with_context_tags_project_section():
    resume = """Projects
Built a web app using react and node.js.
Experience
Software Engineer
Used python at work.
"""
    matches = {m.canonical: m for m in extract_skills_with_context(resume)}
    assert matches["react"].context == "project"
    assert matches["node.js"].context == "project"
    assert matches["python"].context == "experience"


def test_extract_skills_with_context_tags_education_section():
    resume = """Education
BS Computer Science
Skills
Python, SQL
"""
    matches = {m.canonical: m for m in extract_skills_with_context(resume)}
    assert matches["python"].context == "skills"
    assert matches["sql"].context == "skills"


def test_extract_skills_with_context_tags_interest_as_unknown():
    resume = """Interests
I enjoy cooking with python and gardening.
Skills
JavaScript
"""
    matches = {m.canonical: m for m in extract_skills_with_context(resume)}
    # "interests" is not a recognized section -> "unknown"
    assert matches["python"].context == "unknown"
    assert matches["javascript"].context == "skills"


def test_extract_skills_with_context_returns_skill_match_objects():
    resume = """Skills:
Python
"""
    matches = extract_skills_with_context(resume)
    assert len(matches) == 1
    assert matches[0].canonical == "python"
    assert matches[0].context == "skills"
    assert matches[0].category == "programming_language"
    assert matches[0].evidence == "Python"


def test_extract_skills_with_context_empty_text():
    assert extract_skills_with_context("") == []


def test_classify_skill_context_separates_demonstrated_and_mentioned():
    """Skills from skills/experience/project are 'demonstrated'; others 'mentioned'."""
    from backend.hybrid_matcher import classify_skill_context, extract_skills_with_context
    resume = """Skills
Python, JavaScript
Experience
Used docker and kubernetes.
Education
BS in CS with SQL coursework.
Interests
I like python for fun.
"""
    matches = extract_skills_with_context(resume)
    classified = classify_skill_context(matches)
    # Skills from Skills section
    assert "python" in classified["demonstrated"]
    assert "javascript" in classified["demonstrated"]
    # Skills from Experience section
    assert "docker" in classified["demonstrated"]
    assert "kubernetes" in classified["demonstrated"]
    # SQL from Education -> mentioned
    assert "sql" in classified["mentioned"]
    # Python from Interests (unknown) -> mentioned (even though also in skills)
    # Note: deduplication keeps first context, which is "skills" for python
    # So python should be in demonstrated
    assert "python" in classified["demonstrated"]


def test_get_demonstrated_skills_returns_only_demonstrated():
    """get_demonstrated_skills returns only skills from skills/experience/project."""
    from backend.hybrid_matcher import get_demonstrated_skills
    resume = """Skills
Python, JavaScript
Experience
Used docker.
Education
SQL coursework.
Interests
I like react.
"""
    demonstrated = get_demonstrated_skills(resume)
    assert "python" in demonstrated
    assert "javascript" in demonstrated
    assert "docker" in demonstrated
    assert "sql" not in demonstrated  # education
    assert "react" not in demonstrated  # interests -> unknown


def test_skill_context_in_hybrid_match_output():
    """Hybrid matcher output includes skill_context classification."""
    from backend.hybrid_matcher import HybridMatcher, HybridConfig
    resume = """Skills
Python, JavaScript
Experience
Used docker.
Education
SQL coursework.
"""
    jd = "Requirements: Python, docker, and SQL."
    result = HybridMatcher(HybridConfig()).match(resume, jd)
    assert "skill_context" in result
    ctx = result["skill_context"]
    assert "demonstrated" in ctx
    assert "mentioned" in ctx
    assert "python" in ctx["demonstrated"]
    assert "javascript" in ctx["demonstrated"]
    assert "docker" in ctx["demonstrated"]
    assert "sql" in ctx["mentioned"]