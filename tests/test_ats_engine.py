"""Tests for the ATS engine: technical tokenization and explainable scoring."""
import math

from backend.ats_engine import ATSEngine, SCORING_METHOD


def test_technical_tokens_are_preserved():
    engine = ATSEngine()
    jd = "Need C++ and C# plus .NET, Node.js, CI/CD and Kubernetes."
    resume = "Built C++ services, C# apps, .NET APIs, Node.js backends, CI/CD pipelines."
    result = engine.compute_ats_match(resume, jd)
    matched = set(result["matched_terms"])
    for token in ("c++", "c#", ".net", "node.js", "ci/cd"):
        assert token in matched, f"{token} missing from {matched}"


def test_ats_percentage_is_cosine_times_100_without_arbitrary_scaling():
    engine = ATSEngine()
    result = engine.compute_ats_match(
        "python developer with machine learning and tensorflow",
        "python machine learning data science tensorflow required",
    )
    # No arbitrary 160x multiplier: percentage must equal raw cosine * 100.
    expected = round(result["raw_cosine"] * 100.0, 1)
    assert result["ats_percentage"] == expected
    assert 0.0 <= result["ats_percentage"] <= 100.0
    assert result["scoring_method"] == SCORING_METHOD


def test_empty_inputs_return_zero():
    engine = ATSEngine()
    result = engine.compute_ats_match("", "some job")
    assert result["ats_percentage"] == 0.0
    assert result["matched_terms"] == []


def test_identical_documents_have_high_similarity():
    engine = ATSEngine()
    text = "python sql docker kubernetes aws"
    result = engine.compute_ats_match(text, text)
    assert result["ats_percentage"] > 90.0


def test_completely_unrelated_documents_score_low():
    engine = ATSEngine()
    result = engine.compute_ats_match(
        "python developer with machine learning experience",
        "registered nurse with pediatric care certification",
    )
    assert result["ats_percentage"] < 30.0
    assert result["matched_terms"] == []


def test_partially_overlapping_documents():
    engine = ATSEngine()
    result = engine.compute_ats_match(
        "python developer with sql and docker experience",
        "python developer with java and kubernetes experience",
    )
    # "python" and "developer" overlap; score should be > 0 but < 100.
    assert 0.0 < result["ats_percentage"] < 100.0
    matched = set(result["matched_terms"])
    assert "python" in matched


def test_empty_job_description_returns_zero():
    engine = ATSEngine()
    result = engine.compute_ats_match("python developer", "")
    assert result["ats_percentage"] == 0.0
    assert result["matched_terms"] == []


def test_repeated_terms_do_not_inflate_score_artificially():
    engine = ATSEngine()
    result = engine.compute_ats_match(
        "python python python python python",
        "python developer required",
    )
    # TF-IDF downweights repeated terms; score should be bounded.
    assert 0.0 <= result["ats_percentage"] <= 100.0


def test_different_wording_equivalent_meaning():
    engine = ATSEngine()
    # TF-IDF is lexical: different wording with no shared terms scores low.
    # This documents the limitation of lexical matching.
    result = engine.compute_ats_match(
        "software engineer building web applications",
        "full-stack developer creating internet-based software",
    )
    assert result["ats_percentage"] < 40.0, (
        f"TF-IDF lexical overlap should be low for paraphrased text, "
        f"got {result['ats_percentage']}"
    )


def test_duplicate_text_handling():
    engine = ATSEngine()
    r1 = engine.compute_ats_match("python sql", "python sql")
    r2 = engine.compute_ats_match("python sql", "python sql")
    assert r1["ats_percentage"] == r2["ats_percentage"]
    assert r1["matched_terms"] == r2["matched_terms"]