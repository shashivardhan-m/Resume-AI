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