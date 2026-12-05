"""Tests for the TF-IDF vectorizer tokenization and API compatibility."""
import warnings

import pytest

from src.vectorize import ResumeVectorizer


def test_technical_terms_survive_vectorization():
    v = ResumeVectorizer(max_features=100)
    v.fit(["c++ c# .net node.js ci/cd python"])
    features = set(v.get_feature_names_out())
    for token in ("c++", "c#", ".net", "node.js", "ci/cd"):
        assert token in features


def test_get_feature_names_out_matches_matrix_width():
    v = ResumeVectorizer(max_features=100)
    matrix = v.fit_transform(["python sql", "python docker", "sql aws"])
    assert matrix.shape[1] == len(v.get_feature_names_out())


def test_deprecated_alias_emits_warning():
    v = ResumeVectorizer(max_features=100)
    v.fit(["python machine learning"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        names = v.get_feature_names()
    assert names == v.get_feature_names_out()
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)