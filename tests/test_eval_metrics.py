"""Unit tests for evaluation metrics with hand-computed expected values."""
import math

from src.eval.metrics import (
    ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank,
    evaluate_ranking, skill_extraction_prf,
)


def test_precision_recall_at_k():
    grades = [3, 0, 2, 0, 1]
    assert precision_at_k(grades, 3) == 2 / 3
    assert recall_at_k(grades, 3) == 1.0  # 2 relevant total, both in top-3


def test_reciprocal_rank():
    assert reciprocal_rank([0, 3, 2]) == 0.5
    assert reciprocal_rank([0, 0, 1]) == 0.0  # grade 1 is below relevant threshold


def test_ndcg_perfect_and_zero():
    assert ndcg_at_k([3, 3, 3], 3) == 1.0
    assert ndcg_at_k([0, 0, 0], 3) == 0.0


def test_ndcg_known_value():
    # DCG = (2^3-1)/log2(2) + (2^2-1)/log2(3) = 7 + 3/1.585 = 8.893
    # IDCG (ideal [3,2]) = 7 + 3/1.585 = 8.893 -> nDCG = 1.0
    assert math.isclose(ndcg_at_k([3, 2], 2), 1.0, rel_tol=1e-9)


def test_evaluate_ranking_aggregates():
    out = evaluate_ranking([[3, 0], [0, 3]], ks=(1,))
    assert out["MRR"] == 0.75  # (1 + 0.5)/2
    assert out["P@1"] == 0.5


def test_skill_extraction_prf():
    extracted = [{"python", "docker"}, {"sql"}]
    truth = [{"python", "aws"}, {"sql", "pandas"}]
    # tp=2 (python, sql), pred=3, gold=4
    out = skill_extraction_prf(extracted, truth)
    assert math.isclose(out["skill_precision"], 2 / 3)
    assert math.isclose(out["skill_recall"], 2 / 4)