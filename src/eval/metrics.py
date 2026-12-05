"""Ranking and skill-extraction metrics for the resume-job evaluation.

All metrics are computed from explicit relevance grades; nothing is fabricated.
Relevance is graded 0-3. "Relevant" for binary metrics (MRR) means grade >= 2.
"""

from typing import Dict, List, Sequence

import numpy as np

RELEVANT_THRESHOLD = 2


def _dcg(grades: Sequence[int]) -> float:
    return float(sum((2 ** g - 1) / np.log2(i + 2) for i, g in enumerate(grades)))


def ndcg_at_k(grades: Sequence[int], k: int) -> float:
    """Normalized DCG@k for a ranked list of graded relevances."""
    ranked = list(grades)[:k]
    ideal = sorted(grades, reverse=True)[:k]
    idcg = _dcg(ideal)
    return _dcg(ranked) / idcg if idcg > 0 else 0.0


def precision_at_k(grades: Sequence[int], k: int) -> float:
    ranked = list(grades)[:k]
    if not ranked:
        return 0.0
    return sum(1 for g in ranked if g >= RELEVANT_THRESHOLD) / len(ranked)


def recall_at_k(grades: Sequence[int], k: int) -> float:
    total = sum(1 for g in grades if g >= RELEVANT_THRESHOLD)
    if total == 0:
        return 0.0
    hit = sum(1 for g in list(grades)[:k] if g >= RELEVANT_THRESHOLD)
    return hit / total


def reciprocal_rank(grades: Sequence[int]) -> float:
    for i, g in enumerate(grades, start=1):
        if g >= RELEVANT_THRESHOLD:
            return 1.0 / i
    return 0.0


def evaluate_ranking(ranked_grades: List[List[int]], ks=(3, 5)) -> Dict[str, float]:
    """Average metrics over a list of per-query ranked grade lists."""
    out: Dict[str, float] = {}
    out["MRR"] = float(np.mean([reciprocal_rank(g) for g in ranked_grades])) if ranked_grades else 0.0
    for k in ks:
        out[f"P@{k}"] = float(np.mean([precision_at_k(g, k) for g in ranked_grades])) if ranked_grades else 0.0
        out[f"R@{k}"] = float(np.mean([recall_at_k(g, k) for g in ranked_grades])) if ranked_grades else 0.0
        out[f"nDCG@{k}"] = float(np.mean([ndcg_at_k(g, k) for g in ranked_grades])) if ranked_grades else 0.0
    return out


def skill_extraction_prf(extracted: List[set], truth: List[set]) -> Dict[str, float]:
    """Micro precision/recall/F1 for skill extraction across resumes."""
    tp = sum(len(e & t) for e, t in zip(extracted, truth))
    pred = sum(len(e) for e in extracted)
    gold = sum(len(t) for t in truth)
    precision = tp / pred if pred else 0.0
    recall = tp / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"skill_precision": precision, "skill_recall": recall, "skill_f1": f1}