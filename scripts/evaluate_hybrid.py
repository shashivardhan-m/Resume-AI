"""
Evaluation: classical TF-IDF baseline vs hybrid matcher on a labeled dataset.

Runs both rankers over a synthetic, labeled set of resumes for one job
description and reports Precision@K, Recall@K, MRR and nDCG@K.

This does NOT claim the hybrid is "more accurate" in any absolute sense; it
only reports measured numbers on this small synthetic dataset and states a
verdict only when the numbers support it.

Usage:
    PYTHONPATH=. python3 scripts/evaluate_hybrid.py
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

from backend.ats_engine import ats_engine
from backend.hybrid_matcher import HybridMatcher, HybridConfig, HybridWeights

JOB_DESCRIPTION = """Senior Python Backend Engineer

Requirements:
- 5+ years of experience building backend services in Python.
- Strong proficiency with FastAPI and REST APIs.
- Hands-on experience with Docker and Kubernetes.
- Experience with AWS and PostgreSQL.
- Bachelor's degree in Computer Science or related field.
"""

# (resume_text, relevance_label)  label 1 = relevant to the JD, 0 = not relevant.
DATASET: List[Tuple[str, int]] = [
    (
        "Backend Engineer with 6 years of Python experience. Built FastAPI and REST APIs "
        "deployed on AWS with Docker and Kubernetes. PostgreSQL and SQL. B.S. Computer Science.",
        1,
    ),
    (
        "Senior Python developer, 5 years. FastAPI microservices, Docker, Kubernetes, AWS, "
        "PostgreSQL. Master's in Computer Science.",
        1,
    ),
    (
        "Python backend engineer. 4 years building REST APIs with FastAPI and Django. "
        "Docker, AWS, PostgreSQL. Bachelor's in Software Engineering.",
        1,
    ),
    (
        "Software engineer focused on Python and FastAPI. Deployed services to Kubernetes "
        "and AWS. Strong SQL and PostgreSQL. 5 years experience.",
        1,
    ),
    (
        "Full-stack developer using Python, JavaScript, React. Some FastAPI and Docker. "
        "3 years experience. AWS exposure. Bachelor's degree.",
        1,
    ),
    (
        "Marketing manager with 8 years of experience in brand strategy, social media, "
        "and campaign analytics. Skilled in SEO and content. Bachelor's in Marketing.",
        0,
    ),
    (
        "Sales executive, 7 years, exceeding quotas, CRM, lead generation, and account "
        "management. Bachelor's in Business.",
        0,
    ),
    (
        "Mechanical engineer with 5 years in CAD, SolidWorks, and manufacturing. "
        "Bachelor's in Mechanical Engineering.",
        0,
    ),
    (
        "Frontend developer specializing in React, CSS, and accessibility. 4 years. "
        "No backend or Python experience.",
        0,
    ),
    (
        "Data analyst with SQL, Excel, and Tableau. 3 years. Bachelor's in Statistics. "
        "No software engineering background.",
        0,
    ),
    (
        "DevOps engineer with Docker, Kubernetes, AWS, and CI/CD. 5 years. Python scripting. "
        "Bachelor's in Computer Science. Limited application development.",
        0,
    ),
    (
        "Recent graduate with a Bachelor's in Computer Science. Python coursework, one "
        "FastAPI project, Docker basics. No professional experience.",
        0,
    ),
]

K_VALUES = [3, 5]


def _dcg(rels: List[int], k: int) -> float:
    return sum(rel / math.log2(i + 2) for i, rel in enumerate(rels[:k]))


def _ndcg(rels: List[int], k: int) -> float:
    ideal = sorted(rels, reverse=True)
    idcg = _dcg(ideal, k)
    return _dcg(rels, k) / idcg if idcg else 0.0


def evaluate(scores: List[float], labels: List[int]) -> Dict[str, float]:
    ranked = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    ranked_labels = [l for _, l in ranked]
    total_relevant = sum(labels)
    out: Dict[str, float] = {}
    for k in K_VALUES:
        top = ranked_labels[:k]
        hits = sum(top)
        out[f"P@{k}"] = hits / k
        out[f"R@{k}"] = hits / total_relevant if total_relevant else 0.0
        out[f"nDCG@{k}"] = _ndcg(ranked_labels, k)
    # MRR: first relevant rank.
    mrr = 0.0
    for i, l in enumerate(ranked_labels):
        if l == 1:
            mrr = 1.0 / (i + 1)
            break
    out["MRR"] = mrr
    return out


def main() -> int:
    matcher = HybridMatcher(HybridConfig(weights=HybridWeights()))
    labels = [l for _, l in DATASET]
    texts = [t for t, _ in DATASET]

    baseline = [ats_engine.compute_ats_match(t, JOB_DESCRIPTION)["ats_percentage"] for t in texts]
    hybrid = [matcher.match(t, JOB_DESCRIPTION)["overall_job_match"] for t in texts]

    base_metrics = evaluate(baseline, labels)
    hyb_metrics = evaluate(hybrid, labels)

    print(f"Synthetic labeled dataset: {len(DATASET)} resumes "
          f"({sum(labels)} relevant / {len(DATASET) - sum(labels)} not relevant)")
    print(f"Semantic model: {matcher.config.model_name} "
          f"(available={matcher._get_model() is not None})\n")

    header = f"{'metric':<10}{'TF-IDF baseline':>16}{'Hybrid':>12}{'delta':>10}"
    print(header)
    print("-" * len(header))
    for key in ["P@3", "R@3", "nDCG@3", "P@5", "R@5", "nDCG@5", "MRR"]:
        b, h = base_metrics[key], hyb_metrics[key]
        print(f"{key:<10}{b:>16.3f}{h:>12.3f}{h - b:>+10.3f}")

    # Honest verdict: only claim improvement if hybrid beats baseline on mean metric.
    mean_b = sum(base_metrics.values()) / len(base_metrics)
    mean_h = sum(hyb_metrics.values()) / len(hyb_metrics)
    print("\nRanking of resumes (hybrid score desc):")
    order = sorted(range(len(texts)), key=lambda i: hybrid[i], reverse=True)
    for rank, i in enumerate(order, 1):
        snippet = texts[i][:60].replace("\n", " ")
        print(f"  {rank:2d}. hybrid={hybrid[i]:5.1f} baseline={baseline[i]:5.1f} "
              f"label={labels[i]} | {snippet}")

    print(f"\nMean metric  baseline={mean_b:.3f}  hybrid={mean_h:.3f}")
    if mean_h > mean_b:
        print("Verdict: hybrid > baseline on the MEAN of these metrics for THIS dataset.")
    elif mean_h < mean_b:
        print("Verdict: hybrid < baseline on the MEAN of these metrics for THIS dataset.")
    else:
        print("Verdict: hybrid == baseline on the MEAN of these metrics for THIS dataset.")
    print("Limitations: tiny synthetic dataset, single JD, binary labels, no real "
          "hiring outcomes; results are not evidence of real-world accuracy.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())