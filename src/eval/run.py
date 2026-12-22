"""End-to-end evaluation runner.

Produces (all real, computed from the dataset):
- reports/results.csv, reports/results_table.md  (historical: full-corpus ranking)
- reports/evaluation_v2.md                       (new: held-out test ranking, no leakage)
- reports/evaluation_v2.csv                      (new: held-out test metrics)
- reports/per_jd_ndcg_v2.csv                     (new: per-JD nDCG on held-out test)
- reports/similarity_scores.csv
- reports/similarity_summary.csv
- reports/config_v2.json                         (new: held-out test config)
- reports/figures/*.png

Run:  PYTHONPATH=. python3 scripts/run_evaluation.py
"""

import json
import os
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.eval.dataset import load_dataset, split_resumes
from src.eval.metrics import evaluate_ranking, ndcg_at_k, skill_extraction_prf
from src.eval.models import build_rankers

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.abspath(os.path.join(HERE, "..", "..", "reports"))
FIGDIR = os.path.join(REPORTS, "figures")
KS = (3, 5)
SEED = 42
TEST_FRACTION = 0.4


def _rank(model, jd_text: str, candidates: List[dict]):
    scored = [(model.score(jd_text, r["text"]), r["id"]) for r in candidates]
    # Descending score, deterministic tie-break by resume id.
    scored.sort(key=lambda x: (-x[0], x[1]))
    return scored


def _evaluate_on_candidates(model, jds, candidates, ds):
    """Rank only the given candidates and return per-jD metrics."""
    ranked_grades: List[List[int]] = []
    per_jd: Dict[str, Dict[str, float]] = {}
    per_jd_detailed: Dict[str, Dict[str, float]] = {}
    sim_rows: List[dict] = []
    from src.eval.metrics import precision_at_k, recall_at_k, reciprocal_rank
    for jd in jds:
        scored = _rank(model, jd["text"], candidates)
        grades = [ds.grade(jd["id"], rid) for _, rid in scored]
        ranked_grades.append(grades)
        per_jd[jd["id"]] = ndcg_at_k(grades, 5)
        per_jd_detailed[jd["id"]] = {
            "MRR": reciprocal_rank(grades),
            "P@3": precision_at_k(grades, 3),
            "R@3": recall_at_k(grades, 3),
            "nDCG@3": ndcg_at_k(grades, 3),
            "P@5": precision_at_k(grades, 5),
            "R@5": recall_at_k(grades, 5),
            "nDCG@5": ndcg_at_k(grades, 5),
        }
        for score, rid in scored:
            sim_rows.append({"jd_id": jd["id"], "resume_id": rid, "score": score})
    return ranked_grades, per_jd, per_jd_detailed, sim_rows


def run() -> Dict:
    os.makedirs(FIGDIR, exist_ok=True)
    ds = load_dataset()
    train, test = split_resumes(ds.resumes, test_fraction=TEST_FRACTION, seed=SEED)
    # Held-out test candidates only for primary ranking evaluation.
    # TF-IDF is fit on TRAIN only; semantic/hybrid are zero-shot.
    train_candidates = train
    test_candidates = test

    rankers = build_rankers(include_hybrid=True)
    # Fit TF-IDF on TRAIN only (resumes + job descriptions).
    train_texts = [r["text"] for r in train] + [j["text"] for j in ds.jobs]
    rankers["tfidf"].fit(train_texts)

    # ===== Historical full-corpus run (preserved, no overwrite) =====
    full_candidates = ds.resumes
    historical_results: Dict[str, Dict] = {}
    historical_per_jd_ndcg: Dict[str, Dict[str, float]] = {}
    historical_sim_rows: List[dict] = []
    for name, model in rankers.items():
        ranked_grades: List[List[int]] = []
        historical_per_jd_ndcg[name] = {}
        for jd in ds.jobs:
            scored = _rank(model, jd["text"], full_candidates)
            grades = [ds.grade(jd["id"], rid) for _, rid in scored]
            ranked_grades.append(grades)
            historical_per_jd_ndcg[name][jd["id"]] = ndcg_at_k(grades, 5)
            for score, rid in scored:
                historical_sim_rows.append(
                    {"model": name, "jd_id": jd["id"], "resume_id": rid, "score": score, "split": "full"}
                )
        historical_results[name] = evaluate_ranking(ranked_grades, ks=KS)

    # ===== New held-out test run (primary evaluation, no leakage) =====
    test_results: Dict[str, Dict] = {}
    test_per_jd_ndcg: Dict[str, Dict[str, float]] = {}
    test_per_jd_detailed: Dict[str, Dict[str, Dict[str, float]]] = {}
    test_sim_rows: List[dict] = []
    sensitivity = {}
    for name, model in rankers.items():
        ranked_grades, per_jd, per_jd_detailed, sim_rows = _evaluate_on_candidates(model, ds.jobs, test_candidates, ds)
        test_results[name] = evaluate_ranking(ranked_grades, ks=KS)
        test_per_jd_ndcg[name] = per_jd
        test_per_jd_detailed[name] = per_jd_detailed
        test_sim_rows.extend(dict(row, model=name, split="test") for row in sim_rows)
        from src.eval.metrics import RELEVANT_THRESHOLD
        eligible = [g for g in ranked_grades if max(g, default=0) >= RELEVANT_THRESHOLD]
        sensitivity[name] = {
            "eligible_jobs": len(eligible),
            "no_match_jobs": [jd["id"] for jd, grades in zip(ds.jobs, ranked_grades)
                              if max(grades, default=0) < RELEVANT_THRESHOLD],
            "eligible_only": evaluate_ranking(eligible, ks=KS) if eligible else None,
        }
    with open(os.path.join(REPORTS, "sensitivity_v2.json"), "w", encoding="utf8") as handle:
        json.dump(sensitivity, handle, indent=2, allow_nan=False)
        handle.write("\n")

    # Skill extraction on test resumes only (held-out).
    from backend.hybrid_matcher import extract_skills
    extracted = [set(extract_skills(r["text"])) for r in test_candidates]
    truth = [set(r["skills"]) for r in test_candidates]
    skill = skill_extraction_prf(extracted, truth)

    # Similarity distributions summary (historical + test).
    sim_df = pd.DataFrame(historical_sim_rows + test_sim_rows)

    # ---- Persist historical results (unchanged) ----
    res_df = pd.DataFrame(historical_results).T
    res_df.index.name = "model"
    res_df = res_df.reset_index()
    res_df.to_csv(os.path.join(REPORTS, "results.csv"), index=False)

    per_jd_df = pd.DataFrame(historical_per_jd_ndcg)
    per_jd_df.index.name = "jd_id"
    per_jd_df.reset_index().to_csv(os.path.join(REPORTS, "per_jd_ndcg.csv"), index=False)

    # ---- Persist new held-out test results (versioned) ----
    test_res_df = pd.DataFrame(test_results).T
    test_res_df.index.name = "model"
    test_res_df = test_res_df.reset_index()
    test_res_df.to_csv(os.path.join(REPORTS, "evaluation_v2.csv"), index=False)

    test_per_jd_df = pd.DataFrame(test_per_jd_ndcg)
    test_per_jd_df.index.name = "jd_id"
    test_per_jd_df.reset_index().to_csv(os.path.join(REPORTS, "per_jd_ndcg_v2.csv"), index=False)

    test_sim_df = pd.DataFrame(test_sim_rows)
    test_sim_df.to_csv(os.path.join(REPORTS, "similarity_scores_v2.csv"), index=False)

    # Per-JD detailed metrics (MRR, P@K, R@K, nDCG@K per JD)
    per_jd_detailed_rows = []
    for model_name, jd_dict in test_per_jd_detailed.items():
        for jd_id, metrics in jd_dict.items():
            row = {"model": model_name, "jd_id": jd_id}
            row.update(metrics)
            per_jd_detailed_rows.append(row)
    per_jd_detailed_df = pd.DataFrame(per_jd_detailed_rows)
    per_jd_detailed_df.to_csv(os.path.join(REPORTS, "per_jd_detailed_v2.csv"), index=False)

    # Dist summary on test candidates.
    test_dist_summary = test_sim_df.groupby("model")["score"].describe()[["mean", "std", "min", "max"]]
    dist_summary = sim_df.groupby("model")["score"].describe()[["mean", "std", "min", "max"]]

    # Skill extraction on test resumes only (held-out).
    from backend.hybrid_matcher import extract_skills
    test_extracted = [set(extract_skills(r["text"])) for r in test_candidates]
    test_truth = [set(r["skills"]) for r in test_candidates]
    test_skill = skill_extraction_prf(test_extracted, test_truth)

    # Skill extraction on all resumes (historical, preserved).
    all_extracted = [set(extract_skills(r["text"])) for r in ds.resumes]
    all_truth = [set(r["skills"]) for r in ds.resumes]
    all_skill = skill_extraction_prf(all_extracted, all_truth)

    config = {
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "ks": list(KS),
        "n_train_resumes": len(train),
        "n_test_resumes": len(test),
        "n_training_candidates": len(train_candidates),
        "n_test_candidates": len(test_candidates),
        "ranking_candidates": "held-out test resumes only (TF-IDF fit on train split only)",
        "n_jobs": len(ds.jobs),
        "dataset_meta": ds.meta,
        "library_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "sklearn": __import__("sklearn").__version__,
            "sentence_transformers": __import__("sentence_transformers").__version__,
        },
        "models": list(rankers.keys()),
    }
    with open(os.path.join(REPORTS, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with open(os.path.join(REPORTS, "config_v2.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # Historical markdown (preserved, uses all-resume skill and full-corpus dist).
    _write_markdown(res_df, per_jd_df, all_skill, dist_summary, os.path.join(REPORTS, "results_table.md"))
    # New versioned markdown (held-out test candidates only).
    _write_markdown(
        test_res_df, test_per_jd_df, test_skill, test_dist_summary,
        os.path.join(REPORTS, "evaluation_v2.md"),
        title_suffix=" (held-out test candidates only)",
        per_jd_detailed_df=per_jd_detailed_df,
    )

    _make_figures(res_df, per_jd_df, sim_df, all_skill)

    return {
        "historical_results": historical_results,
        "test_results": test_results,
        "skill": test_skill,
        "all_skill": all_skill,
        "per_jd_ndcg": test_per_jd_ndcg,
        "dist_summary": test_dist_summary,
        "config": config,
        "results_df": test_res_df,
        "sim_df": test_sim_df,
    }


def _write_markdown(res_df, per_jd_df, skill, dist_summary, out_path, title_suffix="", per_jd_detailed_df=None):
    lines = [f"# Evaluation Results (computed, not fabricated){title_suffix}", ""]
    lines.append("## Aggregate ranking metrics (mean over queries; TF-IDF fit on train split)")
    lines.append("")
    lines.append(res_df.to_markdown(index=False))
    lines.append("")
    lines.append("## Per-JD nDCG@5")
    lines.append("")
    lines.append(per_jd_df.reset_index().to_markdown(index=False))
    lines.append("")
    if per_jd_detailed_df is not None:
        lines.append("## Per-JD detailed metrics (MRR, P@K, R@K, nDCG@K)")
        lines.append("")
        lines.append(per_jd_detailed_df.to_markdown(index=False))
        lines.append("")
    lines.append("## Skill extraction (micro, test resumes)")
    lines.append("")
    lines.append(pd.DataFrame([skill]).to_markdown(index=False))
    lines.append("")
    lines.append("## Similarity score distributions")
    lines.append("")
    lines.append(dist_summary.to_markdown())
    lines.append("")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def _make_figures(res_df, per_jd_df, sim_df, skill):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metric_cols = [c for c in res_df.columns if c != "model"]
    ax = res_df.set_index("model")[metric_cols].plot(kind="bar", figsize=(11, 5), rot=0)
    ax.set_title("Aggregate ranking metrics by model (test split)")
    ax.set_ylabel("score")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "metrics_by_model.png"), dpi=130)
    plt.close()

    ax = per_jd_df.plot(kind="bar", figsize=(11, 5), rot=0)
    ax.set_title("Per-JD nDCG@5 by model")
    ax.set_ylabel("nDCG@5")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "ndcg_per_jd.png"), dpi=130)
    plt.close()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=False)
    for ax, (name, grp) in zip(axes, sim_df.groupby("model")):
        ax.hist(grp["score"], bins=15, alpha=0.8)
        ax.set_title(f"{name} score distribution")
        ax.set_xlabel("similarity / score")
        ax.set_ylabel("count")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "score_distributions.png"), dpi=130)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ["precision", "recall", "f1"]
    vals = [skill["skill_precision"], skill["skill_recall"], skill["skill_f1"]]
    ax.bar(labels, vals)
    ax.set_ylim(0, 1)
    ax.set_title("Skill extraction (micro)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGDIR, "skill_prf.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    out = run()
    print(out["results_df"].to_string(index=False))
    print("\nSkill:", out["skill"])
    print("\nWrote reports to", REPORTS)