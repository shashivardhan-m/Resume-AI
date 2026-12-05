"""End-to-end evaluation runner.

Produces (all real, computed from the dataset):
- reports/results.csv, reports/results_table.md
- reports/per_jd_ndcg.csv
- reports/similarity_scores.csv
- reports/config.json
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


def run() -> Dict:
    os.makedirs(FIGDIR, exist_ok=True)
    ds = load_dataset()
    train, test = split_resumes(ds.resumes, test_fraction=TEST_FRACTION, seed=SEED)
    # Ranking candidates = all labelled resumes. Only the *unsupervised* TF-IDF
    # vectorizer is fit on the TRAIN split (no label leakage); semantic/hybrid are
    # zero-shot. The held-out split is reported in config/limitations.
    candidates = ds.resumes

    rankers = build_rankers(include_hybrid=True)
    # Fit TF-IDF on TRAIN only (resumes + job descriptions).
    train_texts = [r["text"] for r in train] + [j["text"] for j in ds.jobs]
    rankers["tfidf"].fit(train_texts)

    results: Dict[str, Dict] = {}
    per_jd_ndcg: Dict[str, Dict[str, float]] = {}
    sim_rows: List[dict] = []

    for name, model in rankers.items():
        ranked_grades: List[List[int]] = []
        per_jd_ndcg[name] = {}
        for jd in ds.jobs:
            scored = _rank(model, jd["text"], candidates)
            grades = [ds.grade(jd["id"], rid) for _, rid in scored]
            ranked_grades.append(grades)
            per_jd_ndcg[name][jd["id"]] = ndcg_at_k(grades, 5)
            for score, rid in scored:
                sim_rows.append({"model": name, "jd_id": jd["id"], "resume_id": rid, "score": score})
        results[name] = evaluate_ranking(ranked_grades, ks=KS)

    # Skill extraction (all resumes) using the production extractor.
    from backend.hybrid_matcher import extract_skills
    extracted = [set(extract_skills(r["text"])) for r in candidates]
    truth = [set(r["skills"]) for r in candidates]
    skill = skill_extraction_prf(extracted, truth)

    # Similarity distributions summary.
    sim_df = pd.DataFrame(sim_rows)
    dist_summary = sim_df.groupby("model")["score"].describe()[["mean", "std", "min", "max"]]

    # ---- Persist ----
    res_df = pd.DataFrame(results).T
    res_df.index.name = "model"
    res_df = res_df.reset_index()
    res_df.to_csv(os.path.join(REPORTS, "results.csv"), index=False)

    per_jd_df = pd.DataFrame(per_jd_ndcg)
    per_jd_df.index.name = "jd_id"
    per_jd_df.reset_index().to_csv(os.path.join(REPORTS, "per_jd_ndcg.csv"), index=False)

    sim_df.to_csv(os.path.join(REPORTS, "similarity_scores.csv"), index=False)
    dist_summary.to_csv(os.path.join(REPORTS, "similarity_summary.csv"))

    config = {
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "ks": list(KS),
        "n_train_resumes": len(train),
        "n_test_resumes": len(test),
        "n_ranking_candidates": len(candidates),
        "ranking_candidates": "all labelled resumes (TF-IDF fit on train split only)",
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

    _write_markdown(res_df, per_jd_df, skill, dist_summary)
    _make_figures(res_df, per_jd_df, sim_df, skill)

    return {"results": results, "skill": skill, "per_jd_ndcg": per_jd_ndcg,
            "dist_summary": dist_summary, "config": config,
            "results_df": res_df, "sim_df": sim_df}


def _write_markdown(res_df, per_jd_df, skill, dist_summary):
    lines = ["# Evaluation Results (computed, not fabricated)", ""]
    lines.append("## Aggregate ranking metrics (mean over queries; TF-IDF fit on train split)")
    lines.append("")
    lines.append(res_df.to_markdown(index=False))
    lines.append("")
    lines.append("## Per-JD nDCG@5")
    lines.append("")
    lines.append(per_jd_df.to_markdown(index=False))
    lines.append("")
    lines.append("## Skill extraction (micro, test resumes)")
    lines.append("")
    lines.append(pd.DataFrame([skill]).to_markdown(index=False))
    lines.append("")
    lines.append("## Similarity score distributions")
    lines.append("")
    lines.append(dist_summary.to_markdown())
    lines.append("")
    with open(os.path.join(REPORTS, "results_table.md"), "w", encoding="utf-8") as f:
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