# Evaluation Framework

A reproducible framework to test whether the resume–job matching system works,
comparing **TF-IDF**, **Sentence-Transformer semantic**, and the production
**Hybrid** matcher on a synthetic, fully-labelled dataset.

## Layout
```
data/eval/            synthetic dataset (dataset.json) + dataset README
scripts/make_dataset.py   deterministic dataset generator
scripts/run_evaluation.py CLI: runs the experiment, writes reports/
scripts/build_notebook.py builds + executes the notebook
src/eval/             dataset.py, metrics.py, models.py, run.py
reports/              results.csv, results_table.md, per_jd_ndcg.csv,
                      similarity_scores.csv, similarity_summary.csv, config.json,
                      figures/*.png
notebooks/evaluation.ipynb   executed notebook with findings
tests/test_eval_metrics.py   metric unit tests
```

## Reproduce
```bash
python3 scripts/make_dataset.py          # regenerate dataset (deterministic)
PYTHONPATH=. python3 scripts/run_evaluation.py   # metrics + figures + tables
python3 scripts/build_notebook.py        # executed notebook
PYTHONPATH=. python3 -m pytest tests/test_eval_metrics.py -q
```

## Metrics
- **Precision@K / Recall@K** (K=3,5) — binary relevance = grade ≥ 2.
- **MRR** — mean reciprocal rank of the first relevant result.
- **nDCG@K** — graded (0–3) discounted cumulative gain.
- **Skill extraction** — micro precision/recall/F1 vs ground-truth skills.
- **Similarity distributions** — per-model score histograms + summary stats.

## Design choices
- **Train/test separation:** a deterministic, profile-stratified 70/30 split
  (seed=42). Only the *unsupervised* TF-IDF vectorizer is fit on the train split;
  semantic and hybrid are zero-shot. Ranking is evaluated over all labelled
  resumes to avoid label leakage and metric saturation.
- **No fabricated results:** every number in `reports/` and the notebook is
  computed at run time from `dataset.json`.

## Results (from the committed run)
See `reports/results_table.md`. Headline: the **hybrid** matcher achieves the best
graded nDCG@5 (0.895) and Recall@5 (1.0); semantic leads Precision@3; TF-IDF is a
strong lexical baseline (MRR 1.0). Skill extraction F1 ≈ 0.76.

## Limitations
- Synthetic labels assigned by construction; not real hiring data.
- Small scale (6 jobs, 19 resumes) → high variance; treat as a smoke test.
- Fixed skill catalog limits extraction recall (HTML/CSS, Django, Airflow absent).
- Scores are uncalibrated; not probabilities.
- Zero-shot models; no fine-tuning.