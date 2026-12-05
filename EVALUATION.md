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
reports/              results_v2.csv, evaluation_v2.md, per_jd_ndcg_v2.csv,
                      similarity_scores_v2.csv, similarity_summary_v2.csv, config_v2.json,
                      figures_v2/*.png
                      (Historical v1 results: results.csv, results_table.md, etc.)
notebooks/evaluation.ipynb   executed notebook with findings
tests/test_eval_metrics.py   metric unit tests
```

## Reproduce
```bash
python3 scripts/make_dataset.py          # regenerate dataset (deterministic)
PYTHONPATH=. python3 scripts/run_evaluation.py   # metrics + figures + tables (v2)
python3 scripts/build_notebook.py        # executed notebook
PYTHONPATH=. python3 -m pytest tests/test_eval_metrics.py -q
```

## Metrics
- **Precision@K / Recall@K** (K=3,5) — binary relevance = grade ≥ 2.
- **MRR** — mean reciprocal rank of the first relevant result.
- **nDCG@K** — graded (0–3) discounted cumulative gain.
- **Skill extraction** — micro precision/recall/F1 vs ground-truth skills.
- **Similarity distributions** — per-model score histograms + summary stats.

## Design choices (v2 — methodologically corrected)
- **Train/test separation:** a deterministic, profile-stratified 60/40 split
  (seed=42). Only the *unsupervised* TF-IDF vectorizer is fit on the train split;
  semantic and hybrid are zero-shot. **Ranking is evaluated ONLY on the held-out
  test split** (no candidate leakage). Historical v1 results ranked all resumes
  including the train split, which constituted candidate leakage.
- **Per-job metrics:** MRR, P@K, R@K, nDCG@K are reported per job description.
- **No fabricated results:** every number in `reports/` and the notebook is
  computed at run time from `dataset.json`.
- **Historical v1 results preserved:** `reports/results.csv`, `reports/results_table.md`,
  etc. contain the original full-corpus evaluation. v2 results are in versioned files.

## Results (v2 — held-out test candidates only)
See `reports/evaluation_v2.md`. Key differences from v1:
- Metrics are lower because evaluation is on 8 held-out test resumes (not 19).
- No candidate leakage; results are methodologically sound.
- Per-JD metrics show variance across the 6 job descriptions.

## Limitations
- Synthetic labels assigned by construction; not real hiring data.
- Small scale (6 jobs, 19 resumes total; 8 test resumes) → high variance; treat as a smoke test.
- Fixed skill catalog limits extraction recall (HTML/CSS, Django, Airflow absent).
- Scores are uncalibrated; not probabilities.
- Zero-shot models; no fine-tuning.
- No statistical significance testing; differences should be interpreted cautiously.
- Historical v1 results in `reports/results_table.md` used full-corpus ranking (candidate leakage).