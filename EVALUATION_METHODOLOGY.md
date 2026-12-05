# Evaluation Methodology

## Guiding principle

No training occurs in this system. The only ML component is a pretrained
sentence-transformer embedding model (`all-MiniLM-L6-v2` by default, configurable
via `SENTENCE_TRANSFORMER_MODEL`). All scoring components are deterministic functions of text:
TF-IDF cosine similarity, set overlap for skill matching, and embedding cosine
similarity. Because there is no training, there is no train/test leakage from
parameter fitting.

## Data splits (v2 — corrected)

**Historical v1 methodology (preserved in `reports/results_table.md`):**
- TF-IDF vectorizer fit on a "train" split of resume/JD pairs.
- Ranking evaluated over ALL labelled resumes (train + test), which constituted
  **candidate leakage** — training candidates were included in the ranking evaluation.
- Semantic and hybrid components used the pretrained embedding model directly.

**Current v2 methodology (reports/evaluation_v2.md, versioned files):**
- Deterministic, profile-stratified 60/40 train/test split (seed=42).
- TF-IDF vectorizer fit on train split only (resumes + job descriptions).
- **Ranking evaluated ONLY on held-out test candidates** (no candidate leakage).
- Semantic and hybrid are zero-shot (no fitting on evaluation data).
- Per-job metrics (MRR, P@K, R@K, nDCG@K) reported explicitly.
- Skill extraction evaluated on test split only.

## Metrics

- **MRR** (Mean Reciprocal Rank): reciprocal of the rank of the first relevant
  resume per JD, averaged over JDs.
- **P@K / R@K** (Precision / Recall at K): fraction of top-K returned resumes
  that are relevant / fraction of relevant resumes found in top-K.
- **nDCG@K** (Normalized Discounted Cumulative Gain at K): rank-aware relevance
  metric, normalized by the ideal ranking.
- **Skill precision/recall/F1** (micro-averaged over test resumes): exact-match
  skill overlap between resume and JD.

## Reproducibility

All tests in `tests/` serve as the executable evaluation harness. They
cover:
- Document extraction (TXT/MD/PDF, corrupted files, size limits, scanned PDFs)
- TF-IDF ATS matching (overlap, empty JD, repeated terms, synonyms, duplicates)
- Hybrid matching (skill aliases, abbreviations, false positives, contextual
  mentions, deduplication, section matching, whole-document semantic comparison,
  configurable weights, score breakdown, experience evidence)
- Skill extraction ontology (canonical names, aliases, abbreviations, provenance)
- Explainability (evidence, confidence meaning, score provenance)
- Gemini analyzer (demo mode, error handling, no fabrication, evidence validation)
- Batch ranking (deterministic sort by hybrid score, ties, error items at bottom)
- Security (auth, per-user scoping, rate limiting, secrets not exposed)
- Database retention (old analyses purged, recent kept)

## Limitations

- Results are computed on a small, fixed set of synthetic resume/JD pairs.
  They do not constitute a benchmark on real hiring data.
- "Relevant" labels in both v1 and v2 results are synthetic judgments, not
  actual hiring outcomes.
- The score is a job-suitability heuristic, not a real ATS score and not a
  measure of resume quality. Personal characteristics are never scored.
- No statistical significance testing is reported; differences between models
  should be interpreted cautiously.
- The pretrained embedding model may encode biases present in its training
  data. Scores should be reviewed by a human, not used for automated hiring
  decisions.
- **v1 results (historical):** Candidate leakage present; metrics are inflated.
- **v2 results (current):** Methodologically correct but on only 8 test resumes;
  high variance, treat as smoke test only.

## What was NOT done

- No model training or fine-tuning was performed.
- No claim is made that the system makes objective hiring decisions.
- No claim is made that scores predict real-world hiring outcomes.
- `reports/results_table.md` was not modified; it records historical v1 results
  as-is (with candidate leakage documented).
