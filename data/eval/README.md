# Synthetic Evaluation Dataset

`dataset.json` is a **synthetic** resume–job matching dataset used to evaluate the
AI Resume Analyzer. It is generated deterministically by
`scripts/make_dataset.py` (no randomness), so re-running reproduces the exact file.

## Contents
- **6 job descriptions** (`jobs`): backend, frontend, ML, DevOps, full-stack, data.
  Each has `id`, `title`, `text`, and `required_skills` (ground-truth skill set).
- **19 resume profiles** (`resumes`): strong / partial / weak for each domain, plus
  4 **hard negatives** (lexically or semantically close but wrong domain).
  Each has `id`, `profile`, `domain`, `skills` (ground truth), and `text`.
- **114 labelled pairs** (`relevance`): `{jd_id, resume_id, grade}`.

## Grade scale
| grade | meaning |
|-------|---------|
| 3 | strong match |
| 2 | partial match |
| 1 | weak match |
| 0 | irrelevant / hard negative |

## Labelling rule (by construction, not by a model)
For a resume and JD:
- `hardneg` resumes are always **0** (close but wrong).
- If the resume `domain` matches the JD family → grade = profile grade
  (strong=3, partial=2, weak=1).
- Off-domain strong resumes get **1** (weak cross-domain signal); others **0**.

This makes the ground truth explicit and reproducible. It is a *synthetic* signal
for validating the matching pipeline, not a claim about real hiring data.

## Train/test separation
`src/eval/dataset.py:split_resumes` performs a deterministic, profile-stratified
70/30 split (seed=42). Only the **unsupervised TF-IDF vectorizer** is fit on the
train split; Sentence-Transformer and hybrid matchers are zero-shot. Ranking
metrics are computed over all labelled resumes (candidates), which is standard for
an unsupervised/zero-shot retrieval evaluation and avoids label leakage.

## Regenerate
```bash
python3 scripts/make_dataset.py
```