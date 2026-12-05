# AUDIT BASELINE — Resume-AI

**Generated:** Phase 1, before any modifications.
**Status:** Baseline snapshot of the existing repository.
**Purpose:** Document the actual state of the codebase before improvements.

---

## 1. Repository Structure

```
Resume-AI-main/
├── backend/                    # Primary FastAPI application (active)
│   ├── main.py                 # FastAPI app, all routes, lifespan, middleware
│   ├── config.py               # Settings dataclass + validate_settings()
│   ├── database.py             # SQLAlchemy models, engine, init_db, migrations
│   ├── extractor.py            # Document extraction (PDF/DOCX/TXT)
│   ├── ats_engine.py           # TF-IDF ATS engine (wraps src/*)
│   ├── hybrid_matcher.py       # Hybrid matcher + SKILL_CATALOG
│   ├── gemini_analyzer.py      # Gemini structured analysis + demo fallback
│   ├── schemas.py              # Pydantic v2 schemas (API + Gemini output)
│   ├── security.py             # bcrypt, JWT, rate limiter, cost limiter
│   ├── report.py               # ReportLab PDF report generation
├── src/                        # Earlier NLP pipeline (partially shared)
│   ├── main.py                 # CLI ResumeScreeningSystem (standalone)
│   ├── preprocess.py           # TextPreprocessor + technical tokenizer
│   ├── vectorize.py            # ResumeVectorizer (TF-IDF)
│   ├── similarity.py           # SimilarityCalculator (cosine)
│   ├── ranker.py               # ResumeRanker, AdvancedRanker
│   ├── pdf_parser.py           # PDFParser, ResumePDFProcessor
│   ├── utils.py                # Generic utilities (pickle, csv, etc.)
│   └── eval/                   # Evaluation framework (dataset, metrics, models, run)
├── app/                        # Legacy Streamlit UI (not the active frontend)
│   ├── app.py                  # Streamlit v1
│   └── streamlit_app.py        # Streamlit v2 (charts, styling)
├── frontend/                   # Active React + Vite frontend
│   ├── src/
│   │   ├── App.jsx, main.jsx, index.css
│   │   ├── components/         # Shell, UI primitives, explain components
│   │   ├── pages/              # Landing, Analyze, Results, Improvement, History, etc.
│   │   ├── state/              # AppContext
│   │   └── lib/                # api.js, utils.js
├── tests/                      # Backend pytest suite (13 test files)
├── scripts/                    # make_dataset.py, run_evaluation.py, etc.
├── data/                       # Sample resumes, JD, synthetic eval dataset
├── reports/                    # Computed evaluation results (committed)
├── docs/                       # ARCHITECTURE.md, screenshots README
├── migrations/                 # Alembic migrations
├── requirements.txt            # Full backend dependencies
├── requirements-slim.txt       # Slim (no sentence-transformers, no streamlit)
├── docker-compose.yml, backend.Dockerfile, frontend/Dockerfile
├── alembic.ini, setup.py, package.json, vercel.json
├── README.md, EVALUATION.md, PROJECT_REVIEW.md, SECURITY.md
└── .env.example, .env.production.example
```

---

## 2. Active Application Architecture

**Active entry point:** `backend/main.py` — `uvicorn backend.main:app --reload --port 8000`

**Active frontend:** `frontend/` — React + Vite dev server on port 5173, proxied to `:8000` via nginx in Docker.

**Legacy / non-active implementations:**
- `app/app.py` and `app/streamlit_app.py` — Streamlit UIs. Not imported by `backend/main.py`. Not referenced by the React frontend. They import from `src/*` and are standalone.
- `src/main.py` — CLI `ResumeScreeningSystem`. Standalone, not used by the FastAPI app or React frontend.
- `src/pdf_parser.py` — PDFParser used only by Streamlit apps and `src/main.py`. The FastAPI backend uses `backend/extractor.py` instead.

**Duplicate implementations:**
1. **PDF parsing:** `backend/extractor.py` (FastAPI, magic-byte validated, in-memory) vs `src/pdf_parser.py` (file-path based, no security validation). The backend does NOT import `src/pdf_parser.py`.
2. **TF-IDF vectorization:** `src/vectorize.py` (`ResumeVectorizer`, technical tokenizer) vs `src/eval/models.py` (`TFIDFRanker`, scikit-learn default tokenizer). Different tokenizers, different configurations.
3. **Similarity:** `src/similarity.py` (`SimilarityCalculator`) vs inline sklearn cosine in `src/eval/models.py`.
4. **Ranking:** `src/ranker.py` (`ResumeRanker`) vs `backend/hybrid_matcher.py` (own ranking) vs `scripts/evaluate_hybrid.py` (own evaluate).
5. **Streamlit apps:** `app/app.py` and `app/streamlit_app.py` are nearly identical duplicates of each other.

**Shared NLP modules imported from `src/`:**
- `backend/ats_engine.py` imports: `src.preprocess.TextPreprocessor`, `src.vectorize.ResumeVectorizer`, `src.similarity.SimilarityCalculator`
- `backend/hybrid_matcher.py` imports: same three `src.*` modules

**`backend/` does NOT import from `src/` for:** document extraction (uses own `extractor.py`), Gemini (own `gemini_analyzer.py`), security (own `security.py`), database (own `database.py`).

---

## 3. Existing Features

| Feature | Implementation | Status |
|---------|---------------|--------|
| Document extraction (PDF/DOCX/TXT) | `backend/extractor.py` | Active, signature/MIME validated |
| TF-IDF ATS baseline | `backend/ats_engine.py` + `src/*` | Active |
| Skill extraction (alias-aware catalog) | `backend/hybrid_matcher.py` SKILL_CATALOG | Active, static list (~46 skills) |
| Semantic matching (section-level) | `backend/hybrid_matcher.py` + sentence-transformers | Active, optional, all-MiniLM-L6-v2 |
| Hybrid scoring (keyword+skill+semantic+experience) | `backend/hybrid_matcher.py` | Active, fixed weights 25/35/30/10 |
| Gemini structured analysis | `backend/gemini_analyzer.py` | Active, Pydantic schema, demo fallback |
| Auth (JWT + bcrypt) | `backend/security.py` | Active, AUTH_REQUIRED defaults false |
| Per-user history | `backend/database.py` + `backend/main.py` | Active, user-scoped queries |
| PDF report generation | `backend/report.py` | Active, ReportLab |
| Rate limiting | `backend/security.py` RateLimiter | Active, in-memory, per-IP |
| Gemini cost controls | `backend/security.py` CostLimiter | Active, in-memory |
| Evaluation harness | `src/eval/` + `scripts/` | Active, synthetic dataset |
| React frontend | `frontend/` | Active |

---

## 4. Identified Bugs

### 4.1 Hardcoded current year in experience extraction
`backend/hybrid_matcher.py:264`: `_resume_years()` uses `end = 2026` for "present"/"current" employment. This is a hardcoded current-year assumption that will produce wrong results after 2026 and is not using `datetime.now()`.

### 4.2 `client_key()` trusts `X-Forwarded-For` blindly
`backend/security.py:150-154`: `client_key()` returns the first value of `X-Forwarded-For` without validating that the request came through a trusted proxy. In a direct internet deployment, an attacker can spoof this header to bypass per-IP rate limiting.

### 4.3 `_resume_years()` double-counts overlapping jobs
`backend/hybrid_matcher.py:258-266`: Takes `max()` of explicit year mentions and date-range spans. Overlapping employment periods are not merged, so a candidate with two concurrent jobs could appear to have more years than actual calendar time.

### 4.4 `_resume_years()` returns `0.0` vs `None` ambiguity
`backend/hybrid_matcher.py:260`: `years = max(explicit) if explicit else 0.0`. A resume with no dates returns `0.0`, which is indistinguishable from "0 years of experience." The hybrid matcher treats `None` as unknown but `0.0` as a real value.

### 4.5 Gemini usage endpoint not authenticated
`backend/main.py:242-245`: `GET /api/gemini/usage` has no `Depends(get_current_user)`. Aggregate usage data is public. The README claims it requires auth (line 174 says "No"), which is accurate to code, but SECURITY.md implies sensitive info is restricted — it is not.

### 4.6 Batch endpoint sorts only by Gemini score
`backend/main.py:510`: `results.sort(key=lambda x: x.overall_score, reverse=True)` sorts purely by `overall_score`, which comes from Gemini (an LLM judgment). There is no option to rank by the deterministic hybrid score. Ties are broken by insertion order (file upload order), not documented.

### 4.7 Batch endpoint hides failed analyses silently
`backend/main.py:493-508`: Failed batch items are included with `overall_score=0` and `error="..."`, but they are sorted to the bottom only because score=0. There is no clear distinction between "scored 0" and "failed to analyze."

### 4.8 PDF text extraction does not distinguish scanned PDFs
`backend/extractor.py:83-119`: If both pdfplumber and pypdf return empty text, `extract_text_from_upload` raises 422 saying "The document may be a scanned image." There is no programmatic way to distinguish "scanned PDF" from "malformed PDF" — both return the same error. No OCR fallback, no explicit "scanned PDF detected" signal.

### 4.9 `_validate_lengths` checks character count, not byte count
`backend/main.py:174-178`: `MAX_RESUME_TEXT_CHARS` and `MAX_JD_CHARS` are character limits, but multi-byte Unicode characters could exceed intended byte limits. Minor.

### 4.10 `get_default_user()` creates a user with empty password hash
`backend/security.py:82-90`: When `AUTH_REQUIRED=false`, `get_default_user()` creates a `User(password_hash="")`. This user cannot log in via bcrypt (verify_password would fail on empty hash), but it serves as a shared anonymous user. If `AUTH_REQUIRED` is toggled to true without migration, existing anonymous records could be orphaned.

---

## 5. Security Issues

| Issue | Location | Severity |
|-------|----------|----------|
| `X-Forwarded-For` trusted blindly for rate limiting | `backend/security.py:150-154` | Medium |
| `GET /api/gemini/usage` unauthenticated | `backend/main.py:242-245` | Low (aggregate only) |
| Default user has empty password hash | `backend/security.py:86` | Low (dev convenience) |
| Rate limiter is in-memory, not shared across instances | `backend/security.py:126-147` | Medium (multi-instance DoS bypass) |
| JWT has no refresh/revocation | `backend/security.py:60-67` | Medium (stolen token valid until expiry) |
| Retention purge runs only at startup | `backend/main.py:81-99` | Low |
| Raw resume text stored when `STORE_RAW_RESUME=true` (unencrypted) | `backend/database.py:75` | Medium |
| CORS wildcard rejected in prod but default is localhost only | `backend/config.py:56-58` | OK |
| No secrets in logs or error responses | Confirmed in code | OK |

---

## 6. ML Methodology Issues

### 6.1 TF-IDF vectorizer fitted per comparison (data leakage risk in eval)
`backend/ats_engine.py:62-63` and `backend/hybrid_matcher.py:347`: `fit_transform([clean_job, clean_resume])` fits the vocabulary on the job description + resume pair. This means the TF-IDF vocabulary is fit on the very documents being compared. For a single comparison this is acceptable (cosine similarity doesn't require a fixed vocabulary), but in evaluation, `src/eval/models.py:TFIDFRanker` correctly fits on train data only. The two implementations diverge.

### 6.2 No data leakage protection in production matcher
The production `hybrid_matcher.match()` fits a fresh vectorizer on each call. This is fine for inference but means the same text pair always produces the same result (deterministic). However, there is no train/validation/test separation in the production path.

### 6.3 Hybrid weights are heuristic, not validated
`backend/hybrid_matcher.py:52-56`: Weights 0.25/0.35/0.30/0.10 are hardcoded defaults with no documentation of how they were derived. The README and PROJECT_REVIEW acknowledge this.

### 6.4 Whole-document semantic embedding loses section structure
`backend/hybrid_matcher.py:351-375`: The `_semantic` method does section-based matching (good), but the skill matching and keyword matching use whole-document text. Long resumes may dilute signal.

### 6.5 `_resume_years()` uses hardcoded 2026
Already noted in bugs. This makes experience scoring non-reproducible across years.

### 6.6 Skill catalog is static with no provenance
`backend/hybrid_matcher.py:91-134`: `SKILL_CATALOG` is a flat `Dict[str, List[str]]` with no categories, no match provenance, no distinction between exact/alias/contextual/semantic matches.

### 6.7 Evaluation split may not prevent label leakage
`src/eval/dataset.py:split_resumes`: 70/30 stratified by profile. All 19 resumes are used as ranking candidates (line 51 of `src/eval/run.py`): `candidates = ds.resumes`. The test split is computed but not used for ranking — ranking uses ALL resumes. This means the "test" split has no effect on reported metrics, which is misleading.

### 6.8 nDCG@5 reported as 0.895 but on tiny synthetic data
`reports/results_table.md`: Hybrid nDCG@5 = 0.895 on 6 jobs × 19 resumes = 114 pairs. Small sample, synthetic labels. Confidence intervals not reported.

---

## 7. Evaluation Limitations

1. **Synthetic data only:** 6 job descriptions, 19 resumes, 114 pairs. Labels assigned by construction (domain × profile), not by human recruiters.
2. **Test split unused for ranking:** `src/eval/run.py:51` sets `candidates = ds.resumes` (all 19), ignoring the train/test split from `split_resumes()`.
3. **No confidence intervals:** Small sample → high variance; no statistical significance testing.
4. **No external datasets:** Only the bundled synthetic dataset is used.
5. **No real-world hiring accuracy claim:** Documentation correctly states this (README line 200).
6. **Binary metrics saturate:** With few relevant items per query, Precision/Recall saturate; nDCG is more informative.
7. **Skill catalog limits recall:** HTML/CSS, Django, Airflow not in `SKILL_CATALOG` (documented limitation).
8. **Semantic/hybrid are zero-shot:** No fine-tuning (documented).

---

## 8. Existing Test Results

**Test files (13):**
- `test_api.py` — 3 tests (health, analyze sample, invalid upload)
- `test_api_history.py` — 4 tests (history roundtrip, missing input, invalid extension, oversized text)
- `test_ats_engine.py` — 4 tests (technical tokens, percentage calculation, empty inputs, identical docs)
- `test_eval_metrics.py` — 5 tests (precision/recall, reciprocal rank, nDCG, evaluate_ranking, skill PRF)
- `test_explainability.py` — 7 tests (evidence, missing detail, semantic type, score breakdown, confidence meaning, API provenance)
- `test_gemini_analyzer.py` — 8 tests (demo mode, disabled demo, API failure, no fabrication, bullets from resume, no bullets)
- `test_gemini_resilience.py` — 12 tests (malformed JSON, missing fields, empty response, timeout, rate limit, non-retryable, retry, usage tracking, injection, JSON extraction)
- `test_hybrid_matcher.py` — 9 tests (technical terms, exact/missing skills, weights sum, semantic fallback, experience evidence, personal characteristics, requirement scores, configurable weights, requirements extraction, split sections)
- `test_report.py` — 3 tests (short resume, long resume multipage, auth required)
- `test_security.py` — 10 tests (register/login/me, wrong password, hashed password, unauth blocked, cross-user access, invalid PDF, binary text, empty file, disallowed extension, rate limit, raw resume privacy, secrets not exposed)
- `test_similarity.py` — unittest-style, ~12 test methods (preprocessing, vectorization, similarity, ranking, integration)
- `test_vectorize.py` — 3 tests (technical terms, feature names, deprecation warning)

**Test command:** `PYTHONPATH=. python3 -m pytest -q`

**Test dependencies:** `bcrypt` is required by `backend/security.py`. The conftest sets `bcrypt_rounds=4` for fast tests.

**Known test gaps (no tests exist for):**
- Document extraction of malformed/empty/oversized/corrupted files via `backend.extractor`
- Scanned PDF behavior
- Skill aliases beyond the static catalog
- False positive skill detection
- Configurable/invalid hybrid weights
- Experience date parsing edge cases (overlapping, current, ambiguous)
- Gemini evidence validation / fabricated quotation detection
- Batch ranking ties, missing results, deterministic hybrid ranking
- `/api/gemini/usage` authorization
- Cross-user access on report download
- Database deletion cascading
- Evaluation train/validation/test split correctness

---

## 9. Documentation vs Code Discrepancies

| Claim | Location | Actual Code | Match? |
|-------|----------|-------------|--------|
| "Section-level Sentence-Transformer similarity" | README:52 | `backend/hybrid_matcher.py:351` does section-based semantic | Yes |
| "weights renormalized when a component is unavailable" | README:84 | `HybridWeights.normalized()` does this | Yes |
| "prompt-injection defense" | README:93 | `_detect_injection()` exists, advisory only | Yes |
| "Cost controls: global daily cap and per-user hourly cap" | README:95 | `CostLimiter` in `security.py` | Yes |
| "usage counters exposed at /api/gemini/usage" | README:95 | Endpoint exists, no auth | Partial |
| "All history/report endpoints are scoped to the authenticated user" | README:176 | Code does this | Yes |
| "encrypted/malformed handling" | README:57 | Extractor rejects encrypted/malformed | Yes |
| "non-root Docker images" | README:57 | Need to verify Dockerfiles | Unverified |
| Hybrid nDCG@5 = 0.895 | README:188 | reports/results_table.md confirms 0.895201 | Yes |
| "No machine-learning model was trained" | README:5 | Correct — integrates pretrained models only | Yes |

---

## 10. Dependencies — Duplicated, Unused, or Conflicting

| Dependency | Used in backend? | Used in src/? | Used in frontend? | Notes |
|------------|-----------------|---------------|-------------------|-------|
| fastapi | Yes | No | No | Active |
| uvicorn | Yes | No | No | Active |
| python-multipart | Yes | No | No | Active |
| python-dotenv | Yes | Yes (config.py) | No | Active |
| pydantic | Yes | No | No | Active |
| PyJWT | Yes | No | No | Active |
| bcrypt | Yes | No | No | Active |
| google-genai | Yes | No | No | Active |
| SQLAlchemy | Yes | No | No | Active |
| alembic | Yes | No | No | Active |
| pdfplumber | Yes (extractor) | Yes (pdf_parser) | No | Duplicated parsing |
| pypdf | Yes (extractor) | No | No | Active |
| python-docx | Yes (extractor) | No | No | Active |
| reportlab | Yes (report) | No | No | Active |
| scikit-learn | Indirect (via src) | Yes | No | Active |
| nltk | Listed | Not imported in preprocess.py | No | Listed but unused (ENGLISH_STOP_WORDS from sklearn) |
| pandas | No (backend) | Yes (ranker, eval) | No | Used in src/ |
| numpy | No (backend) | Yes | No | Used in src/ |
| sentence-transformers | Yes (hybrid) | Yes (eval models) | No | Optional, graceful fallback |
| streamlit | Listed | No | No | Legacy app/ only |
| plotly | Listed | No | No | Legacy app/ only |

**nltk is listed in requirements.txt but not imported anywhere in the active code path.** `src/preprocess.py` uses `sklearn.feature_extraction.text.ENGLISH_STOP_WORDS` instead.

---

## 11. Dead or Unreachable Code Paths

1. `src/main.py` — CLI entry point, not imported by backend or frontend.
2. `app/app.py` and `app/streamlit_app.py` — Streamlit UIs, not part of the active deployment.
3. `src/pdf_parser.py` — Not imported by `backend/main.py` or `backend/extractor.py`.
4. `src/utils.py` — Generic utilities, not imported by backend.
5. `src/ranker.py` — `ResumeRanker` not imported by backend; `backend/hybrid_matcher.py` does its own ranking.
6. `src/similarity.py` — `SimilarityCalculator` IS imported by backend (ats_engine, hybrid_matcher).
7. `src/vectorize.py` — `ResumeVectorizer` IS imported by backend.
8. `src/preprocess.py` — `TextPreprocessor` IS imported by backend.
9. `backend/report.py` — Used by `backend/main.py` report download endpoint.
10. `migrations/` — Alembic migrations exist but `init_db()` uses `create_all()` instead.

---

## 12. Test Coverage of Production Implementation

| Production Module | Test Coverage | Gap |
|-------------------|--------------|-----|
| `backend/main.py` | Partial (test_api, test_api_history, test_security) | No batch endpoint tests, no Gemini usage auth tests |
| `backend/extractor.py` | None | No extraction tests for malformed/empty/oversized/scanned |
| `backend/ats_engine.py` | Good (test_ats_engine) | None significant |
| `backend/hybrid_matcher.py` | Good (test_hybrid_matcher, test_explainability) | No invalid weight tests, no empty JD/resume edge cases |
| `backend/gemini_analyzer.py` | Good (test_gemini_analyzer, test_gemini_resilience) | No evidence validation tests |
| `backend/security.py` | Good (test_security) | No X-Forwarded-For spoofing test |
| `backend/database.py` | Indirect | No cascading deletion test |
| `backend/report.py` | Good (test_report) | None significant |
| `src/*` | Good (test_similarity, test_vectorize) | src/main.py, src/pdf_parser.py, src/utils.py not tested |
| `src/eval/*` | Good (test_eval_metrics) | No split leakage tests |

---

## 13. Files That Need Modification

**Critical (bugs/security):**
1. `backend/hybrid_matcher.py` — `_resume_years()` hardcoded 2026, overlapping periods, 0.0 vs None ambiguity
2. `backend/security.py` — `client_key()` trusts X-Forwarded-For blindly
3. `backend/main.py` — `/api/gemini/usage` unauthenticated, batch ranking by Gemini only
4. `backend/extractor.py` — No distinction between scanned and malformed PDFs

**High (ML methodology):**
5. `backend/hybrid_matcher.py` — SKILL_CATALOG needs ontology structure (categories, provenance, match types)
6. `backend/hybrid_matcher.py` — Experience extraction needs merge of overlapping periods, full-time/part-time/internship distinction
7. `backend/hybrid_matcher.py` — Hybrid weights need validation (non-negative, handle missing components, division by zero)

**Medium (documentation, testing):**
8. `docs/ARCHITECTURE.md` — Update to reflect actual active entry points
9. `README.md` — Add screenshots, clarify limitations
10. `EVALUATION.md` — Document that test split is unused for ranking
11. `SECURITY.md` — Document X-Forwarded-For limitation, unauthenticated usage endpoint
12. `tests/` — Add extraction tests, skill ontology tests, experience tests, evidence validation tests
13. `AUDIT_BASELINE.md` — This file

**Low (cleanup):**
14. `app/` — Legacy Streamlit, mark as legacy or remove
15. `src/main.py`, `src/pdf_parser.py`, `src/utils.py` — Dead code, document as legacy

---

## 14. Summary of Key Findings

1. **Active entry point is `backend/main.py` (FastAPI).** The React frontend is the active UI. Streamlit (`app/`) and `src/main.py` CLI are legacy.
2. **Shared NLP modules (`src/preprocess.py`, `src/vectorize.py`, `src/similarity.py`) are imported by `backend/ats_engine.py` and `backend/hybrid_matcher.py`.** These are the bridge between legacy and active code.
3. **Duplicate PDF parsing exists** (`backend/extractor.py` vs `src/pdf_parser.py`) but only the backend one is used in production.
4. **Bugs found:** hardcoded 2026 year, X-Forwarded-For trust, unauthenticated usage endpoint, batch ranking limitations, overlapping experience double-counting, scanned PDF indistinguishability.
5. **Security is generally good** (bcrypt, JWT, per-user scoping, generic errors, raw resume off by default) but has gaps (rate limiter not distributed, usage endpoint public, no token revocation).
6. **ML methodology is honest** (no training claimed, synthetic data disclosed, heuristic weights admitted) but needs rigor (weight validation, experience parsing fixes, skill ontology).
7. **Tests are comprehensive for the hybrid matcher and Gemini** but missing for document extraction and experience parsing.
8. **Documentation is mostly accurate** but needs updates for architecture clarity and limitation transparency.
