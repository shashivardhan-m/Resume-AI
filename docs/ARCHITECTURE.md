# Architecture

This document describes the **actual, running implementation** of the Resume-AI
backend and frontend. It is intentionally simple — no unnecessary abstraction,
no enterprise-grade patterns that are not implemented, and no claims about
components that do not exist in code.

## 1. Active Entry Points

| Entry point | File | Purpose |
|-------------|------|---------|
| FastAPI API | `backend/main.py:app` | REST API, all routes, auth, middleware, lifespan |
| Dev server | `backend/main.py:__main__` | `uvicorn backend.main:app --reload --port 8000` |
| React SPA | `frontend/src/main.jsx` | Vite dev server on port 5173 |
| Production frontend | `frontend/src/App.jsx` | Route shell, auth gating, page layout |

**Not part of the active deployment (legacy):**
- `app/app.py` and `app/streamlit_app.py` — Streamlit UIs. Not imported by `backend/main.py`, not referenced by the React frontend.
- `src/main.py` — `ResumeScreeningSystem` CLI. Standalone, not used by the API or frontend.
- `src/pdf_parser.py` — File-path-based PDF parser. The FastAPI backend uses `backend/extractor.py` instead.

## 2. Module Responsibilities

### Backend (`backend/`)

| Module | Responsibility |
|--------|---------------|
| `main.py` | FastAPI application, all HTTP routes (`/api/*`), lifespan (init DB, purge expired), CORS, rate-limit middleware, error handlers, auth dependency wiring |
| `config.py` | `Settings` dataclass (env-driven), `validate_settings()` fail-fast production checks |
| `database.py` | SQLAlchemy engine, `User`, `JobDescription`, `Analysis`, `Finding` models, `init_db()`, SQLite migration helper, `get_db()` session dependency, JSON serialize/deserialize |
| `extractor.py` | File validation (extension, MIME, magic bytes, size), PDF/DOCX/TXT text extraction, encrypted/malformed rejection, empty-text detection |
| `ats_engine.py` | TF-IDF ATS engine wrapping `src/preprocess.py`, `src/vectorize.py`, `src/similarity.py`. Computes `ats_percentage = cosine_similarity * 100` + matched terms |
| `hybrid_matcher.py` | Hybrid job-suitability matcher: keyword (TF-IDF), exact skill (alias catalog), semantic (Sentence-Transformer sections), experience (date/degree evidence). Configurable weights, score breakdown, provenance |
| `gemini_analyzer.py` | Gemini API client: structured JSON via Pydantic schema, JSON extraction from fences/prose, retry with backoff, per-request timeout, prompt-injection detection, demo fallback, usage tracking |
| `schemas.py` | Pydantic v2 schemas: API contracts (`AnalysisResponse`, `BatchAnalysisItem`, auth), Gemini structured output schema (`GeminiStructuredAnalysis`) |
| `security.py` | bcrypt password hashing (SHA-256 pre-hash), JWT create/decode, `get_current_user` dependency, in-memory `RateLimiter` (per-IP), `CostLimiter` (per-user hourly + global daily) |
| `report.py` | ReportLab PDF report generation from stored `Analysis` + `Finding` records |

### Shared NLP modules (`src/`)

These are imported by `backend/ats_engine.py` and `backend/hybrid_matcher.py`:

| Module | Responsibility |
|--------|---------------|
| `src/preprocess.py` | `TextPreprocessor` — lowercasing, email/phone/URL removal, technical-aware tokenization (preserves `c++`, `c#`, `.net`, `node.js`, `ci/cd`), stop-word removal |
| `src/vectorize.py` | `ResumeVectorizer` — scikit-learn `TfidfVectorizer` wrapper using the technical tokenizer, n-gram (1-2), max_features=5000 |
| `src/similarity.py` | `SimilarityCalculator` — cosine similarity via sklearn, batch scoring, ranking helpers |

### Legacy (not imported by active code)

| Module | Status |
|--------|--------|
| `src/main.py` | Standalone CLI, not used by API/frontend |
| `src/pdf_parser.py` | Replaced by `backend/extractor.py` for the API path |
| `src/ranker.py` | Not imported by backend; hybrid_matcher does its own ranking |
| `src/utils.py` | Generic utilities, not imported by backend |
| `app/app.py`, `app/streamlit_app.py` | Streamlit UIs, superseded by React frontend |

## 3. Request Lifecycle (Analysis)

```
Client (React) ──► FastAPI ──► Middleware ──► Route Handler ──► DB / External
```

1. **CORS preflight / rate-limit middleware** — every `/api/` request (except `/api/health`) passes through the in-memory fixed-window rate limiter keyed by client IP.
2. **Auth resolution** — `get_current_user` resolves the bearer JWT. When `AUTH_REQUIRED=false` (dev default), a shared default user is used. When `true`, a valid token is mandatory and all DB queries are filtered by `user_id`.
3. **`POST /api/analyze`**:
   a. Extract text from uploaded file (or use pasted text). Extension + MIME + magic-byte + size validation.
   b. Validate text length limits.
   c. Charge Gemini cost cap (if Gemini configured).
   d. Compute TF-IDF ATS match (if JD provided).
   e. Call Gemini structured analysis (or demo fallback if no API key).
   f. Best-effort hybrid matcher call for keyword/semantic signals in the report.
   g. Persist `Analysis` + `JobDescription` + `Finding` records, all scoped to `user_id`.
   h. Return `AnalysisResponse` with score provenance (measured vs LLM judgment vs demo).
4. **`POST /api/hybrid-match`**: Extraction → `hybrid_matcher.match()` → return measured component breakdown (no LLM).
5. **`POST /api/analyze-batch`**: For each file, extract → ATS → Gemini → collect results → sort by `hybrid_score` descending (deterministic); `gemini_score` shown separately as LLM judgment; errors sink to bottom → return list with ranks.
6. **History endpoints**: `GET/DELETE /api/history[/{id}]` — all queries filtered by `user_id`; other users' records return 404 (no existence leak).
7. **`GET /api/history/{id}/report.pdf`**: Build ReportLab PDF from stored records.

## 4. Data Flow

```
Resume file / text ──► extractor.py ──► plain text
                              │
                              ├─► ats_engine.py ──► TF-IDF cosine % + matched terms
                              │
                              ├─► hybrid_matcher.py ──► keyword / skill / semantic /
                              │                       experience components + score breakdown
                              │
                              └─► gemini_analyzer.py ──► Gemini API ──► structured JSON
                                                            │
                                                            └─► Pydantic validation ──► analysis record

Analysis + Findings ──► database.py (SQLAlchemy) ──► SQLite (dev) / PostgreSQL (prod)
                              │
                              └─► report.py ──► ReportLab PDF ──► download endpoint
```

- Raw resume text is persisted only when `STORE_RAW_RESUME=true` (default `false`).
- Resume text is never logged; logs contain only metadata (user id, filename, lengths, scores).
- Gemini receives resume + JD text; the prompt treats both as untrusted data and instructs the model to ignore embedded instructions.

## 5. ML Processing Flow

### TF-IDF keyword baseline
1. `TextPreprocessor.clean_text()` → lowercases, strips emails/phones/URLs, removes non-technical punctuation.
2. `technical_tokenizer()` → preserves `c++`, `c#`, `.net`, `node.js`, `ci/cd` as single tokens.
3. Stop-word removal (sklearn `ENGLISH_STOP_WORDS` + custom resume/cv terms).
4. `ResumeVectorizer.fit_transform([jd, resume])` → TF-IDF matrix, n-gram (1,2), max_features=5000.
5. `SimilarityCalculator.cosine_similarity_score()` → cosine in [0,1] → `* 100` → percentage.

### Skill extraction (alias-aware)
1. `SKILL_CATALOG` maps canonical skill → list of aliases (e.g., `kubernetes` → [`kubernetes`, `k8s`]).
2. Regex patterns with word boundaries (`(?<![a-z0-9])alias(?![a-z0-9])`) scan resume and JD text.
3. Exact match = skill name or alias found verbatim in both.
4. Evidence = first verbatim resume line mentioning the skill.

### Semantic matching (section-level, optional)
1. Resume text split into sections (`header`, `experience`, `skills`, `projects`, `education`, `summary`) by heading detection.
2. Each section + each JD requirement embedded with Sentence-Transformer `all-MiniLM-L6-v2` (normalized embeddings).
3. For each requirement, max cosine similarity across all resume sections → requirement score.
4. If the model cannot load (missing dependency, offline, download failure), semantic scoring returns `None` and the hybrid score is recomputed from remaining components.

### Experience extraction
1. Resume text split into sections; **only the experience/employment section is parsed** for date ranges.
2. Regex finds explicit `N+ years` mentions and `YYYY-YYYY` / `YYYY-present` ranges **within the experience section only**.
3. Overlapping/adjacent date ranges are merged to avoid double-counting concurrent roles.
4. "Present"/"current" maps to `date.today().year` dynamically (not hardcoded).
5. Degree level detected from tokens (`bachelor`=1, `master`=2, `phd=3) in the **education section**.
6. Compared against JD-stated requirements (years, degree).
7. If no experience section is identifiable, explicit "X years" statements fall back to whole text; date ranges are NOT parsed from education/projects/unknown sections.

### Skill context classification
1. `extract_skills_with_context()` splits resume into sections and tags each skill match with its source context: `skills`, `experience`, `project`, `education`, `summary`, or `unknown`.
2. `classify_skill_context()` separates skills into `demonstrated` (skills/experience/project sections) and `mentioned` (education/summary/unknown).
3. `get_demonstrated_skills()` returns only skills from demonstrated-proficiency contexts.
4. Hybrid matcher output includes `skill_context` field with this classification.

### Hybrid scoring
1. Four components computed independently: keyword (0-100), skill (matched/total * 100), semantic (mean requirement score * 100), experience (met requirements / total * 100).
2. Components that are `None` (unavailable) are excluded.
3. Weights are renormalized over available components so they sum to 1.0.
4. Overall = sum(component * normalized_weight).
5. All components are measured mathematically; no LLM judgment in the hybrid score.
6. **Batch ranking uses deterministic hybrid score; Gemini score displayed separately with `score_source` label.**

## 6. Database Interaction

**Tables:**
- `users(id, email, password_hash, is_active, created_at)`
- `job_descriptions(id, user_id, title, text, created_at)` — one row per submitted JD
- `analyses(id, user_id, file_name, job_description_id, score, ats_score, keyword_match, semantic_match, summary, section_scores(JSON), key_strengths(JSON), recommended_skills(JSON), demo_mode, message, scoring_method, raw_resume_text, created_at)`
- `findings(id, analysis_id, type, section, text, suggestion)` — cascade delete with analysis

**Access control:**
- Every write sets `user_id` from the authenticated user (or default user when auth is off).
- Every read filters `WHERE user_id = <authenticated user id>`.
- `DELETE` also filters by user; other users' records return 404.
- `Analysis.findings` uses `cascade="all, delete-orphan"` so deleting an analysis removes its findings.

**Migrations:**
- `alembic.ini` + `migrations/` exist (initial revision).
- `init_db()` calls `Base.metadata.create_all()` for dev convenience, plus a SQLite `_migrate_sqlite()` helper that adds missing columns to existing tables.
- Production should use `alembic upgrade head`.

## 7. External LLM Interaction (Gemini)

- SDK: `google-genai` (optional import; `None` if not installed).
- Model: `GEMINI_MODEL` env (default `gemini-3.8-flash`).
- Structured output: `response_mime_type="application/json"` + `response_json_schema` = `GeminiStructuredAnalysis.model_json_schema()`.
- Prompt: treats resume and JD as untrusted data, forbids invented metrics/employers/qualifications, requires verbatim evidence quotes, uses `[insert verified metric]` placeholders.
- **Evidence provenance validation:** `_validate_evidence_fields()` enforces field-specific source checking:
  - Candidate achievements/skills/experience/projects: evidence must be verbatim in resume
  - Job requirements (missing-skill explanations): evidence must be verbatim in JD
  - Non-verbatim evidence replaced with placeholder
- **Bullet rewrite provenance:** rewrites flagged with `verified: false` and `verification_note` indicating they are LLM-generated suggestions requiring human verification; not factual claims.
- Resilience: retry with exponential backoff (5xx, 429, timeouts), per-request timeout via `asyncio.wait_for` + `asyncio.to_thread`, rate-limit (429) handling.
- Demo mode: when no API key and `ALLOW_DEMO_MODE=true`, a heuristic fallback returns clearly-labelled `demo_mode=True` results. Never presented as a real AI assessment.
- Usage tracking: module-level thread-safe counters (api_calls, prompt_tokens, candidates_tokens, total_tokens, errors). Exposed at `GET /api/gemini/usage` (aggregate counts only, no secrets, no per-user breakdown; authenticated via `require_auth`).
- Cost controls: `CostLimiter` enforces global daily cap + per-user hourly cap; 429 when exceeded.

## 8. Deployment Architecture

```
┌─────────────┐      HTTPS/WSS      ┌──────────────────┐
│   Client    │ ◄───────────────────►  nginx (frontend) │
│  (React)    │      :80 / :443     │   static build   │
└─────────────┘                     │  proxies /api    │
                                   └────────┬─────────┘
                                            │ HTTP :8000
                                   ┌────────▼─────────┐
                                   │  FastAPI backend │
                                   │  (non-root)      │
                                   │  SQLite/Postgres │
                                   └──────────────────┘
```

- **Docker Compose** (`docker-compose.yml`): `backend` container (non-root) on `:8000`, `frontend` container (non-root nginx) on `:8080`, `db_data` volume for SQLite persistence.
- **Backend healthcheck:** `GET http://127.0.0.1:8000/api/health`.
- **Frontend healthcheck:** `wget http://127.0.0.1:8080/`.
- **Environment variables** are loaded from `.env` (or `.env.production`); never committed.
- **Production minimums:** `AUTH_REQUIRED=true`, strong `JWT_SECRET`, explicit `CORS_ORIGINS` (no `*`), `ALLOW_DEMO_MODE=false`, `GEMINI_API_KEY` set, `DEBUG=false`, `RETENTION_DAYS=30`, `STORE_RAW_RESUME=false`.

**Limitations of the deployment architecture:**
- Rate limiter and cost limiter are in-memory; not shared across multiple backend instances. Use Redis or edge-level limiting for multi-instance deployments.
- Retention purge runs only at startup; long-lived processes need a scheduled cron/worker.
- SQLite is suitable for demos and low traffic; PostgreSQL recommended for production scale.
- No refresh tokens or JWT revocation; a stolen token is valid until expiry.
