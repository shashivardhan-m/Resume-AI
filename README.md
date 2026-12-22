# AI Resume Analyzer

A full-stack resume–job matching and feedback platform built with **React + FastAPI + SQLAlchemy**, combining a classical **TF-IDF / cosine-similarity** ATS baseline with an optional **Sentence-Transformer** semantic matcher and **Google Gemini** structured analysis.

> **Scope note:** this project **integrates** a pretrained Sentence-Transformer model and the Gemini API. **No machine-learning model was trained or fine-tuned** here. Scores are heuristics/LLM judgments, not validated hiring decisions.

---

## Table of contents
- [Architecture](#architecture)
- [Features](#features)
- [Technology stack](#technology-stack)
- [NLP methodology](#nlp-methodology)
- [Gemini integration](#gemini-integration)
- [Installation](#installation)
- [Demo instructions](#demo-instructions)
- [API documentation](#api-documentation)
- [Evaluation results](#evaluation-results)
- [Screenshots](#screenshots)
- [Security](#security)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

---

## Architecture

```mermaid
flowchart LR
  U[User / Recruiter] --> FE[React SPA (Vite + Tailwind)]
  FE -->|REST + JWT| API[FastAPI]
  API --> EXT[Document extractor<br/>PDF/DOCX/TXT + signature/MIME checks]
  API --> TF[TF-IDF ATS engine]
  API --> SEM[Sentence-Transformer<br/>semantic matcher]
  API --> HY[Hybrid matcher<br/>keyword+skills+semantic+experience]
  API --> LLM[Gemini API<br/>structured JSON via Pydantic]
  API --> DB[(SQLAlchemy<br/>SQLite / PostgreSQL)]
  API --> PDF[ReportLab PDF report]
  FE -->|download| PDF
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for a deeper walkthrough.

---

## Features

- **Multi-format parsing** — PDF (`pdfplumber` → `pypdf` fallback), DOCX (paragraphs + tables), TXT/MD, with size, extension, magic-byte and MIME validation.
- **Classical ATS baseline** — TF-IDF cosine similarity with matched-term evidence.
- **Semantic matching** — section-level Sentence-Transformer similarity (pretrained `all-MiniLM-L6-v2`, cached, graceful fallback) plus whole-document semantic comparison as a fallback signal.
- **Hybrid explainable matcher** — weighted keyword + exact-skill + semantic + experience components with per-requirement evidence and measured score breakdown.
- **Gemini deep analysis** — overall + section scores, skill gaps, STAR bullet rewrites, recruiter summary; strict Pydantic validation; prompt-injection defense; no fabricated metrics.
- **PDF reports** — professional, paginated report generated from stored results.
- **Auth & per-user history** — JWT + bcrypt, user-scoped records, retention and deletion.
- **Production hardening** — rate limiting, Gemini cost caps, secure CORS, security headers (nosniff, DENY, HSTS), generic errors, non-root Docker images.
- **Evaluation harness** — reproducible TF-IDF vs semantic vs hybrid comparison on a synthetic labelled dataset.

---

## Technology stack

| Layer | Technology |
|---|---|
| Frontend | React 18, Vite 6, Tailwind CSS, Lucide icons |
| Backend | FastAPI, Uvicorn, Pydantic v2 |
| Auth | PyJWT, bcrypt |
| NLP | scikit-learn (TF-IDF), Sentence-Transformers (pretrained), NLTK (preprocessing) |
| LLM | Google GenAI SDK (Gemini), structured output |
| DB | SQLAlchemy 2, Alembic, SQLite/PostgreSQL |
| Docs | ReportLab (PDF) |
| Packaging | Docker, Docker Compose, nginx (frontend) |
| CI | GitHub Actions |

---

## NLP methodology

1. **Preprocessing** — lowercasing, tokenization, stop-word removal (`src/preprocess.py`).
2. **TF-IDF vectorization** — n-gram (1–2) vectors; **cosine similarity** between resume and JD gives the keyword baseline (`src/vectorize.py`, `src/similarity.py`).
3. **Skill extraction** — alias-aware catalog matching (e.g., `k8s`→kubernetes, `cpp`→c++).
4. **Semantic similarity** — resume/JD sections embedded with a **pretrained** Sentence-Transformer; cosine similarity of normalized embeddings. This is **zero-shot** (no training).
5. **Hybrid scoring** — weighted sum of available components (weights renormalized when a component is unavailable), with an explicit measured `score_breakdown` and `score_provenance`.
6. **Explainability** — exact vs semantic match types, evidence quotes, JD requirement text, and "why/how to improve" for each skill.

---

## Gemini integration

- Uses the **Google GenAI SDK** with a **Pydantic schema** (`GeminiStructuredAnalysis`) so the model must return schema-valid JSON.
- The prompt grounds every recommendation in resume/JD evidence and forbids invented metrics, employers, or qualifications.
- **Prompt-injection defense**: injected instructions in the input are detected and ignored.
- **Resilience**: retries with backoff, per-request timeout, rate-limit handling, configurable model (`GEMINI_MODEL`).
- **Cost controls**: global daily cap and per-user hourly cap; usage counters exposed at `/api/gemini/usage` (authenticated).
- **Demo mode**: if no API key is configured (and `ALLOW_DEMO_MODE=true`), a heuristic preview is returned and clearly labelled `demo_mode` — never presented as a real AI assessment.

---

## Installation

### Prerequisites
- Python 3.11+
- Node.js 18+ and npm
- (Optional) a Gemini API key

### 1. Configure environment
```bash
cp .env.example .env
# edit .env: set GEMINI_API_KEY, CORS_ORIGINS, etc.
```

### 2. Backend
```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
# API docs: http://localhost:8000/docs
```

### 3. Frontend
```bash
cd frontend
npm install
npm run dev
# open http://localhost:5173
```

### 4. Run tests
```bash
PYTHONPATH=. python3 -m pytest -q
```

### Docker (recommended for a full run)
```bash
docker compose up --build -d
# frontend: http://localhost:8080  | backend: http://localhost:8000
```
See [`DEPLOYMENT.md`](DEPLOYMENT.md) for production configuration.

---

## Demo instructions

1. Start the stack (local or Docker).
2. Open the frontend and go to **New analysis**.
3. Click **Load sample** (or upload a PDF/DOCX/TXT) and paste a job description.
4. Run the analysis; review the score breakdown, skill evidence, missing skills, and bullet rewrites.
5. Click **Download PDF** for the report.
6. Revisit past runs under **History**.

No Gemini key? The app runs in clearly-labelled **demo mode**.

---

## API documentation

Interactive docs: `http://localhost:8000/docs`. Summary:

| Method | Endpoint | Auth | Description |
|---|---|---|---|
| `GET` | `/api/health` | No | Status + configuration flags (no secrets) |
| `POST` | `/api/auth/register` | No | Create account, returns JWT |
| `POST` | `/api/auth/login` | No | Login, returns JWT |
| `GET` | `/api/auth/me` | Yes | Current user |
| `POST` | `/api/analyze` | Yes | Analyze resume vs JD (multipart) |
| `POST` | `/api/analyze-batch` | Yes | Batch recruiter ranking |
| `POST` | `/api/hybrid-match` | Yes | Explainable hybrid job-suitability match |
| `GET` | `/api/history` | Yes | User's analyses |
| `GET` | `/api/history/{id}` | Yes | Analysis detail |
| `GET` | `/api/history/{id}/report.pdf` | Yes | Download PDF report |
| `DELETE` | `/api/history/{id}` | Yes | Delete one analysis |
| `DELETE` | `/api/history` | Yes | Clear user's history |
| `GET` | `/api/sample` | No | Bundled sample JD/resume |
| `GET` | `/api/gemini/usage` | Yes | Aggregate token/API usage (authenticated) |

Auth uses `Authorization: Bearer <token>`. All history/report endpoints are scoped to the authenticated user.

---

## Evaluation results

Run `python -m pip install -e ".[evaluation]"` and `python scripts/run_evaluation.py` from the checkout. The synthetic benchmark has 19 résumés and 6 jobs. Only 8 résumés enter the held-out rankings.

| Mean nDCG@5 | TF-IDF | Semantic | Hybrid |
|---|---:|---:|---:|
| All six jobs | .8098 | .7949 | .8302 |
| Four jobs with a grade ≥2 match | .9053 | .8763 | .8794 |

The backend and ML jobs have no qualified test candidate. The ranking reverses when they are excluded. Keep both views and avoid claims of hiring accuracy. See [sensitivity results](reports/sensitivity_v2.json). The v1 full-corpus evaluation included training candidates.

### Privacy defaults

Authentication is on by default. Use the example environment for 30-day expiry at startup. An unset or zero retention interval preserves existing installations until the operator selects a retention period. Deletion removes the last linked job description along with the analysis. With Gemini configured, analysis sends the submitted text to Gemini. Use synthetic inputs for demos.

Full details: [`EVALUATION.md`](EVALUATION.md), [`EVALUATION_METHODOLOGY.md`](EVALUATION_METHODOLOGY.md), [`reports/evaluation_v2.md`](reports/evaluation_v2.md), [`notebooks/evaluation.ipynb`](notebooks/evaluation.ipynb).

**Caveat:** the dataset is synthetic with labels assigned by construction; results validate the pipeline, not real hiring accuracy.

---

## Screenshots

No screenshots are committed yet. Add images to `docs/screenshots/` and reference them here, e.g.:

```markdown
![Dashboard](docs/screenshots/dashboard.png)
![Analysis results](docs/screenshots/results.png)
![PDF report](docs/screenshots/report.png)
```

See [`docs/screenshots/README.md`](docs/screenshots/README.md) for suggested captures.

---

## Security

Implemented: JWT + bcrypt auth, per-user scoping, upload signature/MIME/size checks, encrypted/malformed handling, rate limiting, Gemini cost caps, secure CORS, env validation, generic errors, `STORE_RAW_RESUME` (default off), retention purge, non-root containers. Remaining risks are listed in [`SECURITY.md`](SECURITY.md).

---

## Limitations

- TF-IDF/ATS similarity is a heuristic, **not** a real applicant-tracking-system score.
- Semantic/hybrid scores are **zero-shot** and uncalibrated; not probabilities.
- Gemini and demo outputs are suggestions, **not** objective hiring decisions; never add unverified achievements.
- Evaluation uses **synthetic** data; no real-world accuracy is claimed.
- SQLite + single backend replica suits demos; use PostgreSQL for scale.
- The default Docker image is slim (no `sentence-transformers`); semantic fields show "Not available" unless built with full `requirements.txt`.

---

## Future improvements

- Refresh tokens + JWT revocation; email verification, password reset, MFA.
- Distributed rate/cost limiting (Redis) for multi-instance deployments.
- PostgreSQL + object storage for scale; scheduled retention jobs.
- Fine-tune / calibrate a domain embedding model (would be a separate, explicitly-trained component).
- Human-in-the-loop review and bias/fairness audits on real anonymized data.
- Richer PDF templates and per-section drill-downs.

---

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## License

MIT — see [`LICENSE`](LICENSE).