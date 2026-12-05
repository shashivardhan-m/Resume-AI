# AI Resume Analyzer (Full-Stack: React + FastAPI + Gemini API + ATS Engine)

A full-stack AI Resume Analyzer that bridges classical keyword ATS evaluation with modern LLM reasoning powered by Google's Gemini API (the model is configured through `GEMINI_MODEL`, default `gemini-3.8-flash`).

---

## Architecture Overview

```
Resume-AI/
├── backend/
│   ├── main.py              # FastAPI application (CORS, REST routes)
│   ├── gemini_analyzer.py   # Google GenAI SDK integration with Pydantic JSON schemas
│   ├── ats_engine.py        # Classical TF-IDF Cosine Similarity engine (from src/)
│   ├── extractor.py         # Multi-format document parsing (PDF, DOCX, TXT)
│   ├── database.py          # SQLAlchemy SQLite / PostgreSQL models
│   └── schemas.py           # Pydantic validation models
├── frontend/                # Modern React (Vite + Tailwind CSS + Lucide Icons)
│   ├── src/
│   │   ├── App.jsx          # Interactive dashboard (Upload, Score Gauge, Rewrites, History)
│   │   ├── main.jsx
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
├── src/                     # Core NLP modules (Preprocessing, Vectorization, Similarity)
├── data/                    # Sample synthetic job descriptions and resumes
├── app/                     # Legacy Streamlit interface
├── .env.example             # Environment configuration template
└── requirements.txt
```

---

## Key Features

1. **Multi-Format Document Parsing:**
   - PDF extraction via `pdfplumber` with fallback to `pypdf`.
   - DOCX extraction via `python-docx` (paragraphs and tables).
   - Plain text / markdown support with file size & MIME checks.

2. **Gemini AI Deep Reasoning (model from `GEMINI_MODEL`, default `gemini-3.8-flash`):**
   - **Score out of 100** with section breakdown:
     - *Impact & Quantified Metrics*
     - *Skills Alignment*
     - *Structure & Formatting*
     - *Role Relevance*
   - **Skill Gap Analysis:** Matched vs. Missing skills identified against target job descriptions.
   - **Top 3 Weakest Bullet Rewrites (STAR Method):** Transforms vague responsibilities into quantifiable accomplishments with recruiter rationale and one-click copy.
   - **Executive Recruiter Summary:** High-signal 2-3 sentence recruiter assessment.
   - **Guaranteed JSON Output:** Strictly validated against Pydantic schemas.

3. **Hybrid ATS Keyword Matching:**
   - Combines classical TF-IDF and Cosine Similarity (from `src/`) to display an accurate ATS keyword compatibility score alongside LLM reasoning.

4. **Recruiter Batch Mode:**
   - Upload multiple candidate resumes at once against a job description to generate a ranked candidate leaderboard.

5. **History & Persistence:**
   - SQLite (default) and PostgreSQL support via SQLAlchemy to store and revisit past evaluations.

---

## Setup & Running

### 1. Prerequisites
- Python 3.10+
- Node.js 18+ and npm

### 2. Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Add your Gemini API Key in `.env`:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.8-flash
DATABASE_URL=sqlite:///./data/resume_ai.db
```
If no API key is configured (or the Gemini SDK is not installed), the app uses a heuristic demo mode. Demo scores are illustrative, not validated hiring assessments.

### 3. Backend Setup
```bash
pip install -r requirements.txt
# No NLTK corpus downloads are required by the current ATS preprocessor.
```
Start the FastAPI server:
```bash
uvicorn backend.main:app --reload --port 8000
```
API Documentation will be live at `http://localhost:8000/docs`.

### 4. Frontend Setup
In a separate terminal:
```bash
cd frontend
npm install
npm run dev
```
Open your browser at `http://localhost:5173`.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/analyze` | Upload resume (PDF/DOCX) + job description for full Gemini & ATS analysis |
| `POST` | `/api/analyze-batch` | Batch recruiter ranking for multiple candidate resumes |
| `GET` | `/api/history` | List previously analyzed resumes |
| `GET` | `/api/history/{id}` | Detailed findings and bullet rewrites for a specific analysis |
| `DELETE` | `/api/history/{id}` | Remove an analysis record |
| `GET` | `/api/sample` | Load bundled sample job description and resume |
| `GET` | `/api/health` | Check API and Gemini configuration status |

### Hybrid matching (upgraded ATS engine)

`POST /api/hybrid-match` runs a configurable, explainable **job-suitability**
matcher that keeps the classical TF-IDF cosine as the baseline and adds:

1. TF-IDF keyword similarity (baseline).
2. Technical skill extraction (alias-aware: `C++`, `C#`, `.NET`, `Node.js`, `CI/CD`, ...).
3. Exact skill matching.
4. Semantic similarity via Sentence Transformers (section-level, not full-document).
5. Missing-skill identification.
6. Experience / qualification matching (only where the JD states a requirement).
7. Per-requirement, explainable scores.

Configuration (environment variables): `SENTENCE_TRANSFORMER_MODEL`
(default `all-MiniLM-L6-v2`), `W_KEYWORD`, `W_SKILL`, `W_SEMANTIC`,
`W_EXPERIENCE`. The embedding model is loaded once and cached; if it cannot be
downloaded, semantic scoring is disabled and the overall score is recomputed
from the remaining components.

The score is a **heuristic job-suitability indicator, NOT a real ATS score and
NOT a measure of resume quality**. Personal characteristics (name, contact,
location) are excluded from all components.

Evaluate the baseline vs hybrid on the bundled synthetic labeled dataset:

```bash
PYTHONPATH=. python3 scripts/evaluate_hybrid.py
```

It reports Precision@K, Recall@K, nDCG@K and MRR for both systems. On the
bundled dataset the hybrid performs on par with the TF-IDF baseline (no accuracy
gain is claimed); see the script output and its stated limitations.

---

## License
MIT.


## Important limitations

- ATS similarity is a TF-IDF cosine-similarity heuristic, not a score from a real applicant tracking system.
- Gemini output and heuristic demo output are suggestions, not objective hiring decisions. Verify all suggested resume claims and metrics; never add unverified achievements.
- The application currently has no user authentication or per-user authorization. Do not expose it publicly or upload real candidate data until access control, retention, and privacy safeguards are implemented.
- Configure `CORS_ORIGINS` to the exact frontend origin(s) before deployment.
