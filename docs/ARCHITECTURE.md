# Architecture

## Component view

```mermaid
flowchart TB
  subgraph Client
    SPA[React SPA<br/>Vite + Tailwind + Lucide]
  end
  subgraph Server
    API[FastAPI app]
    AUTH[Auth: JWT + bcrypt]
    EXT[Extractor<br/>PDF/DOCX/TXT]
    ATS[TF-IDF ATS engine]
    SEM[Sentence-Transformer<br/>pretrained, cached]
    HY[Hybrid matcher]
    LLM[Gemini analyzer<br/>Pydantic structured output]
    RPT[ReportLab PDF]
  end
  DB[(SQLAlchemy<br/>SQLite/PostgreSQL)]
  SPA -->|REST + Bearer| API
  API --> AUTH
  API --> EXT --> ATS
  API --> SEM
  API --> HY
  API --> LLM
  API --> DB
  API --> RPT
  SPA -->|download report| RPT
```

## Request flow (analysis)
1. Client uploads resume + JD to `POST /api/analyze` (JWT required when `AUTH_REQUIRED=true`).
2. Extractor validates size/extension/magic bytes/MIME and extracts text.
3. TF-IDF ATS computes keyword similarity; hybrid matcher adds skills + semantic + experience.
4. Gemini returns schema-valid JSON (or demo mode if unconfigured).
5. Result + findings persisted with `user_id`; PDF report can be generated on demand.

## Data model
- `users(id, email, password_hash, is_active, created_at)`
- `analyses(id, user_id, file_name, job_description_id, score, ats_score, keyword_match, semantic_match, summary, section_scores, key_strengths, recommended_skills, demo_mode, message, scoring_method, raw_resume_text, created_at)`
- `findings(id, analysis_id, type, section, text, suggestion)`
- `job_descriptions(id, user_id, title, text, created_at)`

## Deployment topology
- `backend` container (non-root) on `:8000`, persistent `db_data` volume.
- `frontend` container (non-root nginx) on `:8080`, serves static build and proxies `/api` to `backend`.
- See `DEPLOYMENT.md`.