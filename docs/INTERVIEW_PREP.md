# Technical Interview Preparation

This guide explains the core concepts behind the AI Resume Analyzer and how each is used in this project. It is written for technical interviews and master's applications.

> **Honesty rule:** this project **integrates** a pretrained Sentence-Transformer and the Gemini API. It does **not** train or fine-tune a model. Say "integrated/used a pretrained model" — never "trained a model".

---

## 1. TF-IDF (Term Frequency–Inverse Document Frequency)
- **What:** a weighting scheme. TF = how often a term appears in a document; IDF = log(N / df) down-weights terms common across all documents.
- **Why:** emphasizes rare, discriminative terms over ubiquitous ones.
- **In this project:** `src/vectorize.py` builds n-gram (1–2) TF-IDF vectors; the ATS baseline scores resume–JD overlap.
- **Likely Q:** "Why not just count words?" → common words dominate; IDF suppresses them.

## 2. Cosine similarity
- **What:** cosine of the angle between two vectors = dot / (||a||·||b||); ranges 0–1 for non-negative TF-IDF.
- **Why:** magnitude-invariant; compares direction/word-weight patterns.
- **In this project:** `src/similarity.py`; `ats_percentage = cosine * 100`.
- **Likely Q:** "Euclidean vs cosine?" → cosine ignores document length; better for text.

## 3. Sentence Transformers
- **What:** models that produce sentence/paragraph embeddings where semantic similarity ≈ cosine distance.
- **In this project:** `all-MiniLM-L6-v2` (pretrained), loaded once and cached; used for section-level semantic similarity.
- **Likely Q:** "How does this differ from TF-IDF?" → TF-IDF is lexical (exact tokens); embeddings capture paraphrase/synonyms.

## 4. Embeddings
- **What:** dense vectors mapping text to a semantic space.
- **In this project:** normalized embeddings; cosine of resume-section vs JD-requirement embeddings.
- **Likely Q:** "Why normalize?" → so dot product equals cosine similarity.

## 5. Semantic search
- **What:** retrieval by meaning, not exact keywords.
- **In this project:** semantic component of the hybrid matcher; catches matches without exact keyword overlap.
- **Likely Q:** "Failure modes?" → domain shift, negation, antonyms; mitigate with thresholds + human review.

## 6. LLM structured output
- **What:** constrain an LLM to emit schema-valid JSON.
- **In this project:** Gemini + a Pydantic schema; invalid output is rejected/retried.
- **Likely Q:** "How guarantee validity?" → schema validation, retries, and never trusting free text.

## 7. Pydantic
- **What:** runtime data validation via type-annotated models.
- **In this project:** request/response schemas and the Gemini output contract (`backend/schemas.py`).
- **Likely Q:** "Benefits?" → validation, serialization, self-documenting API.

## 8. FastAPI
- **What:** async Python web framework with dependency injection and OpenAPI docs.
- **In this project:** routes, `Depends` for DB/auth, automatic `/docs`.
- **Likely Q:** "Dependency injection?" → reusable, testable components (DB session, current user).

## 9. React API integration
- **What:** SPA calls the backend over REST, handles auth tokens and errors.
- **In this project:** `frontend/src/lib/api.js` centralizes fetch + Bearer token; `AppContext` manages state.
- **Likely Q:** "Where to store tokens?" → memory/localStorage with tradeoffs; production prefers httpOnly cookies.

## 10. SQLAlchemy
- **What:** Python ORM.
- **In this project:** models + sessions; every query scoped by `user_id`; Alembic migrations.
- **Likely Q:** "N+1 / scoping?" → filter by user, use relationships carefully.

## 11. Model evaluation
- **What:** measure ranking/retrieval quality.
- **In this project:** Precision@K, Recall@K, MRR, nDCG, skill-extraction P/R/F1 on a synthetic labelled set.
- **v2 methodology:** Held-out test candidates only (no candidate leakage); train/test split with TF-IDF fit on train only; per-job metrics reported.
- **Likely Q:** "Why nDCG?" → rewards putting highly relevant items higher (graded relevance).
- **Be honest:** synthetic data, zero-shot models, no real-world accuracy claimed.

## 12. AI fairness & explainability
- **Fairness:** avoid using personal characteristics; this project excludes name/contact/location from scoring.
- **Explainability:** exact vs semantic match types, evidence quotes, JD requirement text, measured score breakdown, measured-vs-LLM provenance, **skill context classification** (demonstrated vs mentioned), **bullet rewrite provenance** (flagged as suggestions requiring human verification).
- **Likely Q:** "How do you avoid bias?" → exclude protected attributes, audit on anonymized data, keep human in the loop; acknowledge limits.

## 13. Experience extraction (section-aware)
- **What:** parse employment dates from experience section only; exclude education/project dates.
- **In this project:** `split_sections()` isolates experience section; `_parse_date_ranges()` merges overlapping ranges; "present" → `date.today().year`.
- **Likely Q:** "Why not whole-resume date parsing?" → education/project dates would inflate experience; section-aware parsing avoids this.

## 14. Batch ranking (deterministic hybrid score)
- **What:** rank multiple resumes against one JD using deterministic hybrid score (TF-IDF + skills + semantic + experience).
- **In this project:** `/api/analyze-batch` computes hybrid score for ranking; Gemini score displayed separately with `score_source` label; errors sink to bottom.
- **Likely Q:** "Why not use Gemini score for ranking?" → Gemini is non-deterministic LLM judgment; hybrid score is measured and reproducible.

---

## Talking points for your application
- Built a **full-stack** system end-to-end (React, FastAPI, SQLAlchemy, Docker).
- Combined **classical NLP** (TF-IDF/cosine) with **pretrained embeddings** and an **LLM API**.
- Added **security** (JWT, bcrypt, rate/cost limits, upload validation) and **MLOps** (reproducible eval, CI).
- Clear about **limitations**: synthetic evaluation, zero-shot models, heuristics not hiring decisions.
- **Methodological rigor:** fixed candidate leakage in evaluation; section-aware experience extraction; field-specific evidence provenance for LLM outputs.

## Questions to ask interviewers
- How is model quality evaluated in production?
- What are the fairness/privacy constraints for candidate data?
- How do you handle LLM cost and latency at scale?