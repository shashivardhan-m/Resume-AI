# Final Audit Report — Resume-AI

## Summary

A complete technical audit and improvement was performed across 17 phases. All changes preserve existing functionality, add robustness, and make the system technically credible for graduate school applications and professional portfolios. **No results were fabricated, no training was claimed (only pretrained model integration), and no objective hiring decisions are claimed.**

**Test results: 135 passed, 0 failed** (includes new regression tests for this correction round).

## Files modified (this correction round)

| File | Change |
|------|--------|
| `src/eval/run.py` | Fixed candidate leakage: evaluation now uses held-out test candidates only; generates versioned v2 reports; preserves historical v1 results |
| `backend/hybrid_matcher.py` | Experience extraction: parses dates from experience section only; excludes education/project dates; merges overlapping ranges; dynamic current year; context-aware skill classification with `extract_skills_with_context`, `classify_skill_context`, `get_demonstrated_skills` |
| `backend/gemini_analyzer.py` | Evidence provenance: field-specific source validation (resume-only for candidate fields, JD-only for job requirements); bullet rewrites flagged as unverified suggestions requiring human verification |
| `backend/main.py` | Batch ranking: uses deterministic hybrid score for ranking; Gemini score displayed separately with `score_source` label; added `require_auth` dependency for `/api/gemini/usage` |
| `backend/security.py` | Added `require_auth` dependency for unconditional authentication |
| `tests/test_hybrid_matcher.py` | +9 regression tests: education/project dates not counted, experience section dates counted, internships, overlapping jobs, current jobs, explicit years, missing sections, context classification |
| `tests/test_gemini_analyzer.py` | +1 test: bullet rewrites flagged as suggestions requiring human verification |
| `tests/test_security.py` | 2 tests for `/api/gemini/usage` auth (unauthenticated rejected, authenticated succeeds) |
| `EVALUATION.md` | Updated to document v2 methodology (held-out test only) and distinguish from v1 historical results |
| `EVALUATION_METHODOLOGY.md` | Updated to document v1 vs v2 methodology, candidate leakage correction, per-job metrics |
| `README.md` | Updated API table: `/api/gemini/usage` now requires auth; batch ranking uses hybrid score |
| `SECURITY.md` | Updated: `/api/gemini/usage` requires auth row |
| `docs/ARCHITECTURE.md` | Updated: skill context classification, evidence provenance, batch ranking, experience extraction |
| `docs/INTERVIEW_PREP.md` | Updated: skill context classification, batch ranking methodology |

## Files created (new)

- `AUDIT_BASELINE.md` — Phase 1 baseline audit
- `EVALUATION_METHODOLOGY.md` — Phase 13 evaluation protocol
- `tests/test_extractor.py` — Phase 3 extractor tests
- `FINAL_AUDIT_REPORT.md` — Phase 17 this report

## Files intentionally NOT modified

- `reports/results_table.md` — historical v1 results preserved as-is (candidate leakage documented)
- `notebooks/evaluation.ipynb` — not touched

## Key design guarantees maintained

1. **No arbitrary scaling** — every component is a documented ratio in [0, 1] (reported 0-100)
2. **No LLM opinions in scores** — all hybrid components measured mathematically (TF-IDF cosine, set overlap, embedding cosine)
3. **No training claimed** — only pretrained Sentence-Transformer integration; zero-shot
4. **No fabricated evidence** — Gemini evidence fields validated as verbatim substrings; non-verbatim replaced with placeholder; bullet rewrites flagged as unverified suggestions
5. **No personal characteristics scored** — names, demographics never read or used
6. **Not a real ATS score** — explicitly labelled "job-suitability heuristic" everywhere
7. **No candidate leakage in evaluation** — v2 evaluation uses held-out test candidates only

## Test inventory (135 total)

- `test_extractor.py` — 10: document extraction robustness
- `test_ats_engine.py` — 7: TF-IDF matching
- `test_hybrid_matcher.py` — 37: skill ontology, matching, semantic, experience, weights, sections, context classification
- `test_explainability.py` — evidence, confidence, score breakdown
- `test_gemini_analyzer.py` — 12: demo mode, error handling, evidence validation, no fabrication, rewrite provenance
- `test_api.py` — 5: health, analyze, invalid upload, batch ranking (hybrid score)
- `test_api_history.py` — history roundtrip, validation
- `test_security.py` — 16: auth, rate limiting, secrets, retention purge, gemini usage auth
- `test_report.py` — PDF report generation
- `test_similarity.py` — similarity calculator
- `test_gemini_resilience.py` — malformed JSON, timeouts, rate limits

## Remaining items (out of scope, noted for future)

- Fine-tuned/calibrated domain embedding model (would be separately trained)
- Distributed rate/cost limiting (Redis) for multi-instance
- PostgreSQL + object storage for scale
- Refresh tokens + JWT revocation, MFA
- Human-in-the-loop bias/fairness audits on real anonymized data
