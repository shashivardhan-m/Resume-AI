# Security & Deployment Guide

This document describes the security controls implemented in the AI Resume Analyzer
and the **remaining risks** to address before a public deployment.

## Implemented controls

| # | Requirement | Implementation |
|---|-------------|----------------|
| 1 | Authentication & authorization | JWT bearer auth (`backend/security.py`); `get_current_user` dependency; `AUTH_REQUIRED=true` enforces it. |
| 2 | User-specific history | Every `Analysis`/`JobDescription` row is stamped with `user_id`; all history queries filter on the authenticated user. |
| 3 | Secure password hashing | bcrypt (cost 12) over a SHA-256 pre-hash; constant-time verify; generic auth errors. |
| 4 | Protected history endpoints | `GET/DELETE /api/history[...]` require auth and are user-scoped. |
| 5 | Upload size limits | `MAX_UPLOAD_MB` (default 10) enforced while streaming; 413 on overflow. |
| 6 | File signature & MIME validation | Extension allow-list + magic-byte checks (PDF `%PDF-`, DOCX `PK..`, text no NUL) + declared MIME allow-list. |
| 7 | Malformed / encrypted docs | Encrypted PDFs and parse failures rejected with generic 422; nothing is executed. |
| 8 | API rate limiting | Per-IP fixed-window limiter (`RATE_LIMIT_PER_MINUTE`), 429 on breach. |
| 9 | Gemini cost controls | Global daily cap + per-user hourly cap (`GEMINI_DAILY_CALL_CAP`, `GEMINI_PER_USER_HOUR_CAP`); 429 when exceeded. |
| 10 | Secure CORS | Explicit `CORS_ORIGINS` allow-list, credentials on, restricted methods/headers; `*` rejected in prod. |
| 11 | Env validation | `validate_settings()` fails fast on insecure production config (secret, CORS, demo mode, key, debug). |
| 12 | Secure error messages | Generic client messages; details logged server-side only; no stack traces returned. |
| 13 | DB migrations (Alembic) | `alembic.ini` + `migrations/` with initial revision (`users`, `user_id` columns). |
| 14 | Deletion & retention | `DELETE /api/history/{id}`, `DELETE /api/history`, and `RETENTION_DAYS` purge on startup. |
| 15 | Avoid storing raw resume text | Raw text persisted only when `STORE_RAW_RESUME=true` (default false). |
| 16 | Security headers | `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `X-XSS-Protection: 1; mode=block`, `Referrer-Policy: strict-origin-when-cross-origin`, `Strict-Transport-Security` (prod only). |
| 17 | Sensitive endpoint protection | `/api/gemini/usage` requires valid JWT (via `require_auth`); rejects unauthenticated requests even in dev mode (`AUTH_REQUIRED=false`). |

### Guarantees
- **Cross-user isolation:** records are filtered by `user_id`; other users' records return `404` (no existence leak).
- **No key leakage:** `/api/health` and `/api/gemini/usage` expose booleans/aggregate counts only.
- **No secret logging:** structured logs record metadata (ids, lengths, scores) only.
- **No execution of uploads:** files are parsed in-memory as data.
- **Scoped DB access:** every read/write/delete is constrained to the authenticated user.

## Production configuration (minimum)
```env
ENV=production
DEBUG=false
AUTH_REQUIRED=true
JWT_SECRET=<64+ random bytes>
CORS_ORIGINS=https://app.example.com
ALLOW_DEMO_MODE=false
GEMINI_API_KEY=<key>
STORE_RAW_RESUME=false
RETENTION_DAYS=30
RATE_LIMIT_PER_MINUTE=30
GEMINI_DAILY_CALL_CAP=500
GEMINI_PER_USER_HOUR_CAP=20
DATABASE_URL=postgresql://user:pass@host/db
```

## Database migrations
```bash
alembic upgrade head          # apply migrations
alembic revision -m "change"  # create a new revision
```
`init_db()` still creates tables for local/dev convenience; use Alembic in production.

## Tests
```bash
PYTHONPATH=. python3 -m pytest tests/test_security.py -q
```
Covers: registration/login, hashed passwords, unauthenticated access, cross-user
access denial, invalid/encrypted/binary uploads, rate limiting, raw-content
privacy, secret non-disclosure, and `/api/gemini/usage` authentication.

## Remaining deployment risks
1. **TLS/transport:** terminate HTTPS at a reverse proxy; never expose plain HTTP.
2. **JWT lifecycle:** no refresh tokens or revocation list; a stolen token is valid until expiry. Add short expiry + refresh + revocation (e.g., Redis denylist).
3. **In-memory rate/cost limiters:** not shared across instances; use Redis/edge limits for multi-instance or serverless deployments.
4. **Account enumeration:** registration returns a generic error, but timing/behavior may still leak; add email verification and per-IP auth throttling.
5. **No password reset / email verification / MFA:** add before public sign-ups.
6. **Retention purge runs only at startup:** run it on a schedule (cron/worker) for long-lived processes.
7. **Raw resume storage:** when `STORE_RAW_RESUME=true`, data is stored unencrypted at rest; enable DB/object encryption and strict access controls.
8. **LLM data handling:** resume text is sent to Google Gemini; confirm data-processing terms and avoid submitting special-category data.
9. **Prompt injection:** mitigated by ignoring injected instructions, but LLM output remains untrusted; keep human review.
10. **Dependency & container scanning:** add `pip-audit`/Dependabot/Trivy to CI; pin and patch base images.
11. **DoS surface:** large batches and expensive parsing are bounded, but add request timeouts and per-IP concurrency limits at the proxy.
12. **CORS + credentials:** keep `CORS_ORIGINS` exact; do not use `*` with credentials.
13. **Secrets management:** use a secret manager (not `.env`) in production; rotate `JWT_SECRET` and API keys.
14. **Backups & monitoring:** enable DB backups, audit logs, and alerting on 401/429/5xx spikes.
15. **CSRF/XSS:** the API is token-based (no cookies), reducing CSRF risk; keep React output escaping and a strict CSP.