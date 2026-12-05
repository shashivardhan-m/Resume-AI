# Deployment Guide

The stack runs as two containers: a **backend** (FastAPI, non-root) and a
**frontend** (built with Node, served by a non-root production nginx that also
reverse-proxies `/api` to the backend). SQLite is persisted in a named volume.

## Quick start (local / demo)
```bash
cp .env.example .env          # or create a minimal .env (see below)
docker compose up --build -d
curl http://localhost:8000/api/health
open http://localhost:8080
```
A minimal `.env` for a local demo:
```env
ENV=development
AUTH_REQUIRED=false
ALLOW_DEMO_MODE=true
GEMINI_API_KEY=
CORS_ORIGINS=http://localhost:8080
```

## Production
1. Copy `.env.production.example` to `.env` and fill in real secrets
   (`JWT_SECRET`, `GEMINI_API_KEY`, `CORS_ORIGINS`, DB URL).
2. `docker compose up --build -d`.
3. Put the stack behind a TLS-terminating reverse proxy/load balancer.
4. Run migrations once: `docker compose exec backend alembic upgrade head`.

The backend refuses to start in `ENV=production` unless `AUTH_REQUIRED=true`,
`ALLOW_DEMO_MODE=false`, a real `GEMINI_API_KEY`, a strong `JWT_SECRET`, and an
explicit (non-`*`) `CORS_ORIGINS` are set.

## Images
- `backend.Dockerfile` — multi-stage (venv builder → slim runtime), non-root
  user `appuser` (uid 10001), health check on `/api/health`.
- `frontend/Dockerfile` — multi-stage (Node build → `nginx-unprivileged`),
  serves static assets and proxies `/api/` to `backend:8000`, SPA fallback.

## Configuration
- **API URL:** the frontend calls same-origin `/api` by default; nginx proxies it
  to the backend. Override at build time with `VITE_API_URL` if hosting the
  frontend separately.
- **Database:** `DATABASE_URL=sqlite:////app/data/resume_ai.db` on the `db_data`
  volume. For multi-instance/HA, switch to PostgreSQL.
- **Secrets:** `.env` is excluded from images via `.dockerignore` and is only
  injected at runtime. No secrets are baked into layers.

## Health checks
- Backend: `GET /api/health` (used by Docker healthcheck and compose `depends_on`).
- Frontend: `GET /` via `wget`.

## Verify
```bash
docker compose ps                 # both should be "healthy"
curl -fsS http://localhost:8000/api/health
curl -fsSI http://localhost:8080/ | head -n1
```

## Notes / limitations
- The default image installs a **slim** dependency set (`requirements-slim.txt`)
  and runs without `sentence-transformers`/torch; semantic similarity is then
  reported as "Not available" (graceful fallback). For full semantic matching,
  build the backend with the full `requirements.txt` (large, pulls torch/CUDA).
- SQLite + a single backend replica is fine for demos; use PostgreSQL and a
  shared volume/object store for scale.
- `ALLOW_DEMO_MODE=false` and a valid `GEMINI_API_KEY` are mandatory in production.