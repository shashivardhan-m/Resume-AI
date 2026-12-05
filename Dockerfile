# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# Backend image (final stage): FastAPI + ATS engine + optional Gemini.
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS backend
WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# Ensure the SQLite directory exists for a persisted volume mount.
RUN mkdir -p /app/data
EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------------------
# Frontend build stage (consumed by frontend/Dockerfile, not the final image).
# ---------------------------------------------------------------------------
FROM node:20-alpine AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN (npm ci || npm install)
COPY frontend .
RUN npm run build