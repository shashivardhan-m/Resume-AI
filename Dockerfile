FROM python:3.11-slim AS backend
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt fastapi uvicorn
COPY . .
CMD ["uvicorn","backend.main:app","--host","0.0.0.0","--port","8000"]
FROM node:20-alpine AS frontend
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend .
RUN npm run build
