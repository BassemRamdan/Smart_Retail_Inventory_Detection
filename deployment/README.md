# Deployment Assets (`deployment/`)

Container packaging for running the **FastAPI REST API** and **Retail Vision Web UI**:

- `Dockerfile` — Python 3.11-slim image bundling `src/`, `api/`, `web/`, `configs/`, and `scripts/` with `/health` check.
- `docker-compose.yml` — Exposes port `8000`, loads `.env` / `.env.example`, and mounts `models/`, `data/`, and `logs/` volumes.

Run locally with:
```powershell
docker compose -f deployment/docker-compose.yml up --build
```
