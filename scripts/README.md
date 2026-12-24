# Execution & Environment Scripts (`scripts/`)

Operational helper scripts for local verification and Windows / Docker launch:

- `verify_environment.py` — Validates required Python libraries, active checkpoint existence/size, `configs/inference.yaml`, and frontend static files.
- `run_backend.py` — Starts the modular FastAPI + Retail Vision Web UI server cleanly from project root (`HOST`/`PORT` configurable via `.env` or CLI flags).
- `start_local.ps1` — One-command Windows PowerShell entrypoint that verifies the environment and starts FastAPI.
