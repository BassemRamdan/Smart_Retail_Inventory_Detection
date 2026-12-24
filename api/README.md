# FastAPI Backend (`api/`)

Modular REST API powering **Retail Vision** inference, shelf-zone analytics, persistent audit history, low-stock alerts, and live MLOps monitoring.

## Architecture

- `main.py` — Application factory (`create_app`), CORS middleware, exception handler registration, router wiring, and static Web UI mounting (`web/`).
- `core/`
  - `config.py` — Loads `.env`, `configs/inference.yaml`, and runtime environment overrides.
  - `exceptions.py` — Typed HTTP exception classes (`400`, `404`, `413`, `415`, `503`) and uniform JSON error responses.
  - `logging.py` — Structured console & rotating log configuration.
- `routes/`
  - `system.py` — `GET /health`, `GET /ready`, `GET /model-info`, `GET /monitoring`.
  - `inference.py` — `POST /predict`, `GET /samples`, `GET /samples/{filename}`.
  - `analytics.py` — `GET /history`, `GET /history/{event_id}`, `GET /history/{event_id}/image`, `GET /alerts`, `POST /feedback`.
- `services/`
  - `history_store.py` — Persisted JSONL inspection history, uploaded shelf image archiving, and derived low-stock alert feed.
  - `model_metadata.py` — Aggregates `models/registry.json`, full-dataset validation/test reports, and Shard-0 baseline metrics for `/model-info`.
- `schemas.py` & `service.py` — Pydantic v2 request/response contracts and stateful `ShelfAnalysisService` orchestrating `src/data/preprocessing.py`, `src/models/detector.py`, `src/models/counting.py`, and `src/mlops/`.
