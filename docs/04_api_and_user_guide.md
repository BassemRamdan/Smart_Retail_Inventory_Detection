# API & Retail Vision User Guide

## 1. Local Setup & Launch (Windows / Docker)
```powershell
pip install -r requirements.txt
python scripts/verify_environment.py
powershell -ExecutionPolicy Bypass -File scripts/start_local.ps1
```
Or launch Uvicorn directly:
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- **Retail Vision Web Interface:** `http://127.0.0.1:8000/`
- **Interactive Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Containerized Deployment:** `docker compose -f deployment/docker-compose.yml up --build`

Runtime inference defaults live in [`configs/inference.yaml`](../configs/inference.yaml) (`full_yolo11s_960` at `models/full_dataset/best.pt`, `image_size: 960`, `conf_threshold: 0.20`, `iou_threshold: 0.40`, `max_det: 718`) and accept `.env` / environment overrides (`MODEL_PATH`, `MODEL_VERSION`, `CONF_THRESHOLD`, `IOU_THRESHOLD`, `MAX_DET`, `LOW_STOCK_THRESHOLD`, `MAX_UPLOAD_MB`, `CORS_ALLOW_ORIGINS`).

![Live Web UI Shelf Inspection Screenshot](figures/ui_live_demo.png)

---

## 2. REST API Endpoints & Error Handling

| Method & Path | Purpose | Key Parameters / Schema |
| --- | --- | --- |
| `GET /health` | Liveness status, loaded weights path, device, active version | `HealthResponse` |
| `GET /ready` | Readiness gate (`503` if model failed to load) | `HealthResponse` |
| `POST /predict` | EXIF normalization, `1280px` letterbox, YOLO detection, NMS, zone gaps, history persistence & telemetry | Multipart form: `file`, `low_stock_threshold`, `conf_threshold`, `iou_threshold`, `max_det`, `zone_count` |
| `GET /history` | Lists persisted analysis runs (newest first, `limit` `1..200`) | `HistoryListResponse` |
| `GET /history/{event_id}` | Full saved prediction payload for an earlier shelf audit | `HistoryDetailItem` (`404` if missing) |
| `GET /history/{event_id}/image` | Serves the archived uploaded shelf image for visual inspection | Image binary (`404` if missing) |
| `GET /alerts` | Returns derived low-stock and empty-gap shelf zone alerts | `AlertsResponse` |
| `POST /feedback` | Logs auditor ground-truth count vs. predicted count (`MAE`) | `FeedbackRequest` -> `FeedbackResponse` |
| `GET /model-info` | Active model architecture, registry versions, and separated Validation vs. Test metrics | JSON report payload |
| `GET /monitoring` | Runtime request count, `p50`/`p95` latency, confidence drift (`|z|>2.0`), review queue | `MonitoringResponse` |
| `GET /samples` & `/samples/{filename}` | Lists & serves held-out test shelf images for quick Web UI testing | Validated safe file lookup |

**Uniform Validation & Domain Error Envelope:**
All invalid requests return JSON `{"detail": "...", "error_code": "..."}` (`400 empty_upload`, `400 invalid_image`, `404 not_found`, `413 payload_too_large`, `415 unsupported_media_type`, `422 validation_error`, `503 model_not_ready`).

---

## 3. CLI Example Request
```powershell
python api/examples/sample_request.py data/processed/images/test/test_000_00000.jpg --threshold 10
```
See [`api/examples/sample_response.json`](../api/examples/sample_response.json) for the JSON output structure.

---

## 4. Retail Vision Web Interface (`web/`)
Built with the Figma & Stitch **Three-Color Brand System** (`#172B4D` Midnight Navy rail, `#4169E1` Electric Cobalt primary actions, `#F28C45` Warm Tangerine accents, `#F8FAFC` light / `#0B1220` dark surfaces, **Plus Jakarta Sans / Inter / IBM Plex Mono** typography, Lucide inline SVG icons, and interactive SVG charts via `charts.js`) across **7 dedicated views**:
1. **Overview:** Operational KPI summary from live API history, latest audit snapshot, active model card, and recent prediction activity table.
2. **Image Analysis:** Drag-and-drop or sample gallery, configurable `conf`/`iou`/`max_det`/`low_stock`/`zone_count`, side-by-side Original vs. Annotated canvas, zoom controls (`100%/125%/150%/200%`), toggleable boxes/scores/zones, PNG export download, and auditor count feedback.
3. **Shelf Zone Analysis:** Detailed Left / Center / Right visible product counts, per-zone configured threshold, stock badge, and contiguous empty-gap indicators (with explicit visible-items-only reminder).
4. **Low-Stock Alerts:** Live zone alert feed showing severity, detected vs. target count, timestamp, image link, and direct inspection workflow.
5. **Analysis History:** Persisted audit log across sessions with one-click **Inspect** reload back into Image Analysis.
6. **Model Information:** Architecture, weights path/size, registry active/rollback versions, and strictly separated Full-Dataset Validation (`587`), Full-Dataset Held-Out Test (`2,935`), and Shard-0 Baseline (`420`) tables.
7. **System Monitoring:** Live API health/readiness, latency percentiles, drift status indicators, uncertain confidence review queue (`0.20–0.45`), and auditor feedback log.

---

## 5. Automated Tests (`tests/`)
```powershell
pytest -v
```
Validates preprocessing train/inference parity, EXIF rotation, NMS & zone gap counting, multi-shard data integrity, interrupt/resume training recovery, MLOps tracking/rollback, FastAPI error validation (`400`/`404`/`413`/`415`/`422`/`503`), persisted history/alerts round-trips, and live Full-Dataset `best.pt` inference.
