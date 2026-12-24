# API & User Guide (Milestone 3)

## 1. Local Setup & Launch
```powershell
pip install -r requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- **Web Interface:** `http://127.0.0.1:8000/`
- **Interactive Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

Runtime configuration is controlled via [`configs/inference.yaml`](../configs/inference.yaml) (currently configured for promoted `local_tuned_yolo11s_960` weights at `models/best.pt`, `image_size: 960`, `conf_threshold: 0.25`, `iou_threshold: 0.40`, `max_det: 600`) and optional environment overrides (`DETECTOR_BACKEND`, `MODEL_PATH`, `IMAGE_SIZE`, `CONF_THRESHOLD`, `IOU_THRESHOLD`, `MAX_DET`, `LOW_STOCK_THRESHOLD`).

![Live Web UI Shelf Inspection Screenshot](figures/ui_live_demo.png)

---

## 2. REST API Endpoints

| Method & Path | Purpose | Key Parameters / Payload |
| --- | --- | --- |
| `GET /health` | Reports model load state, active backend, and weight path. | — |
| `POST /predict` | Runs EXIF normalization, letterboxing (`preprocessing.py`), detection, NMS deduplication, zone gap analysis, and MLOps logging. | Multipart form: `file`, `low_stock_threshold`, `conf_threshold`, `iou_threshold`, `zone_count` |
| `POST /feedback` | Records auditor-verified visible item counts to track live counting `MAE`. | JSON: `event_id`, `predicted_count`, `true_count`, `notes` |
| `GET /monitoring` | Returns total requests, `p50`/`p95` latency, mean confidence, low-stock rate, live counting `MAE`, and drift alerts. | — |
| `GET /samples` | Lists up to 6 held-out `test` shelf images for one-click Web UI testing. | — |
| `GET /samples/{filename}` | Serves a validated local held-out shelf photo from `data/processed/images/test/`. | `filename` |

---

## 3. CLI Example Request & Verified Response
Send any shelf photo cleanly from the terminal using [`api/examples/sample_request.py`](../api/examples/sample_request.py):
```powershell
python api/examples/sample_request.py data/processed/images/test/test_000_00000.jpg --threshold 10
```
For the held-out photo `test_000_00000.jpg` (`1280×1280 px`), the live FastAPI + Web UI returned:
- `model_version`: `local_tuned_yolo11s_960`
- `total_count`: `155` visible items (`Left: 43`, `Center: 74`, `Right: 38`, `mean confidence: 72.7%`, `latency: 127.15 ms` warm)
- Re-running the same photo with `low_stock_threshold = 500` flagged overall status **`LOW`** and flagged all 3 zones (`Left`, `Center`, `Right`) against the scaled per-zone minimum (`167`).

See [`api/examples/sample_response.json`](../api/examples/sample_response.json) for the full JSON response contract.

---

## 4. Web Interface Guide (`web/`)
Built on the Stitch `Retail Vision` token palette and modern responsive CSS (`@container` queries, `:has()`, `color-mix()`, `light-dark()`, accessible `<dialog>`):
1. **Upload or Select Sample:** Drag/drop a shelf photo or click **Sample 1–6** (`Quick Held-Out Test Samples`) for instant canvas preview.
2. **Tune Store Rules:** Configure `Low-stock threshold`, `Confidence threshold`, `NMS IoU threshold`, and `Shelf zones` (`2`–`5` columns).
3. **Inspect Overlays:** Toggle **Boxes**, **Scores**, and **Zone Lines** live on the canvas; inspect the **Shelf Zone Breakdown** table and **Empty-Space Distribution** horizontal bars (`>= 20%` width gap flags).
4. **Close the Audit Loop:** Enter verified counts in **Auditor Count Feedback** (`POST /feedback`), open **Monitoring** (`GET /monitoring`) for telemetry/drift status, or switch **Theme: Auto / Light / Dark**.

---

## 5. Automated & Scenario Testing (`tests/`)
Run the full automated suite with:
```powershell
pytest -v
```
Covers preprocessing train/inference pixel parity and EXIF rotation (`tests/test_preprocessing.py`), NMS deduplication, zone empty-gap logic, evaluation metrics, dHash leakage checks (`tests/test_counting.py`), MLOps MLflow + rollback (`tests/test_mlops.py`), FastAPI endpoints + missing-model `503` handling (`tests/test_api.py`), and dense-shelf (`350` items without `300`-box truncation), extreme-lighting drift, and `ShelfDataset` Loader scenarios (`tests/test_scenarios.py`).
