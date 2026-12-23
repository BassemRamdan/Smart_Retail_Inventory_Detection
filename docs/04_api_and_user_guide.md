# API & User Guide (Milestone 3)

## 1. Local Setup & Launch
```powershell
pip install -r requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- Web Interface: `http://127.0.0.1:8000/`
- Interactive OpenAPI Docs: `http://127.0.0.1:8000/docs`

## 2. Endpoints
- `GET /health` — Reports whether model weights are loaded and active backend/path.
- `POST /predict` — Multipart form upload (`file`, `low_stock_threshold`, `conf_threshold`, `iou_threshold`, `zone_count`). Applies `src/data/preprocessing.py` identically to training and returns bounding boxes in original photo coordinates, counts, zone flags, and low-stock status.
- `POST /feedback` — Submits human-verified true item counts (`event_id`, `predicted_count`, `true_count`) for delayed counting-error tracking.
- `GET /monitoring` — Returns latency percentiles, mean confidence, low-stock rate, live counting MAE, and drift alerts.

## 3. Example Request & Response
See `api/examples/sample_request.py` and `api/examples/sample_response.json`.
