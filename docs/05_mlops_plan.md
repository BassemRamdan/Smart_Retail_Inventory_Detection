# MLOps Plan — Versioning, Monitoring, Drift & Rollback (Milestone 4)

## 1. Experiment Tracking & Model Versioning
- **Tool:** MLflow (`configs/mlflow.yaml`, `src/mlops/tracking.py`) logging hyperparameters (`imgsz`, `conf`, `iou`, `max_det`), detection metrics, counting errors, and saved weight artifacts.
- **Registry:** `models/registry.json` tracks `active_version`, `rollback_version`, and all candidate versions with MLflow run IDs.

## 2. Production Monitoring (`src/mlops/monitoring.py`)
Every `/predict` call logs structured JSONL telemetry to `logs/inference_events.jsonl`:
- `latency_ms` (`p50`, `p95`)
- `confidence_stats` (`mean`, `min`, `max`, `uncertain_count`, `uncertain_share`)
- `total_count`, `counts_by_category`, `is_low_stock`, `stock_status`
- `image_stats` (`brightness`, `contrast`, `sharpness`)

## 3. Drift, Store Changes & Review Workflow
- **Image & Confidence Drift (`src/mlops/drift.py`):** Alerts when mean image brightness shifts beyond `|z| > 2.0` or mean confidence drops below threshold.
- **Store Change Log:** Record changes in packaging design, planogram/shelf layout, camera mounting angle, and SKU catalogue updates alongside data snapshots.
- **Human Review Queue (`src/mlops/review_queue.py`):** Automatically queues requests with high uncertain detection share (`>= 30%`) or `empty` shelf status into `logs/review_queue.jsonl` for human verification via `/feedback`.

## 4. Retraining & Rollback Plan
- **Retraining Triggers:**
  1. Live counting `MAE` degrades by `> 15%` relative to test baseline on newly labeled `/feedback` images.
  2. Persistent confidence or brightness drift over consecutive audit batches, or major packaging/camera layout change.
- **Rollback Procedure:** Invoke `rollback_active_version(Path("models/registry.json"))` and point `MODEL_PATH` to the recorded `rollback_version` weights, then re-verify `/health` and `pytest tests/test_api.py`.
