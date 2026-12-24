# MLOps Plan — Versioning, Monitoring, Drift & Rollback (Milestone 4)

## 1. Experiment Tracking & Model Registry
- **Tracking Store:** MLflow (`configs/mlflow.yaml`, `tracking_uri: sqlite:///mlflow.db`, experiment `smart-retail-inventory-detection`, helper `src/mlops/tracking.py`).
- **Model Registry (`models/registry.json`):** Stores immutable version entries with MLflow run IDs, backend metadata, validation/test metrics, and explicit rollback state:

| Registry Role | `version_id` | Backend | Weights Path | MLflow Run ID | Key Logged Metrics |
| --- | --- | --- | --- | --- | --- |
| **Active** | **`full_yolo11s_960`** | `yolo` | `models/full_dataset/best.pt` | `58fda7da9a0e4d439292d17fcf15af5f` | `ep15 val mAP@0.5=0.922`; tuned `val mAP@0.5=0.8651`; **locked `test mAP@0.5=0.8726`, `MAE=13.42`** |
| **Rollback** | `local_tuned_yolo11s_960` | `yolo` | `models\local_tuned_yolo11s_960_best.pt` | `9f106cfcdfc84e92b738f11d38b7ce4d` | Shard-0 `val mAP@0.5=0.877`; Shard-0 `test mAP@0.5=0.8098`, `MAE=17.22` |
| Baseline (Archived) | `local_baseline_yolo11n_640` | `yolo` | `models\local_baseline_yolo11n_640_best.pt` | `b8648bf5218f4b62912663537069efb5` | Shard-0 `val mAP@0.5=0.790`; Shard-0 `test mAP@0.5=0.7374`, `MAE=17.84` |
| Candidate (Eval Only) | `local_faster_rcnn_comparison` | `faster_rcnn` | `models\local_faster_rcnn_comparison_best.pth` | `2da49b49f20a44c0bb6fb190e6a65a56` | Shard-0 `best_val_loss=0.8967`; Shard-0 `test mAP@0.5=0.6765`, `MAE=21.83` |

*(Evaluation passes are also logged to MLflow under `val_<version>` and `eval_<version>` with full JSON artifacts.)*

---

## 2. Production Runtime Monitoring (`src/mlops/monitoring.py`)
Every `/predict` request logs structured JSONL telemetry to `logs/inference_events.jsonl` and archives audit runs + uploaded images via `HistoryStore`:
- `latency_ms` (`latency_p50_ms`, `latency_p95_ms`)
- `confidence_stats` (`mean`, `min`, `max`, `uncertain_count`, `uncertain_share` in `[0.20, 0.45]`)
- `total_count`, `counts_by_category`, `is_low_stock`, `stock_status`
- `image_stats` (`brightness`, `contrast`, `sharpness` measured on 256×256 thumbnails)

Aggregated live telemetry plus delayed counting error (`live_counting_mae` from `POST /feedback`) is exposed via `GET /monitoring` and visualized directly inside the Retail Vision **System Monitoring** view.

---

## 3. Drift Checks, Store Change Governance & Review Queue
- **Image & Confidence Drift (`src/mlops/drift.py`):** Alerts when rolling mean image brightness shifts beyond **`|z| > 2.0`** relative to the configured reference (`baseline_brightness_mean = 128.0`, `baseline_brightness_std = 40.0`) or when rolling mean detection confidence drops below `0.45`.
- **Store Change Log:** Major operational changes — seasonal packaging refreshes, planogram resets, camera angle/mounting changes, or luminaire replacement — should be timestamped alongside calibration shelf photos so accuracy drops can be attributed to covariate shift vs. model regression.
- **Human Review Queue (`src/mlops/review_queue.py`):** Automatically appends uncertain requests (`uncertain_share >= 0.30` in confidence band `[0.20, 0.45]` or `empty` shelf status) to `logs/review_queue.jsonl` for human audit and ground-truth count submission via `POST /feedback`.

---

## 4. Retraining Triggers & Rollback Procedure
- **Retraining Triggers:**
  1. Live auditor counting `MAE` degrades by **`> 15%`** above the held-out baseline (`> ~15.4` items relative to Full-Dataset `MAE = 13.42`) across recent `/feedback` samples.
  2. Sustained confidence or brightness drift alerts over consecutive audit batches, or a major store planogram/packaging change.
- **One-Step Rollback Procedure:**
  1. Swap `active_version` <-> `rollback_version` via `rollback_active_version(Path("models/registry.json"))` (`full_yolo11s_960` <-> `local_tuned_yolo11s_960`, verified in `tests/test_mlops.py`).
  2. Point `configs/inference.yaml` (or env `MODEL_PATH` / `MODEL_VERSION`) to `models/local_tuned_yolo11s_960_best.pt` (or `models/best.pt`) and set `CONF_THRESHOLD=0.25`, `MAX_DET=600` if rolling back to Shard-0 weights.
  3. Restart FastAPI (`python scripts/run_backend.py`) and re-verify `GET /ready` (`model_loaded: true`) and `pytest tests/test_api.py`.
