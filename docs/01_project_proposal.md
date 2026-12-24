# Project Proposal — Smart Retail Inventory Detection

## 1. Problem Definition
Retail store teams need fast shelf audits to spot empty facings and low-stock shelves without manually counting hundreds of tightly packed products. This system accepts shelf photos, detects visible retail products, counts visible items, and raises alerts when total shelf counts or horizontal shelf zones drop below a store-configured threshold.

## 2. Explicit Scope & Dataset Alignment
- **Visible-Only Scope:** Predictions quantify items **visible in the shelf photo only**—not warehouse or back-room inventory.
- **Confirmed Scope Decision (`SKU-110K`, single class `object`):**
  - `SKU-110K` annotates every visible product with one generic class (`object`), enabling dense localization (`up to 533–718 items per photo`) and accurate total/zone occupancy counting across supermarket aisles.
  - **Adopted Scope (Option A — Single-Class + Spatial Zone & Gap Flagging):** Detect and count all visible products (`object`), divide shelves into configurable horizontal zones (`Left`, `Center`, `Right`), flag empty gaps (`>= 20%` zone width), and enforce both store-wide and per-zone low-stock thresholds.
  - **Future Expansion (Option B):** Pair `best.pt` crops with barcode/OCR or a multi-class RPC crop classifier to break counts down by brand/SKU without re-annotating dense bounding boxes.

## 3. System Architecture & Milestones
1. **Milestone 1 · Data (`src/data/`):** Reproducible Hugging Face Parquet streaming export, EXIF-aware letterboxing (`src/data/preprocessing.py`), quality checks, object-size/density EDA, and 256-bit cross-split dHash leakage filtering (`docs/02_data_report.md`).
2. **Milestone 2 · Model (`src/models/`, `src/evaluation/`):** Multi-architecture Shard-0 comparison (`YOLO11n @ 640`, `YOLO11s @ 960`, `Faster R-CNN ResNet50-FPN v2`) followed by full 28-shard `YOLO11s @ 960` training (`conf=0.20, iou=0.40, max_det=718`), validation-only threshold tuning, and locked held-out `test` evaluation reporting detection (`mAP`, `P`, `R`) separately from counting errors (`MAE`, `RMSE`, `MAPE`, density buckets) (`docs/03_evaluation_report.md`).
3. **Milestone 3 · Deploy (`api/`, `web/`):** Modular FastAPI REST service importing `src/data/preprocessing.py` identically + 7-view **Retail Vision** SaaS UI (`Midnight Navy / Electric Cobalt / Warm Tangerine`) with dual-pane bounding-box inspector, zone charts, history, alerts, and monitoring (`docs/04_api_and_user_guide.md`).
4. **Milestone 4 · MLOps (`src/mlops/`):** MLflow experiment tracking (`sqlite:///mlflow.db`), `models/registry.json` versioning/rollback, JSONL runtime latency/confidence telemetry, drift alerts, and uncertain-detection review queue with `/feedback` loop (`docs/05_mlops_plan.md`).
