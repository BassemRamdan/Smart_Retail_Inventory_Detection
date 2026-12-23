# Project Proposal — Smart Retail Inventory Detection

## 1. Problem Definition
Retail store teams need fast shelf audits to spot empty facings and low-stock shelves without manually counting hundreds of tightly packed products. This system accepts shelf photos, detects visible retail products, counts items, and raises alerts when total shelf counts or horizontal shelf zones drop below a store-configured threshold.

## 2. Explicit Scope & Dataset Alignment
- **Visible-Only Scope:** Predictions quantify items visible in the photo only (not warehouse or back-room inventory).
- **Single-Class vs. Category Scope (`SKU-110K`):**
  - `SKU-110K` annotates every product with one generic class (`object`), enabling dense product localization and total/zone counting across crowded supermarket shelves.
  - **Decision (Team to Confirm):**
    - *Option A (Single-Class + Zone/Gap Flagging):* Detect and count all visible products (`object`) and flag overall low-stock counts and empty shelf gaps per zone.
    - *Option B (Two-Stage Category/SKU Expansion):* Pair the SKU-110K detector with a secondary crop classifier trained on a multi-class dataset (such as RPC) for per-category counts.

## 3. Target Architecture & Milestones
1. **Data (`src/data/`):** Reproducible Parquet export, EXIF-aware letterboxing (`preprocessing.py`), quality checks, EDA, and cross-split dHash leakage removal.
2. **Model (`src/models/`, `src/evaluation/`):** Baseline detector + fine-tuned YOLO / Faster R-CNN comparison, confidence/NMS threshold tuning, and separate detection (`mAP`, `P`, `R`) vs. counting (`MAE`, `RMSE`) evaluation on held-out test data.
3. **Deploy (`api/`, `web/`):** FastAPI REST service importing the exact `preprocessing.py` pipeline + web UI overlaying bounding boxes, counts, and low-stock alerts.
4. **MLOps (`src/mlops/`):** MLflow experiment tracking, `models/registry.json` versioning/rollback, runtime telemetry, drift checks, and uncertain-sample review queue.
