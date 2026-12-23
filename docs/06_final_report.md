# Final Report — Smart Retail Inventory Detection (Milestone 5)

## 1. Executive Summary & Shelf Audit Workflow
Summarize how store associates capture shelf photos, upload them to the web interface, review overlaid bounding boxes and zone counts, and act on configurable low-stock alerts.

## 2. Data, Preprocessing & Split Integrity
Link `docs/02_data_report.md` and `data/meta/summary.json`.

## 3. Modeling, Counting & Held-Out Evaluation
Link `docs/03_evaluation_report.md` and MLflow experiment records.

## 4. Deployment & Scenario Testing
Link `docs/04_api_and_user_guide.md` and `tests/test_scenarios.py` results (dense shelves, occlusion, rotated phone photos, lighting extremes).

## 5. MLOps & Governance
Link `docs/05_mlops_plan.md`.

## 6. Future Work
- **Barcode & OCR Integration:** Pair detected shelf crops with barcode/label reading for exact SKU identity without manual re-annotation.
- **Video Tracking Across Aisles:** Deduplicate products across multi-frame shelf walkthrough videos using ByteTrack/BoT-SORT.
- **Store-Specific SKU Catalogues:** Fine-tune a lightweight crop embedding matcher so each store can match new SKUs with zero full-detector retraining.
