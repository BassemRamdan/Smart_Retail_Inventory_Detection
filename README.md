# Smart Retail Inventory Detection

A shelf-analysis system that **detects visible retail products in shelf photos**, counts visible items, and **flags empty or low-stock shelf areas** against a store-configurable threshold.

> **Important Scope Note:** Counts cover items visible in the uploaded shelf photo only—not back-room or warehouse inventory.

## Project Structure

```text
Smart_Retail_Inventory_Detection/
├── configs/           # Central dataset, training, inference, and MLflow configs
├── data/              # Dataset documentation, metadata/EDA outputs, gitignored raw/processed files
├── notebooks/         # Colab Milestone 1 & training notebooks
├── src/
│   ├── data/          # preprocessing.py (shared), export_sku110k.py, leakage_check.py, eda.py, torch_dataset.py
│   ├── models/        # train_yolo.py, train_faster_rcnn.py, detector.py, counting.py
│   ├── evaluation/    # Held-out test detection metrics, separate counting error, threshold tuning
│   └── mlops/         # MLflow experiment tracking, monitoring, drift checks, review queue
├── api/               # FastAPI REST service (/health, /predict, /feedback, /monitoring, /docs)
├── web/               # Accessible HTML/CSS/JS shelf-analysis overlay interface
├── models/            # Saved model checkpoints (gitignored) & registry.json
├── tests/             # Automated unit, preprocessing parity, counting, API, and scenario tests
└── docs/              # Proposal, Data Report, Evaluation Report, API Guide, MLOps Plan, Final Report
```

## Quickstart

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Milestone 1 — Data Export, EDA, and Leakage Filtering
Run a 1-shard smoke test first, or set `max_shards: null` in `configs/data.yaml` for the full SKU-110K dataset:
```powershell
python -m src.data.run_milestone1 --config configs/data.yaml
```
If you already ran `AI_Platform_Final_Project_Milestone1.ipynb` on Google Colab, place the extracted `report_files.zip` contents under `data/meta/` and `sku110k_ready.zip` under `data/processed/`.

### 3. Milestone 2 — Train & Evaluate Detectors
Train YOLO (recommended after verifying `path:` in `configs/data.yaml` / `data/processed/data.yaml`):
```powershell
python -m src.models.train_yolo --data data/processed/data.yaml --imgsz 960 --max-det 500
```
Or train Faster R-CNN baseline using `ShelfDataset`:
```powershell
python -m src.models.train_faster_rcnn --processed-dir data/processed --imgsz 640
```

### 4. Milestone 3 — Run REST API & Web Interface
```powershell
uvicorn api.main:app --reload --port 8000
```
- Web UI: `http://127.0.0.1:8000/`
- Interactive Swagger / OpenAPI docs: `http://127.0.0.1:8000/docs`

### 5. Run Automated Tests
```powershell
pytest
```
