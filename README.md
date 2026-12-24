# Smart Retail Inventory Detection

**Project 3 · Alexandria National University · AI Platforms Projects**

An end-to-end computer vision & MLOps shelf-analysis system that **detects visible retail products in shelf photos**, counts visible items by horizontal zone, and **flags empty or low-stock shelf areas** against a store-configurable threshold.

> **Important Scope Note:** Counts cover **items visible in the uploaded shelf photo only**—not back-room or warehouse inventory. Counts reflect a single class (`object`, SKU-110K).

---

## Key Verified Results (RTX 4060 Held-Out Test Suite · 420 Shelf Images)

| Model (`max_det=600`) | Input Size | Val Opt `(conf, iou)` | `mAP@0.5` | `mAP@0.5:0.95` | `Precision / Recall` | Counting `MAE` | `RMSE` | `MAPE` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Faster R-CNN `ResNet50-FPN v2` | `640` | `(0.15, 0.40)` | `0.6765` | `0.3560` | `0.7509 / 0.7125` | `21.83` | `37.49` | `14.47%` |
| YOLO11n (Baseline) | `640` | `(0.25, 0.40)` | `0.7374` | `0.4144` | `0.8064 / 0.7714` | `17.84` | `31.01` | `11.78%` |
| **YOLO11s (Tuned, Promoted)** | **`960`** | **`(0.25, 0.40)`** | **`0.8098`** | **`0.4946`** | **`0.8524 / 0.8360`** | **`17.22`** | **`30.30`** | **`11.71%`** |

- **Milestone 1 EDA Findings (`data/meta/summary.json`, 1,147 Shard-0 images / 167,899 boxes):** `70.1–73.0%` of objects fall under `32px` at `640×640` (`0.0% >=96px`), and shelf density peaks at `533` items (`718` in full 28-shard `val`), justifying `imgsz=960` and `max_det=600`.
- **Full 28-Shard Colab Scaling:** `notebooks/02_train_and_tune.ipynb` (`8,210 train / 587 val`) reached **`val mAP@0.5 = 0.920` (`mAP@0.5:0.95 = 0.578`) at Epoch 15/50** before free Colab T4 session limits disconnected mid-Epoch 16.
- **Live Web UI (`Retail Vision`):** Built with Stitch design tokens and modern responsive CSS (`@container`, `:has()`, `color-mix()`, `light-dark()`, accessible `<dialog>`), verified live with real YOLO inference (`127.15 ms` warm latency, zero console/layout errors).

![Live Web UI Shelf Inspection Screenshot](docs/figures/ui_live_demo.png)

---

## Project Structure

```text
Smart_Retail_Inventory_Detection/
├── configs/           # Central dataset, training, inference (960px, conf=0.25, iou=0.40), and MLflow configs
├── data/              # Dataset docs, verified Shard-0 EDA figures & evaluation JSONs (raw/processed gitignored)
├── notebooks/         # 01 Milestone 1, 02 Colab Train & Tune, 03 Executed Error Analysis
├── src/
│   ├── data/          # preprocessing.py (shared EXIF + letterbox parity), export, dHash leakage control, EDA
│   ├── models/        # train_yolo.py, train_faster_rcnn.py, detector.py, counting.py (NMS & zone gaps)
│   ├── evaluation/    # run_eval.py, evaluate_detection.py, evaluate_counting.py, threshold_tuning.py
│   └── mlops/         # MLflow tracking, model registry & rollback, monitoring, drift alerts, review queue
├── api/               # FastAPI REST service (/health, /predict, /feedback, /monitoring, /samples, /docs)
├── web/               # Retail Vision HTML/CSS/Canvas interface (light/dark themes, zone bars, feedback loop)
├── models/            # Registry metadata (registry.json); heavy *.pt/*.pth checkpoints gitignored
├── tests/             # pytest suite covering preprocessing, NMS/zones, leakage, MLOps, API, and scenarios
└── docs/              # Reports (01–06), UI screenshots, Canva technical report & presentation PDFs
```

---

## Quickstart

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Milestone 1 — Data Export, EDA & Leakage Control
Run Shard-0 locally (`~1,147` images):
```powershell
python -m src.data.run_milestone1 --train-shards 1 --val-shards 1 --test-shards 1
```
*(For the isolated **Full 28-Shard (`11.44 GB`, `11,743` images)** dataset pipeline, run [`notebooks/04_full_dataset_colab.ipynb`](notebooks/04_full_dataset_colab.ipynb) on Google Colab or use `--config configs/data_full.yaml`.)*

### 3. Milestone 2 — Train, Tune & Evaluate
```powershell
python -m src.models.train_yolo --data data/processed/data.yaml --model yolo11s.pt --imgsz 960 --epochs 25 --batch 4 --max-det 600 --name local_tuned_yolo11s_960
python -m src.models.train_faster_rcnn --processed-dir data/processed --imgsz 640 --epochs 2 --batch-size 4 --name local_faster_rcnn_comparison
python -m src.evaluation.run_eval --model models/best.pt --backend yolo --imgsz 960 --max-det 600 --out data/meta/evaluation_summary.json --version local_tuned_yolo11s_960
```

### 4. Milestone 3 — Run REST API & Web Interface
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- **Web Interface:** `http://127.0.0.1:8000/`
- **Interactive OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### 5. Run Automated Tests
```powershell
pytest -v
```

---

## Full-Dataset Experiment (28 Shards · `11,743` Images)

While all **Shard-0 baseline experiments** above are complete and verified on the local RTX 4060 (`433 / 294 / 420` images), a separate isolated pipeline is implemented for the **complete 28-shard (`11.44 GB`) SKU-110K dataset** without overwriting any Shard-0 artifacts:

- **Notebook:** [`notebooks/04_full_dataset_colab.ipynb`](notebooks/04_full_dataset_colab.ipynb)
- **Configs:** [`configs/data_full.yaml`](configs/data_full.yaml) & [`configs/train_full.yaml`](configs/train_full.yaml)
- **Execution & Recovery Guide:** [`docs/07_full_dataset_colab_guide.md`](docs/07_full_dataset_colab_guide.md)

| Experiment Tier | Dataset Scope (`train / val / test`) | Training / Resume Config | Validation Status | Held-Out Test Status |
| --- | --- | --- | --- | --- |
| **Shard-0 Baseline (RTX 4060)** | `433 / 294 / 420` (`1,147` imgs) | Complete (`local_tuned_yolo11s_960`) | **Complete** (`F1@0.5 = 0.8471`, `MAE = 16.98`) | **Complete** (`mAP@0.5 = 0.8098`, `MAE = 17.22`) |
| **Full-Dataset Run (28 Shards)** | `8,210 / 587 / 2,935` clean (`11,743` raw, `1,729,257` boxes) | **Phase 1 Complete & Cached on Drive (`5.6 GB`, `TRAIN_MAX_DET=900`)**; Training blocked by Colab T4 GPU usage limit (`HTTP 400`) | **Pending Colab GPU Allocation** *(Phases 2–3 ready once GPU unlocks)* | **Pending Colab GPU Allocation** *(strictly locked after validation)* |

### Colab & Model Download Instructions
1. Open [`notebooks/04_full_dataset_colab.ipynb`](notebooks/04_full_dataset_colab.ipynb) in Google Colab with a **T4 / L4 / A100 GPU**, mount Google Drive, and run Cells 1–8 sequentially (see [`docs/07_full_dataset_colab_guide.md`](docs/07_full_dataset_colab_guide.md)).
2. If Colab disconnects, re-run **Cell 1**, **Cell 2** (restores cached shards from Drive), and **Cell 4** with `AUTO_RESUME = True` (resumes cleanly from `weights/last.pt`).
3. Download standalone weights (`Smart_Retail_Inventory_Detection_Full/models/best.pt`) and deliverables (`full_dataset_deliverables.zip`) directly from Google Drive without pushing heavy `.pt` checkpoints to GitHub, then launch FastAPI via `MODEL_PATH=models/full_dataset/best.pt uvicorn api.main:app --port 8000`.
