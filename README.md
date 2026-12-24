# Smart Retail Inventory Detection (`Retail Vision`)

**Project 3 · Alexandria National University · AI Platforms Projects**

An end-to-end computer vision & MLOps shelf-analysis SaaS application that **detects visible retail products in shelf photos**, counts visible items across configurable horizontal shelf zones (**Left / Center / Right**), flags **low-stock thresholds and `>=20%` wide empty shelf gaps**, persists audit history and alerts, and monitors runtime drift.

> **Important Scope Limitation:** Counts estimate **products visible in the uploaded shelf photo only**—not back-room or warehouse inventory. The underlying SKU-110K dataset provides a single foreground class (`object`), so outputs measure visible item counts and shelf density rather than individual SKU identities.

---

## 1. Key Verified Results (Full 28-Shard Experiment vs. Shard-0 Baselines)

> **Strict Split Separation:** Validation (`587` images) was used exclusively for hyperparameter comparison, `max_det` selection, and `(conf, iou)` tuning. The **Held-Out Test (`2,935` images)** was locked and evaluated **strictly once** at selected thresholds `(conf=0.20, iou=0.40, max_det=718)`. Prior **Shard-0 RTX 4060** runs are reported in a separate baseline tier and never mixed.

### 1.1 Full 28-Shard Experiment (`full_yolo11s_960` · Colab Tesla T4 · Epoch 15/50 Stopped Target)
| Split Tier | Clean Images | Ground-Truth Boxes | Thresholds `(conf, iou, max_det)` | `Precision@0.5` | `Recall@0.5` | `F1@0.5` | `mAP@0.5` | `mAP@0.5:0.95` | Counting `MAE` | `RMSE` | `MAPE` |
| --- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Validation (`val` tuning split)** | `587` | `90,852` | `(0.20, 0.40, 718)` | `0.8784` | `0.8881` | `0.8833` | `0.8651` | `0.5484` | `14.02` | `26.87` | `9.35%` |
| **Full Held-Out Test (One-Shot Locked)** | **`2,935`** | **`431,419`** | **`(0.20, 0.40, 718)`** | **`0.8739`** | **`0.8945`** | **`0.8841`** | **`0.8726`** | **`0.5528`** | **`13.42`** | **`22.81`** | **`9.98%`** |

- **Held-Out Test Breakdown by Size (`431,419` boxes):** `small (<32px)` (`308,536` boxes): `P=0.8505, R=0.8715, AP@0.5=0.8438`; `medium (32–96px)` (`122,811` boxes): `P=0.9331, R=0.9526, AP@0.5=0.9397`; `large (>=96px)` (`72` boxes): `P=0.7609, R=0.4861, AP@0.5=0.4648`.
- **Crowded vs. Standard Shelves (`test`):** Standard `<200` items (`2,686` imgs): `mAP@0.5=0.8796`, `MAE=12.49`; Crowded `>=200` items (`249` imgs): `mAP@0.5=0.8319`, `MAE=23.35`; Ultra-dense `>=300` items (`30` imgs): `mAP@0.5=0.8094`, `MAE=43.20`.

### 1.2 Preserved Shard-0 RTX 4060 Baseline Comparison (`433 / 294 / 420` Split · `max_det=600`)
| Model | Input Size | Val Opt `(conf, iou)` | Test `mAP@0.5` | `mAP@0.5:0.95` | `Precision / Recall` | Counting `MAE` | `RMSE` | `MAPE` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Faster R-CNN `ResNet50-FPN v2` | `640` | `(0.15, 0.40)` | `0.6765` | `0.3560` | `0.7509 / 0.7125` | `21.83` | `37.49` | `14.47%` |
| YOLO11n (Baseline) | `640` | `(0.25, 0.40)` | `0.7374` | `0.4144` | `0.8064 / 0.7714` | `17.84` | `31.01` | `11.78%` |
| YOLO11s (`local_tuned_yolo11s_960`, Rollback) | `960` | `(0.25, 0.40)` | `0.8098` | `0.4946` | `0.8524 / 0.8360` | `17.22` | `30.30` | `11.71%` |

---

## 2. System & Inference Architecture

```mermaid
flowchart LR
    U["Retail Vision Web UI<br/>(7 Views · HTML/CSS/ES Modules)"] -->|HTTP / Multipart| API["FastAPI App (api/main.py)<br/>CORS · Exception Handlers · Routers"]
    API --> SVC["ShelfAnalysisService<br/>(api/service.py)"]
    SVC --> PRE["Shared Preprocessing<br/>(EXIF Transpose + 1280px Letterbox)"]
    PRE --> DET["ShelfDetector<br/>(YOLO11s @ 960px, full_yolo11s_960)"]
    DET --> CNT["Counting & Zone Engine<br/>(NMS + Left/Center/Right + >=20% Gap)"]
    CNT --> LOG["Persistence & MLOps<br/>(JSONL Telemetry, History, Drift, Review Queue)"]
```

See [`docs/architecture_and_flows.md`](docs/architecture_and_flows.md) for detailed **System Architecture**, **Data Pipeline**, **Model Inference Flow**, and **API Flow** diagrams.

![Live Retail Vision Web UI](docs/figures/ui_live_demo.png)

---

## 3. Dataset, Preprocessing & Integrity (`28 Shards · 11.44 GB`)

- **Source:** SKU-110K (`benjamintli/sku110k` Parquet mirrors of `eg4000/SKU110K_CVPR19`, academic/non-commercial license).
- **Pipeline Parity:** [`src/data/preprocessing.py`](src/data/preprocessing.py) runs **identical EXIF orientation normalization and `1280×1280` aspect-preserving letterboxing** in both training export and live inference, mapping boxes cleanly back to native pixel dimensions (`boxes_to_original`).
- **Integrity & Leakage Audit (`data/meta_full/dataset_integrity_report.json`):**
  - `11,743` raw Parquet records (`8,219 train / 588 val / 2,936 test`) -> `11,738` verified readable images (`4` corrupt train + `1` corrupt test excluded, `0` missing images, `0` invalid boxes).
  - `3` exact duplicate raw bounding boxes removed in `train`.
  - `6` near-duplicate pairs detected by 256-bit dHash (`MAX_DISTANCE = 25`): `5` `train` and `1` `val` removed while leaving held-out `test` untouched (`8,210 train / 587 val / 2,935 test` clean images; `1,729,257` verified boxes).

---

## 4. Training, Validation Optimization & Counting Logic

- **Model Choice & Training:** `YOLO11s @ 960px` (`configs/train_full.yaml`, `amp=True`, `batch=8`, `save_period=2`, `TRAIN_MAX_DET=900`, MLflow run `58fda7da9a0e4d439292d17fcf15af5f`) trained cleanly to **Epoch 15/50** on Google Colab T4 (`val mAP@0.5 = 0.92215`, `mAP@0.5:0.95 = 0.57985`, `val/total_loss = 2.90756`), synced to Drive with valid `best.pt` and `last.pt`.
- **Empirical `max_det` Investigation (`val` only):** At optimal `(conf=0.20, iou=0.40)`, `max_det=300` truncated `15` validation images (`MAE=16.30`) and `max_det=600` still truncated `2` dense images (`max GT = 718`). Setting **`max_det=718`** reduced truncation to **`0` images** (`max_pre_cap_pred = 713`, crowded `recall=0.8494`, `MAE=25.96`), matching `800` and `900` with zero waste.
- **Zone Counting & Low-Stock Alerting:** [`src/models/counting.py`](src/models/counting.py) assigns each deduplicated box center across horizontal **Left / Center / Right** (or `1–10` configured) zones, flags per-zone counts below `ceil(low_stock_threshold / zone_count)` (floor `3`), and flags contiguous horizontal empty shelf gaps spanning `>= 20%` of zone width.

---

## 5. Repository Structure

```text
Smart_Retail_Inventory_Detection/
├── README.md
├── LICENSE
├── requirements.txt / pyproject.toml / .env.example
├── configs/                # YAML configs (data, data_full, train, train_full, inference, mlflow)
├── src/
│   ├── data/               # Shared preprocessing (EXIF + letterbox), export, dHash leakage, EDA
│   ├── models/             # YOLO11 & Faster R-CNN trainers, unified ShelfDetector, zone counting
│   ├── evaluation/         # Validation-only max_det/threshold sweep & single-pass test evaluation
│   └── mlops/              # MLflow run logging, model registry/rollback, telemetry, drift, review queue
├── api/                    # Modular FastAPI service (core/, routes/, services/, schemas.py, service.py, main.py)
├── web/                    # Retail Vision ES-module UI (7 views, light-first + dark theme, zoomable canvas)
├── models/                 # registry.json (heavy *.pt/*.pth binaries gitignored; full_dataset/best.pt local)
├── data/                   # README, Shard-0 meta (data/meta/), Full-Dataset meta (data/meta_full/), raw/processed gitignored
├── scripts/                # verify_environment.py, run_backend.py, start_local.ps1
├── deployment/             # Dockerfile & docker-compose.yml
├── notebooks/              # 02_train_and_tune, 03_error_analysis, 04_full_dataset_colab
├── tests/                  # pytest unit, integration, API validation, scenario & checkpoint resume suite
└── docs/                   # Reports (01–07), architecture diagrams, Canva PDFs & evaluation figures
```

---

## 6. Installation, Running Locally (Windows) & Model Weights

### 6.1 Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 6.2 Obtain Checkpoint Weights (`*.pt` Gitignored)
1. Download the full-dataset Epoch 15 checkpoint `best.pt` (`~90.5 MB`) from Google Drive (`Smart_Retail_Inventory_Detection_Full_Outputs/models/best.pt`) and save to **`models/full_dataset/best.pt`**. *(Alternatively, switch `configs/inference.yaml` or `.env` `MODEL_PATH=models/best.pt` to run the Shard-0 checkpoint).*
2. Verify dependencies and weights:
   ```powershell
   python scripts/verify_environment.py
   ```

### 6.3 Start Backend & Retail Vision Web UI (Windows)
```powershell
# Recommended one-command Windows launcher:
powershell -ExecutionPolicy Bypass -File scripts/start_local.ps1

# Or directly via Uvicorn:
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- **Web Interface:** `http://127.0.0.1:8000/`
- **Interactive Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Container Deployment:** `docker compose -f deployment/docker-compose.yml up --build`

### 6.4 Run Automated Tests
```powershell
pytest -v
```

---

## 7. API Endpoints Summary

| Method & Path | Purpose | Validation / Schema |
| --- | --- | --- |
| `GET /health` | Liveness & loaded checkpoint summary | `HealthResponse` |
| `GET /ready` | Readiness probe (`503` if weights missing) | `HealthResponse` |
| `POST /predict` | Shelf detection, zone counts, empty-gap & low-stock alerts | Validates file size (`<=25 MB`), MIME/ext (`JPG/PNG/WEBP`), dimensions (`>=16px`), params (`400/413/415/422`) |
| `GET /history` / `/{id}` / `/{id}/image` | Persisted inspection runs & stored image retrieval | `HistoryListResponse`, `HistoryDetailItem` |
| `GET /alerts` | Low-stock & empty-shelf alerts derived from runs | `AlertsResponse` |
| `POST /feedback` | Auditor ground-truth count logging (`MAE`) | `FeedbackRequest` -> `FeedbackResponse` |
| `GET /model-info` | Active model, registry & separated Val/Test metrics | Reads `models/registry.json`, `data/meta_full/`, `data/meta/` |
| `GET /monitoring` | Latency `p50`/`p95`, drift alerts (`|z|>2.0`), review queue | `MonitoringResponse` |
| `GET /samples` & `GET /samples/{filename}` | Held-out test shelf gallery for one-click demos | Safe path validation |

---

## 8. Limitations & Future Improvements
- **Limitations:** Single foreground class (`object`) cannot distinguish SKU brands; counts reflect visible front-row facings only (occluded depth items cannot be counted); very dense `300+` hanging blister displays still undercount slightly (`MAE = 43.20`, bias `-28.87`).
- **Future Work:** Pair cropped boxes with OCR/barcode SKU classification, evaluate SAHI / `1280px` tiled inference on `300+` shelves, and add aisle video tracking (ByteTrack / BoT-SORT).

## 9. Detailed Reports & Assets
- [Architecture & Data/Inference/API Flow Diagrams](docs/architecture_and_flows.md)
- [Milestone 1 Data Report](docs/02_data_report.md) · [Milestone 2 & Full-Dataset Evaluation Report](docs/03_evaluation_report.md)
- [API & Retail Vision User Guide](docs/04_api_and_user_guide.md) · [MLOps Plan](docs/05_mlops_plan.md) · [Final Report](docs/06_final_report.md) · [Colab Execution Guide](docs/07_full_dataset_colab_guide.md)
- [Canva Technical Report PDF](docs/Smart_Retail_Inventory_Detection_Technical_Report.pdf) · [Canva Presentation PDF](docs/slides/Smart_Retail_Inventory_Detection_Slides.pdf)
