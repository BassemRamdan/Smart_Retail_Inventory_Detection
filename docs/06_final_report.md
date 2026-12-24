# Final Report — Smart Retail Inventory Detection (`Retail Vision`)

## 1. Executive Summary & Scope
**Smart Retail Inventory Detection (`Retail Vision`)** automates supermarket shelf audits from single shelf photographs:
1. Operators upload a shelf photo via the **Retail Vision Web UI** (`http://127.0.0.1:8000/`) or `POST /predict` with configurable **low-stock threshold**, confidence (`0.20`), NMS IoU (`0.40`), `max_det` (`718`), and horizontal shelf zones (`1–10`, default `Left / Center / Right`).
2. [`src/data/preprocessing.py`](../src/data/preprocessing.py) guarantees **train/inference pixel parity** via identical EXIF orientation normalization and `1280×1280` aspect-preserving letterboxing, mapping predictions back to native image coordinates (`boxes_to_original`).
3. [`ShelfDetector`](../src/models/detector.py) runs **Full-Dataset `YOLO11s @ 960px`** (`models/full_dataset/best.pt`, `full_yolo11s_960`), applies NMS deduplication, computes per-zone item counts and `>=20%` wide empty shelf gaps, archives audit history and alerts, and monitors latency/drift.

> **Scope Reminder:** Counts cover **products visible in the uploaded shelf photo only**—not back-room or warehouse inventory—and use a single foreground SKU-110K class (`object`).

---

## 2. Full 28-Shard Data & Leakage Integrity (Milestone 1)
See [`docs/02_data_report.md`](02_data_report.md) and [`data/meta_full/dataset_integrity_report.json`](../data/meta_full/dataset_integrity_report.json):
- **Raw Dataset:** `28` SKU-110K Parquet shards (`benjamintli/sku110k`, `11.44 GB`, `11,743` raw records).
- **Quality & Cleaning:** `5` corrupted source images excluded (`4 train`, `1 test`), `0` missing files, `0` invalid boxes, `3` duplicate boxes removed (`train`), `496` EXIF rotations corrected, `6` cross-split 256-bit dHash leakage pairs (`MAX_DISTANCE = 25`) filtered from `train`/`val` (`5 train`, `1 val`), leaving **held-out `test` untouched**: **`8,210 train` (`1,206,986` boxes) / `587 val` (`90,852` boxes) / `2,935 test` (`431,419` boxes)**.
- **Data-Driven Hyperparameters:** `70–73%` small objects (`<32px` at `640px`) motivated **`imgsz = 960`**; empirical validation peak (`max GT = 718`, `p99 = 412.2`) motivated **`max_det = 718`**, eliminating truncation on all dense validation shelves (`0` truncated vs `2` at `600` and `15` at `300`).

---

## 3. Modeling, Validation Selection & Locked Held-Out Test (Milestone 2)
See [`docs/03_evaluation_report.md`](03_evaluation_report.md) and [`data/meta_full/`](../data/meta_full/):

| Model & Dataset Tier | Eval Split (`Images`) | `(conf, iou, max_det)` | `Precision` | `Recall` | `F1@0.5` | `mAP@0.5` | `mAP@0.5:0.95` | `MAE` | `RMSE` | `MAPE` |
| --- | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Faster R-CNN `ResNet50-FPN v2` (Shard-0) | `test` (`420`) | `(0.15, 0.40, 600)` | `0.7509` | `0.7125` | `0.7312` | `0.6765` | `0.3560` | `21.83` | `37.49` | `14.47%` |
| YOLO11n Baseline (Shard-0) | `test` (`420`) | `(0.25, 0.40, 600)` | `0.8064` | `0.7714` | `0.7885` | `0.7374` | `0.4144` | `17.84` | `31.01` | `11.78%` |
| YOLO11s Rollback (Shard-0 `local_tuned`) | `test` (`420`) | `(0.25, 0.40, 600)` | `0.8524` | `0.8360` | `0.8441` | `0.8098` | `0.4946` | `17.22` | `30.30` | `11.71%` |
| **YOLO11s Full-Dataset (Ep 15 Validation)** | `val` (`587`) | `(0.20, 0.40, 718)` | `0.8784` | `0.8881` | `0.8833` | `0.8651` | `0.5484` | `14.02` | `26.87` | `9.35%` |
| **YOLO11s Full-Dataset (Locked Test)** | **`test` (`2,935`)** | **`(0.20, 0.40, 718)`** | **`0.8739`** | **`0.8945`** | **`0.8841`** | **`0.8726`** | **`0.5528`** | **`13.42`** | **`22.81`** | **`9.98%`** |

---

## 4. Full-Stack Engineering, Live UI & MLOps (Milestones 3 & 4)
See [`docs/04_api_and_user_guide.md`](04_api_and_user_guide.md) and [`docs/architecture_and_flows.md`](architecture_and_flows.md):
- **Modular FastAPI Backend (`api/`):** Split into `core/` (config, logging, typed exceptions), `routes/` (`system`, `inference`, `analytics`), and `services/` (`HistoryStore`, `model_metadata`), validating uploads (`400/413/415/422`), exposing `/ready` (`503` when unloaded) + `/history` + `/alerts` + `/model-info` + `/monitoring` + `/feedback`.
- **Enterprise Retail Vision SaaS UI (`web/`):** Redesigned in Figma & Stitch with the **Three-Color Brand System** (`#172B4D` Midnight Navy, `#4169E1` Electric Cobalt, `#F28C45` Warm Tangerine, `#F8FAFC` light / `#0B1220` dark theme, **Plus Jakarta Sans / Inter / IBM Plex Mono** typography, and interactive SVG charts via `web/js/components/charts.js`) across 7 functional views powered exclusively by real backend data.
- **MLOps Governance:** MLflow tracking (`58fda7da9a0e4d439292d17fcf15af5f`), version registry & rollback (`models/registry.json`: active `full_yolo11s_960`, rollback `local_tuned_yolo11s_960`), drift monitoring (`|z| > 2.0`), and uncertain detection queue (`0.20–0.45`).

![Live Web UI Shelf Inspection Screenshot](figures/ui_live_demo.png)
