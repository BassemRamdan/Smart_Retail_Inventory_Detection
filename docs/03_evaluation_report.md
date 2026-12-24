# Evaluation Report (Milestone 2)

> **Scope & Split Provenance:** All numbers below were measured on the **local RTX 4060 Shard-0 SKU-110K evaluation suite** (`433 train / 294 val / 420 held-out test` images, `max_det = 600`), with `(conf, iou)` thresholds tuned strictly on **`val`** (`294` images) and final detection + counting reported separately on the untouched **`test`** split (`420` images). Full 28-shard training (`8,210 train / 587 val`) is running on a Google Colab Tesla T4 GPU in `notebooks/02_train_and_tune.ipynb` (`Epoch 2/50 val mAP@0.5 = 0.876, mAP@0.5:0.95 = 0.531`).

---

## 1. Validation Experiments & Model Selection

| Experiment | Architecture | Input Size | Epochs | Val Opt `(conf, iou)` | Val `F1@0.5` | Val `MAE` | Notes |
| --- | --- | :---: | :---: | :---: | :---: | :---: | --- |
| Baseline (`local_baseline_yolo11n_640`) | YOLO11n | `640` | `15` | `(0.25, 0.40)` | `0.7888` | `19.27` | Raw `val mAP@0.5 = 0.790`, MLflow `b8648bf5...` |
| **Promoted (`local_tuned_yolo11s_960`)** | **YOLO11s** | **`960`** | **`25`** | **`(0.25, 0.40)`** | **`0.8471`** | **`16.98`** | **Raw `val mAP@0.5 = 0.877`, `6.9 ms/img`, MLflow `9f106cfc...`** |
| Two-Stage (`local_faster_rcnn_comparison`) | Faster R-CNN `ResNet50-FPN v2` | `640` | `2` | `(0.15, 0.40)` | `0.7322` | `21.11` | `best_val_loss = 0.8967`, MLflow `2da49b49...` |

**Validation Justification:** Raising resolution from `640` to `960` and moving to `YOLO11s` directly addresses the EDA finding that `70–73%` of shelf items fall under `32px` at `640×640`. `YOLO11s @ 960` beats both `YOLO11n @ 640` (`+5.83` pts val `F1@0.5`) and `Faster R-CNN ResNet50-FPN v2` (`+11.49` pts val `F1@0.5`) while running at `6.9 ms/img` inference on the RTX 4060.

---

## 2. Held-Out Test Set Detection Metrics (`420` Images · `61,461` Ground-Truth Boxes)

| Model | `Precision@0.5` | `Recall@0.5` | `F1@0.5` | `mAP@0.5` | `mAP@0.5:0.95` | `TP` / `FP` / `FN` |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| Faster R-CNN `ResNet50-FPN v2` (`640`) | `0.7509` | `0.7125` | `0.7312` | `0.6765` | `0.3560` | `43,792` / `14,529` / `17,669` |
| YOLO11n Baseline (`640`) | `0.8064` | `0.7714` | `0.7885` | `0.7374` | `0.4144` | `47,413` / `11,385` / `14,048` |
| **YOLO11s Tuned (`960`, Promoted)** | **`0.8524`** | **`0.8360`** | **`0.8441`** | **`0.8098`** | **`0.4946`** | **`51,381` / `8,896` / `10,080`** |

- Upgrading from `YOLO11n @ 640` to `YOLO11s @ 960` rescued **`+3,968`** true product detections while eliminating **`-2,489`** duplicate/false boxes (`+7.24` pts `mAP@0.5`, `+8.02` pts `mAP@0.5:0.95`).

---

## 3. Separate Counting Error Analysis (Held-Out Test Split)

### 3.1 Overall Counting Error Across Models
| Model | `MAE` (items) | `RMSE` (items) | `MAPE (%)` | `Mean Bias (Pred - True)` | Within `±5` Items |
| --- | :---: | :---: | :---: | :---: | :---: |
| Faster R-CNN `ResNet50-FPN v2` (`640`) | `21.83` | `37.49` | `14.47%` | `-7.48` | `27.62%` |
| YOLO11n Baseline (`640`) | `17.84` | `31.01` | `11.78%` | `-6.34` | `30.24%` |
| **YOLO11s Tuned (`960`, Promoted)** | **`17.22`** | **`30.30`** | **`11.71%`** | **`-2.82`** | **`34.05%`** |

### 3.2 Promoted `YOLO11s @ 960` Counting Breakdown by Shelf Density
| Density Group | Test Images | `MAE` | `RMSE` | `MAPE (%)` | `Mean Bias` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0–50` | 1 | `2.00` | `2.00` | `4.76%` | `+2.00` |
| `51–100` | 19 | `24.74` | `33.87` | `31.20%` | `+14.11` |
| `101–150` | 260 | `12.01` | `18.57` | `9.45%` | `+2.17` |
| `151–200` | 109 | `21.38` | `36.65` | `12.37%` | `-9.78` |
| `201–300` | 26 | `39.62` | `60.96` | `16.69%` | `-29.15` |
| `300+` | 5 | `55.80` | `78.94` | `16.24%` | `-39.00` |

> **Density Comparison Highlight:** On the `300+` ultra-crowded shelves (up to `533` items), Faster R-CNN undercounted by `MAE = 210.2`, `YOLO11n @ 640` missed `80.0` items/image, and `YOLO11s @ 960` cut the error to `55.8`.

Charts generated in [`data/meta/figures/model_comparison.png`](../data/meta/figures/model_comparison.png), [`data/meta/figures/counting_error_by_density.png`](../data/meta/figures/counting_error_by_density.png), and [`data/meta/figures/worst_counting_cases.png`](../data/meta/figures/worst_counting_cases.png) (via [`notebooks/03_error_analysis.ipynb`](../notebooks/03_error_analysis.ipynb)).

---

## 4. Error Analysis & Limitations
- **Worst Under-Counting vs. Over-Counting Cases (`YOLO11s @ 960`):**
  - `test_000_00373`: True `258`, Pred `61` (`FN=221`, `FP=24`, error `-197`) — dense tiny stacked/occluded packs.
  - `test_000_00310`: True `184`, Pred `24` (`FN=163`, `FP=3`, error `-160`) and `test_000_00331`: True `196`, Pred `45` (`FN=171`, `FP=20`, error `-151`).
  - `test_000_00252`: True `131`, Pred `261` (`TP=118`, `FP=143`, error `+130`) — background reflections/split-pack textures causing duplicate boxes.
- **Architectural & Dataset Limitations:**
  1. Single-class (`object`) dataset — reports total/zone product counts rather than brand-level SKU counts.
  2. Visible-only counts — back-of-shelf stacked or behind-row items are hidden from single-photo geometry.
  3. Residual negative bias on `300+` item shelves (`-39.0` mean bias) points toward `imgsz=1280` or tiled slicing (SAHI) as a clean future upgrade.

---

## 5. Full-Dataset Experiment Tier (28 Shards · Pending Colab GPU Execution)

> **Strict Separation Notice:** The tables in Sections 1–4 above reflect **Shard-0 RTX 4060** results only. Full-dataset validation and final test metrics will be recorded separately below after executing [`notebooks/04_full_dataset_colab.ipynb`](../notebooks/04_full_dataset_colab.ipynb) on Colab GPU.

| Split Tier | Dataset Coverage | Model & Settings | Validation Loss / mAP / MAE | Held-Out Test Metrics |
| --- | --- | --- | --- | --- |
| **Shard-0 Baseline (Verified)** | `433 / 294 / 420` imgs | `YOLO11s @ 960` (`max_det=600`, `conf=0.25`, `iou=0.40`) | `val F1@0.5 = 0.8471`, `MAE = 16.98` | `mAP@0.5 = 0.8098`, `MAE = 17.22`, `RMSE = 30.30` |
| **Full-Dataset Validation (`val`)** | `587` clean `val` imgs (`588` raw) | `YOLO11s @ 960` (`configs/train_full.yaml`, `TRAIN_MAX_DET=900`, `--val-only --study-max-det`) | *Phase 1 Data Verified & Cached (`max GT=718`, `p99=412.2`); Training/Val Blocked on Colab T4 GPU Usage Limit* | *(Never used for tuning)* |
| **Full-Dataset Final Held-Out Test (`test`)** | `2,935` decoded `test` imgs (`2,936` raw) | Locked `(conf, iou, max_det)` from Validation | — | *Pending one-shot GPU execution after validation locks* |

### Full-Dataset Evaluation Upgrades Implemented (`src/evaluation/`)
1. **Unclipped Raw Collection & `max_det` Investigation:** [`investigate_max_det`](../src/evaluation/threshold_tuning.py) tests candidate `max_det` values derived from empirical `train/val` GT percentiles (`derive_candidate_max_det_values`) and logs truncation rate (`pred == cap`), crowded recall, and MAE before selecting `max_det` on `val` only.
2. **Cached Single-Pass Detection & Stratification:** [`evaluate_detection_dataset`](../src/evaluation/evaluate_detection.py) computes pairwise IoUs once per image across `0.50:0.95` and reports detection by **object size** (`small <32px`, `medium 32–96px`, `large >=96px`) and **crowded shelf subsets** (`>=200`, `>=300`) alongside counting error (`MAE`, `RMSE`, `MAPE`).
