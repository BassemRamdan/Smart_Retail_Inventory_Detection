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

## 5. Full-Dataset Experiment Tier (`28 Shards · Google Colab Tesla T4 · Epoch 15/50 Stopped Target`)

> **Strict Separation Notice:** The tables in Sections 1–4 above reflect **Shard-0 RTX 4060** runs only. All Full-Dataset numbers below come from [`notebooks/04_full_dataset_colab.ipynb`](../notebooks/04_full_dataset_colab.ipynb) using `full_yolo11s_960` (`models/full_dataset/best.pt`, trained cleanly to **Epoch 15/50** with MLflow run `58fda7da9a0e4d439292d17fcf15af5f`, raw Epoch 15 `val mAP@0.5 = 0.92215`, `mAP@0.5:0.95 = 0.57985`, `val/total_loss = 2.90756`).

### 5.1 Full-Dataset Validation Optimization & `max_det` Investigation (`587` Clean `val` Images Only)

Using raw candidate collection at `conf=0.05, iou=0.70, cap=2154` (`0` saturated images), [`investigate_max_det`](../src/evaluation/threshold_tuning.py) confirmed why `max_det=600` still truncates extreme full-dataset validation shelves (`max GT = 718`):

| Candidate `max_det` | Truncated Images | `Precision@0.5` | `Recall@0.5` | `F1@0.5` | `mAP@0.5` | Overall `MAE` | Crowded `Recall@0.5` | Crowded `MAE` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `300` | `15` | `0.8812` | `0.8711` | `0.8762` | `0.8493` | `16.30` | `0.7695` | `48.60` |
| `450` | `6` | `0.8790` | `0.8819` | `0.8805` | `0.8593` | `14.91` | `0.8195` | `34.35` |
| `600` | `2` | `0.8786` | `0.8869` | `0.8827` | `0.8640` | `14.16` | `0.8434` | `27.18` |
| **`718` (Selected)** | **`0`** | **`0.8784`** | **`0.8881`** | **`0.8833`** | **`0.8651`** | **`14.02`** | **`0.8494`** | **`25.96`** |
| `800` / `900` | `0` | `0.8784` | `0.8881` | `0.8833` | `0.8651` | `14.02` | `0.8494` | `25.96` |

- **Selected Operating Point (Locked on `val` only):** **`conf = 0.20`**, **`iou = 0.40`**, **`max_det = 718`** (`val_evaluation_summary.json`: `mAP@0.5 = 0.8651`, `mAP@0.5:0.95 = 0.5484`, `MAE = 14.02`, `RMSE = 26.87`, `MAPE = 9.35%`).

### 5.2 One-Shot Locked Held-Out Test Results (`2,935` Images · `431,419` GT Boxes)

Evaluated **strictly once** at locked `(conf=0.20, iou=0.40, max_det=718)` (`raw_saturated_images = 0`, `split_max_gt = 533`):

| Tier Summary | Images | `Precision@0.5` | `Recall@0.5` | `F1@0.5` | `mAP@0.5` | `mAP@0.5:0.95` | Counting `MAE` | `RMSE` | `MAPE (%)` |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Shard-0 Baseline (`local_tuned_yolo11s_960`)** | `420` | `0.8524` | `0.8360` | `0.8441` | `0.8098` | `0.4946` | `17.22` | `30.30` | `11.71%` |
| **Full-Dataset Held-Out Test (`full_yolo11s_960`)** | **`2,935`** | **`0.8739`** | **`0.8945`** | **`0.8841`** | **`0.8726`** | **`0.5528`** | **`13.42`** | **`22.81`** | **`9.98%`** |

- **Held-Out Test Detection by Object Size:**
  - `small (<32px)` (`308,536` GT boxes): `Precision = 0.8505`, `Recall = 0.8715`, `F1 = 0.8608`, `AP@0.5 = 0.8438`
  - `medium (32–96px)` (`122,811` GT boxes): `Precision = 0.9331`, `Recall = 0.9526`, `F1 = 0.9427`, `AP@0.5 = 0.9397`
  - `large (>=96px)` (`72` GT boxes): `Precision = 0.7609`, `Recall = 0.4861`, `F1 = 0.5932`, `AP@0.5 = 0.4648`
- **Crowded vs. Standard Subset (`test`):**
  - `standard (<200)` (`2,686` imgs): `P = 0.8723`, `R = 0.9013`, `mAP@0.5 = 0.8796`, `MAE = 12.49`, `RMSE = 20.98`, `MAPE = 10.05%`
  - `crowded (>=200)` (`249` imgs): `P = 0.8845`, `R = 0.8536`, `mAP@0.5 = 0.8319`, `MAE = 23.35`, `RMSE = 37.24`, `MAPE = 9.25%`
  - `ultra_dense (>=300)` (`30` imgs): `P = 0.8962`, `R = 0.8239`, `mAP@0.5 = 0.8094`, `MAE = 43.20`, `RMSE = 67.08`, `MAPE = 12.25%`, `mean bias = -28.87`

Visual curves & error analysis charts:
- [`docs/figures/full_dataset/training_curves_ep15.png`](figures/full_dataset/training_curves_ep15.png)
- [`docs/figures/full_dataset/full_counting_error_by_density.png`](figures/full_dataset/full_counting_error_by_density.png)
- [`docs/figures/full_dataset/full_worst_counting_cases.png`](figures/full_dataset/full_worst_counting_cases.png)

