# Data Report — SKU-110K Exploration, Quality & Leakage Control

Observed metrics in Sections 1–5 come from the reproducible Milestone 1 Shard-0 export (`python -m src.data.run_milestone1 --train-shards 1 --val-shards 1 --test-shards 1`, `data/meta/summary.json`, `1,147` images / `167,899` bounding boxes), while Section 6 reports the complete **28-shard (`11.44 GB`, `11,732` clean images)** execution from [`notebooks/04_full_dataset_colab.ipynb`](../notebooks/04_full_dataset_colab.ipynb).

---

## 1. Dataset Source & License Notes
- **Original Source:** SKU-110K — Goldman et al., *"Precise Detection in Densely Packed Scenes"*, CVPR 2019 ([`eg4000/SKU110K_CVPR19`](https://github.com/eg4000/SKU110K_CVPR19)).
- **Source Mirror Used:** Hugging Face [`benjamintli/sku110k`](https://huggingface.co/datasets/benjamintli/sku110k) (streaming Parquet shards).
- **License & Permitted Usage:** Released strictly for **academic, research, and non-commercial purposes** by the original authors (Trax Retail / Bar-Ilan University). `benjamintli/sku110k` inherits those non-commercial/academic terms. Commercial usage requires explicit authorization from the dataset authors.

---

## 2. Class Mapping & Scope
See [`data/README.md`](../data/README.md) and [`data/meta/class_mapping.csv`](../data/meta/class_mapping.csv):

| Dataset Label | Meaning | YOLO Class ID | Faster R-CNN Class ID |
| --- | --- | --- | --- |
| `object` | Any visible product on the shelf | `0` | `1` (`0` = background) |

> **Scope Boundary:** Counts reflect **visible items in the uploaded shelf photo only** (not back-room or warehouse inventory). Multi-SKU classification is future work (requires crop-level barcode/OCR or a multi-class dataset such as RPC).

---

## 3. Preprocessing Pipeline (Training = Inference Parity)
Implemented identically in [`src/data/preprocessing.py`](../src/data/preprocessing.py) and tested in `tests/test_preprocessing.py`:
1. **EXIF orientation normalization (`ImageOps.exif_transpose`):** Rotates smartphone/camera photos upright (`62` rotated photos corrected in Shard 0 alone) before box coordinate processing.
2. **Aspect-ratio-preserving `letterbox`:** Pads onto a `(114, 114, 114)` square canvas at `EXPORT_SIZE = 1280`, then scales to detector resolution (`640` or `960`).
3. **Box clamping & `MIN_SIDE = 2` filtering:** Clips boxes extending outside image bounds (`565` boxes adjusted across Shard 0) and discards degenerate slivers.
4. **Exact inverse coordinate mapping (`boxes_to_original`):** Maps detector predictions cleanly back to original uploaded pixel dimensions for overlay rendering and zone counting.

---

## 4. Data Quality & EDA Findings (Shard 0 · 1,147 Images · 167,899 Boxes)

### 4.1 Quality Verification
| Split | Images | Boxes Before | Boxes After | Repeated Boxes | Outside Bounds Fixed | EXIF Rotated | Empty Images | Damaged Images |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 433 | 62,387 | 62,387 | 0 | 239 | 21 | 0 | 0 |
| `val` | 294 | 44,051 | 44,051 | 0 | 136 | 16 | 0 | 0 |
| `test` | 420 | 61,461 | 61,461 | 0 | 190 | 25 | 0 | 0 |

### 4.2 Object Size Distribution ([`object_size_distribution.png`](../data/meta/figures/object_size_distribution.png))
Measured after scaling to the baseline `640×640` canvas:
| Split | Small `<32px` (%) | Medium `32–96px` (%) | Large `>=96px` (%) | Median Side (px) | Overlapped `>20%` IoU (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `train` | 70.1% | 29.9% | 0.0% | 27.1 px | 0.0% |
| `val` | 73.0% | 27.0% | 0.0% | 26.0 px | 0.0% |
| `test` | 71.1% | 28.9% | 0.0% | 26.3 px | 0.0% |

**Architectural Takeaway:** Over **70%** of products shrink below `32×32 px` at `640×640` and **0.0%** reach `96 px`. Upgrading detector input resolution from `640` to **`960×960`** directly targets these tiny densely packed SKUs.

### 4.3 Shelf Density & Imbalance ([`shelf_density.png`](../data/meta/figures/shelf_density.png))
- Mean visible items per photo: `144.1` (`train`), `149.8` (`val`), `146.3` (`test`).
- Maximum visible items in one Shard-0 image: **`501`** (`train`), **`466`** (`val`), **`533`** (`test`) — and **`718`** in the full 28-shard `val` split observed in Colab.
- Standard detector defaults (`max_det=300` in YOLO, `100` in Faster R-CNN) silently truncate crowded shelves; we set **`max_det = 600`** (`box_detections_per_img = 600`).

| Density Bucket | Train (%) | Val (%) | Test (%) |
| --- | ---: | ---: | ---: |
| `0–50` | 0.7% | 0.3% | 0.2% |
| `51–100` | 4.6% | 2.7% | 4.5% |
| `101–150` | 64.0% | 61.6% | 61.9% |
| `151–200` | 23.8% | 26.2% | 26.0% |
| `201–300` | 6.2% | 8.2% | 6.2% |
| `300+` | 0.7% | 1.0% | 1.2% |

### 4.4 Brightness & Original Photo Resolutions ([`occlusion_and_lighting.png`](../data/meta/figures/occlusion_and_lighting.png), [`camera_angles.png`](../data/meta/figures/camera_angles.png))
- Grayscale brightness (0–255 scale): `train` mean `116.1` (`43.3–157.3`), `val` mean `118.3` (`46.9–162.9`), `test` mean `118.3` (`80.1–173.5`).
- Top original camera portrait resolutions: `2448×3264` (`478` images), `1920×2560` (`236` images), `2336×4160` (`89` images), `2340×4160` (`75` images), plus landscape shots (`3264×2448`, `2560×1920`). Visual inspection grids are saved in `data/meta/figures/camera_angles.png` and `data/meta/figures/extreme_cases.png`.

---

## 5. Split Justification & Leakage Mitigation
- Official Hugging Face `train / val / test` partitions are respected, keeping **`test` strictly held out** for final reporting.
- [`src/data/leakage_check.py`](../src/data/leakage_check.py) computes a **256-bit difference hash (dHash)** for every image (`MAX_DISTANCE = 25`): near-duplicate views matching `test` are removed from `val`/`train`, and views matching `val` are removed from `train`.

| Split | Exported Images | Retained Images | Removed for Leakage | Share of Used (%) |
| --- | ---: | ---: | ---: | ---: |
| `train` | 433 | 433 | 0 | 37.8% |
| `val` | 294 | 294 | 0 | 25.6% |
| `test` | 420 | 420 | 0 | 36.6% |

- `near_duplicate_pairs.csv` confirms **`0`** cross-split pairs within Hamming distance `<= 25` on the Shard-0 export.

---

## 6. Full-Dataset Pipeline (28 Shards · `11.44 GB` · Isolated Architecture)
Live inspection of Hugging Face `benjamintli/sku110k` confirms **28 Parquet shards** (`11,743` total images):
- `train`: `19` shards (`8,194.7 MB`, `8,219` raw images)
- `validation` (`val`): `2` shards (`592.9 MB`, `588` raw images)
- `test`: `7` shards (`2,922.9 MB`, `2,936` raw images)

Improvements added in [`src/data/export_sku110k.py`](../src/data/export_sku110k.py), [`src/data/leakage_check.py`](../src/data/leakage_check.py), and [`src/data/eda.py`](../src/data/eda.py) for full-scale execution in [`notebooks/04_full_dataset_colab.ipynb`](../notebooks/04_full_dataset_colab.ipynb) (`configs/data_full.yaml`):
1. **Strict Shard CSV/NPY Filtering:** Uses regex matching `^(train|val|test)_\d+\.(csv|npy)$` so `class_mapping.csv` and `near_duplicate_pairs.csv` never contaminate quality checks.
2. **Exact Bounding-Box Deduplication:** Removes identical duplicate raw `(x, y, w, h)` boxes and post-letterbox YOLO duplicates deterministically while logging `duplicate_boxes` vs `duplicate_boxes_removed`.
3. **Disk-Verified Integrity & Object-Count Quantiles:** Outputs `dataset_integrity_report.json` with `parquet_records`, `damaged_images`, `missing_images`, `invalid_annotations`, `verified_images`, `verified_annotations`, cross-split leakage counts (`annotations_used`), and per-split `min / median / mean / p95 / p99 / max` GT object-count statistics to empirically inform `max_det` before training.

### 6.1 Executed Full-Dataset Verification Results (Colab Phase 1 Complete)
Executed end-to-end across all **28 Hugging Face shards** (`commit c1a338d`) with **28/28 `.tar` shard archives (`5.6 GB`)** and all reports/plots cached to Google Drive (`Smart_Retail_Inventory_Detection_Full/meta/`):

| Split | Parquet Records | Damaged | Verified Images | Verified Annotations | Duplicate Boxes Removed | Removed for Leakage | Clean `used` Images | Clean `annotations_used` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | 8,219 | 4 | 8,215 | 1,207,812 | 3 | 5 | **8,210** | **1,206,986** |
| `val` | 588 | 0 | 588 | 90,968 | 0 | 1 | **587** | **90,852** |
| `test` | 2,936 | 1 | 2,935 | 431,419 | 0 | 0 | **2,935** | **431,419** |
| **Total** | **11,743** | **5** | **11,738** | **1,730,199** | **3** | **6** | **11,732** | **1,729,257** |

- **Disk Consistency, Damaged Records & Leakage Audit:**
  - Verified directly by restoring all 28 Drive `.tar` archives cleanly (`MATCHES_PERSISTED_QUALITY = True`): `missing_images = 0` and `invalid_annotations = 0` across all restored splits (`8,215 train / 588 val / 2,935 test` verified images; `1,207,812 / 90,968 / 431,419` verified annotations).
  - **5 source records failed image decoding during Parquet export** (`error != ""`) and were automatically excluded from disk export, label generation, and all split files (`0` occurrences on disk or in `train.txt` / `val.txt` / `test.txt`):
    - **`test` (`1` damaged record):** `test_004_00251` — `"image file is truncated (14 bytes not processed)"` (`2,936` raw Parquet records → `2,935` verified held-out test images).
    - **`train` (`4` damaged records):** `train_008_00113` (`"image file is truncated (23 bytes not processed)"`), `train_012_00155` (`"broken data stream when reading image file"`), `train_018_00302` (`"image file is truncated (3 bytes not processed)"`), and `train_018_00349` (`"image file is truncated (10 bytes not processed)"`).
  - **Cross-Split Leakage Check (`256-bit dHash`, `MAX_DISTANCE = 25`):** Identified `6` cross-split pairs (`train` vs `test`: `4`, `train` vs `val`: `1`, `val` vs `test`: `1`); removed `5` images from `train` and `1` from `val`, leaving all `2,935` verified `test` images untouched (`70.0% / 5.0% / 25.0%` used share). Re-running `find_near_duplicate_pairs` after cleanup confirmed **`0` remaining leakage pairs**, **`0` cross-split filename overlaps**, and `100%` valid label linkage for `8,210 train / 587 val / 2,935 test` entries.
- **GT Object Counts Per Image (`object_count_distribution`):**
  - `train`: min `1`, median `138.0`, mean `147.0`, p95 `223.3`, p99 `301.7`, max **`576`** (`gt_over_300: 83`, `gt_over_500: 6`).
  - `val`: min `40`, median `139.0`, mean `154.7`, p95 `231.3`, p99 `412.2`, max **`718`** (`gt_over_300: 15`, `gt_over_500: 4`, `gt_over_600: 1`, `gt_over_700: 1`).
  - `test`: min `20`, median `137.0`, mean `147.0`, p95 `220.3`, p99 `300.6`, max **`533`** (`gt_over_300: 30`, `gt_over_500: 1`).
  - Derived training validation ceiling from `train`/`val` only: **`TRAIN_MAX_DET = 900`**.
- **Object Size Distribution (scaled to `640×640`):** `71.0% / 74.1% / 71.5%` small (`<32px`), `29.0% / 25.9% / 28.5%` medium (`32–96px`), and `0.0%` large (`>=96px`) across `train / val / test` (median side `26.6 / 25.7 / 26.5 px`), confirming dense small-object dominance across the complete dataset.
