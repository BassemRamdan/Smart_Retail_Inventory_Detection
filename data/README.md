# Dataset Documentation & Data Dictionary

## 1. Source & Provenance
- **Primary Dataset:** SKU-110K (Goldman et al., *"Precise Detection in Densely Packed Scenes"*, CVPR 2019, `eg4000/SKU110K_CVPR19`).
- **Distribution Used:** Hugging Face dataset [`benjamintli/sku110k`](https://huggingface.co/datasets/benjamintli/sku110k) (Parquet shards for `train`, `val`, `test`).
- **License & Usage Terms:**
  - The original SKU-110K dataset from `eg4000/SKU110K_CVPR19` (Trax Retail / Bar-Ilan University) is released strictly for **academic, research, and non-commercial use**; commercial redistribution or commercial deployment requires separate permission from the dataset creators.
  - `benjamintli/sku110k` is an unofficial Parquet re-packaging of SKU-110K that inherits the non-commercial, academic/research-only terms of the original dataset.

## 2. Class Mapping (`class_mapping.csv`)
SKU-110K provides a single foreground label (`object`) covering any visible retail product on a shelf:

| Dataset Label | Meaning | YOLO Class ID | Faster R-CNN Class ID |
| --- | --- | --- | --- |
| `object` | Any visible product on the shelf | `0` | `1` (`0` reserved for background) |

> **Scope Note:** Because SKU-110K does not contain brand or SKU category labels, this pipeline detects and counts **all visible shelf products** and flags empty/low-stock shelf regions. Per-category counting requires either pairing with a multi-class dataset (such as RPC) or adding a secondary crop classifier.

## 3. Directory Layout
- `data/raw/` — Temporary downloaded Parquet shards (deleted automatically after export to save disk space).
- `data/processed/` — Exported letterboxed JPEG images (`images/<split>/*.jpg`), normalized YOLO labels (`labels/<split>/*.txt`), deduplicated split lists (`train.txt`, `val.txt`, `test.txt`), and `data.yaml`.
- `data/meta/` — Per-shard metadata CSV/NPY files, `class_mapping.csv`, `near_duplicate_pairs.csv`, `summary.json`, and `figures/`.

## 4. Data Dictionary

### 4.1 Per-Image Metadata (`data/meta/<split>_<shard>.csv`)
| Column | Type | Description |
| --- | --- | --- |
| `split` | string | Official split (`train`, `val`, or `test`). |
| `name` | string | Unique image ID (`<split>_<shard>_<index>`). |
| `error` | string | Empty if decoded cleanly; exception message if corrupted. |
| `width`, `height` | int | Original photo dimensions (after EXIF orientation normalization). |
| `boxes_raw` | int | Raw bounding box count before filtering. |
| `boxes` | int | Valid bounding box count retained after clipping and `min_side` filtering. |
| `rotated` | int (`0`/`1`) | `1` if EXIF orientation tag (`274`) required rotation correction. |
| `boxes_outside` | int | Count of raw boxes extending beyond original image bounds (+2 px tolerance). |
| `duplicate_boxes` | int | Exact duplicate raw box coordinates removed/flagged. |
| `brightness` | float | Mean grayscale pixel intensity (`0`–`255`) on 256×256 thumbnail. |
| `contrast` | float | Standard deviation of grayscale intensity (`0`–`128`). |
| `sharpness` | float | Variance of edge response (`ImageFilter.FIND_EDGES`), proxy for blur/focus. |
| `hash` | string | 64-char hex encoding a 256-bit difference hash (dHash) for leakage detection. |

### 4.2 YOLO Label Format (`data/processed/labels/<split>/<name>.txt`)
One line per visible product box, normalized relative to the square padded canvas (`EXPORT_SIZE x EXPORT_SIZE`):
```text
<class_id> <x_center> <y_center> <width> <height>
```
All coordinate values are floats in `[0.0, 1.0]`.
