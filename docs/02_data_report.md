# Data Report — SKU-110K Exploration, Quality & Leakage Control

> Fill in observed metrics and attach generated PNG charts from `data/meta/summary.json` and `data/meta/figures/` once the full Milestone 1 export finishes.

## 1. Dataset Source & License Notes
- **Original Source:** SKU-110K (Goldman et al., CVPR 2019 — `eg4000/SKU110K_CVPR19`).
- **Source Mirror Used:** Hugging Face `benjamintli/sku110k`.
- **License / Permitted Usage:** *[Inspect and document exact license terms from the original repository and dataset card before final submission.]*

## 2. Class Mapping & Scope
See `data/README.md` and `data/meta/class_mapping.csv`.

## 3. Preprocessing Pipeline
Implemented identically in `src/data/preprocessing.py` (tested in `tests/test_preprocessing.py`):
1. EXIF orientation normalization (`ImageOps.exif_transpose`).
2. Aspect-ratio-preserving `letterbox` onto `(114, 114, 114)` square canvas at `EXPORT_SIZE = 1280`, resized to model input `SIZE`.
3. Coordinate clamping, `MIN_SIDE` filtering, and exact inverse mapping (`boxes_to_original`).

## 4. Data Quality & EDA Findings
- **Quality table:** *[Insert `quality` table from `summary.json`]*
- **Object Size Distribution (`figures/object_size_distribution.png`):** *[Document % small `<32px`, medium `32-96px`, large `>=96px` and justify training resolution `640` vs `960`/`1280`.]*
- **Shelf Density & Imbalance (`figures/shelf_density.png`):** *[Insert `density_groups` distribution `0-50` to `300+`.]*
- **Occlusion & Lighting (`figures/occlusion_and_lighting.png`):** *[Summarize overlap share `>20%` and brightness range.]*
- **Camera Angles (`figures/camera_angles.png`):** *[Record manual count out of 12 sampled photos: frontal vs. tilted vs. side.]*

## 5. Split Justification & Leakage Mitigation
- Preserves official `train / val / test` split boundaries, keeping `test` strictly untouched.
- Computes 256-bit dHash across splits (`MAX_DISTANCE = 25`): removes `val` images matching `test`, and `train` images matching `val` or `test`.
- *[Insert `split` table and inspect `figures/near_duplicates.png`.]*
