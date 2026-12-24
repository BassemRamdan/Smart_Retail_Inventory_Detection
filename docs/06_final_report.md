# Final Report — Smart Retail Inventory Detection (Milestone 5)

## 1. Executive Summary & Shelf Audit Workflow
**Smart Retail Inventory Detection** automates supermarket shelf audits from single shelf photographs:
1. A store associate uploads a photo via the **Retail Vision** Web UI (`http://127.0.0.1:8000/`) or calls `POST /predict` with a configurable **low-stock threshold** (`items`), confidence, NMS IoU, and horizontal zone count (`2–5`).
2. [`src/data/preprocessing.py`](../src/data/preprocessing.py) applies identical EXIF orientation normalization and `1280 -> 960` aspect-preserving letterboxing used in training.
3. [`ShelfDetector`](../src/models/detector.py) (`models/best.pt`, `local_tuned_yolo11s_960`) detects visible items (`max_det=600`), applies NMS deduplication, maps coordinates back to the original photo (`boxes_to_original`), counts visible items across **Left / Center / Right** zones, and flags **low-stock counts** and **`>=20%` wide empty shelf gaps**.
4. Operators inspect overlaid bounding boxes, confidence pills, dashed zone dividers, and empty-space bars, submit ground-truth count corrections via `POST /feedback`, and review telemetry/drift in the **Monitoring** dialog (`GET /monitoring`).

> **Scope Reminder:** Counts cover **items visible in the shelf photo only**—not back-room or warehouse inventory.

---

## 2. Data, Preprocessing & Split Integrity (Milestone 1)
See [`docs/02_data_report.md`](02_data_report.md), [`data/README.md`](../data/README.md), and [`data/meta/summary.json`](../data/meta/summary.json):
- **SKU-110K** (`benjamintli/sku110k`, single foreground class `object`, academic/non-commercial license).
- **Shard-0 Export (`1,147` images · `167,899` boxes):** `433 train / 294 val / 420 test` with `0` damaged images, `0` empty images, `62` EXIF-rotated photos corrected, and `0` cross-split near-duplicates (`256-bit dHash`, `MAX_DISTANCE = 25`).
- **Key EDA Drivers:** `70.1–73.0%` of objects measure `<32px` at `640×640` (`0.0% >=96px`) and crowded shelves reach **`533`** items (`718` in full 28-shard `val`), directly motivating **`imgsz = 960`** and **`max_det = 600`**.

---

## 3. Modeling, Counting & Held-Out Evaluation (Milestone 2)
See [`docs/03_evaluation_report.md`](03_evaluation_report.md) and [`notebooks/03_error_analysis.ipynb`](../notebooks/03_error_analysis.ipynb):
All candidate models were trained and evaluated strictly with validation-only `(conf, iou)` tuning (`val`, `294` images) and untouched held-out `test` reporting (`420` images · `61,461` GT boxes) on the local RTX 4060 GPU:

| Model (`max_det=600`) | Val Opt `(conf, iou)` | Test `mAP@0.5` | Test `mAP@0.5:0.95` | Test `P / R` | Counting `MAE` | `RMSE` | `MAPE` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Faster R-CNN `ResNet50-FPN v2` (`640`) | `(0.15, 0.40)` | `0.6765` | `0.3560` | `0.7509 / 0.7125` | `21.83` | `37.49` | `14.47%` |
| YOLO11n Baseline (`640`) | `(0.25, 0.40)` | `0.7374` | `0.4144` | `0.8064 / 0.7714` | `17.84` | `31.01` | `11.78%` |
| **YOLO11s Tuned (`960`, Promoted)** | **`(0.25, 0.40)`** | **`0.8098`** | **`0.4946`** | **`0.8524 / 0.8360`** | **`17.22`** | **`30.30`** | **`11.71%`** |

- **Full-Dataset Experiment Tier (28 Shards · Phase 1 Verified; GPU Training Blocked by Colab Usage Limit):**
  - **Phase 1 Completed & Persisted on Drive:** All `28` Parquet shards (`11,743` Parquet records -> `11,738` verified images -> `8,210 train / 587 val / 2,935 test` leakage-free images, `1,729,257` annotations, `0` missing images, `0` invalid annotations, `3` duplicate boxes removed, `6` cross-split dHash pairs removed) and `TRAIN_MAX_DET=900` (`max val GT=718`, `p99=412.2`) are cached in `Smart_Retail_Inventory_Detection_Full` (`5.6 GB`, `28` shard `.tar` archives) with full EDA figures and reports.
  - **Phases 2–5 Pending Colab GPU Quota:** GPU runtime allocation failed twice in Colab (`Cannot connect to GPU backend: usage limits in Colab`, `POST CreateAssignment -> HTTP 400`, zero active sessions). Once GPU access resets, running Cells 2–10 restores all 28 shards from Drive and launches resumable `YOLO11s @ 960` training without re-downloading Hugging Face data. Shard-0 baselines above remain completely separated and untouched.

---

## 4. Deployment, Live Web UI & Scenario Verification (Milestone 3)
See [`docs/04_api_and_user_guide.md`](04_api_and_user_guide.md) and [`tests/test_scenarios.py`](../tests/test_scenarios.py):
- Live end-to-end verification against `uvicorn api.main:app` (`http://127.0.0.1:8000/`) passed across `/health`, `/samples`, `/predict`, `/feedback`, `/monitoring`, `/docs`, light/dark theme switching, and mobile responsive viewport (`430×900`, `0` horizontal overflow, `0` console/HTTP errors).
- On held-out sample `test_000_00000.jpg`: `local_tuned_yolo11s_960` detected `155` items (`Left: 43, Center: 74, Right: 38`, `127.15 ms` warm latency); raising threshold to `500` accurately flipped banner and all 3 zone badges (`zone min: 167`) to `LOW STOCK`.

![Live Web UI Shelf Inspection Screenshot](figures/ui_live_demo.png)

---

## 5. MLOps & Governance (Milestone 4)
See [`docs/05_mlops_plan.md`](05_mlops_plan.md):
- Experiment parameters/metrics logged in MLflow (`sqlite:///mlflow.db`) and indexed in `models/registry.json` (`active_version: local_tuned_yolo11s_960`, `rollback_version: local_baseline_yolo11n_640`).
- Runtime JSONL telemetry tracks latency percentiles, brightness/sharpness drift (`|z| > 2.0`), human review queuing (`0.20–0.45` uncertain band), and auditor feedback MAE.

---

## 6. Deliverables & Future Work
- **Generated Presentation & Report PDFs:** [`docs/Smart_Retail_Inventory_Detection_Technical_Report.pdf`](Smart_Retail_Inventory_Detection_Technical_Report.pdf) and [`docs/slides/Smart_Retail_Inventory_Detection_Slides.pdf`](slides/Smart_Retail_Inventory_Detection_Slides.pdf).
- **Future Work:**
  1. **Barcode & OCR Recognition:** Read product facings/price tags from detected box crops for SKU-level identity.
  2. **Multi-Frame Video Tracking:** Pair aisle walkthrough frames with ByteTrack/BoT-SORT deduplication.
  3. **Tile-Sliced Ultra-Dense Inference (`1280` / SAHI):** Further close the `-39.0` bias observed on `300+`-item hanging blister displays (`test_000_00373`).
