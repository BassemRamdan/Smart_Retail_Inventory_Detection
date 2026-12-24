# Full-Dataset Google Colab Guide (28 Shards · `benjamintli/sku110k`)

This guide covers running the **complete 28-shard (`11.44 GB`, `11,743` images) SKU-110K experiment** reproducibly on Google Colab while keeping all prior **Shard-0 RTX 4060 baseline results** untouched.

---

## 1. Official Dataset Splits (28 Shards Verified on Hugging Face)
| Split | Hugging Face Prefix | Parquet Shards | Raw Size | Raw Images | Handling |
| --- | --- | :---: | :---: | ---: | --- |
| `train` | `train-00000..00018` | 19 | `8,194.7 MB` | `8,219` | Deduped + dHash filtered vs `val`/`test` |
| `val` | `validation-00000..00001` | 2 | `592.9 MB` | `588` | Deduped + dHash filtered vs `test` (thresholds & `max_det` tuned here only) |
| `test` | `test-00000..00006` | 7 | `2,922.9 MB` | `2,936` | Strictly untouched; evaluated **once** after all params are locked |

---

## 2. Step-by-Step Colab Execution ([`notebooks/04_full_dataset_colab.ipynb`](../notebooks/04_full_dataset_colab.ipynb))

1. **Attach GPU Runtime:** In Colab, select **Runtime → Change runtime type → T4 / L4 / A100 GPU**.
2. **Mount Drive & Sync Code (Cell 1):** Mounts Google Drive (`/content/drive/MyDrive/Smart_Retail_Inventory_Detection_Full`), clones/pulls the GitHub repo, installs dependencies, and picks a safe VRAM batch size (`T4=8`, `L4=12`, `A100=16`, `amp=True`).
3. **Stream, Cache & Verify Dataset (Cell 2):** Calls [`src/data/run_milestone1.py`](../src/data/run_milestone1.py) with [`configs/data_full.yaml`](../configs/data_full.yaml). Each finished shard `.tar` is cached atomically to Drive (`shard_cache/`) before deleting temporary `.parquet` files—never holding `11.44 GB` in RAM or overflowing local VM disk. Produces `dataset_integrity_report.json` (`missing_images`, `damaged_images`, `invalid_annotations`, `duplicate_boxes_removed`, `near_duplicate_pairs`, and `min/median/p95/p99/max` GT object counts).
4. **Data-Driven `max_det` & Training Config (Cell 3):** Uses **only `train`/`val` GT peaks** to initialize `TRAIN_MAX_DET` (`>= 1.25 × train_val_max_gt`) so dense validation passes do not truncate predictions.
5. **Fault-Tolerant Resumable Training (Cell 4):** Calls [`src/models/train_yolo.py`](../src/models/train_yolo.py) with [`configs/train_full.yaml`](../configs/train_full.yaml), `save_period=2`, `amp=True`, and an `on_fit_epoch_end` callback that atomically backs up `last.pt`, `best.pt`, `epoch*.pt`, `results.csv`, `args.yaml`, plots, and MLflow SQLite DB (`mlflow.db`) to Drive without overwriting valid checkpoints with corrupt files.
6. **Full Validation Only (Cell 6):** Runs [`src/evaluation/run_eval.py`](../src/evaluation/run_eval.py) (`--val-only --study-max-det`) strictly on `val`:
   - Sweeps candidate `max_det` values derived from `val` GT percentiles (`derive_candidate_max_det_values`) and logs truncation counts, crowded-shelf recall, counting MAE/RMSE/MAPE, and object-size (`<32px`, `32–96px`, `>=96px`) performance into `val_evaluation_summary.json`.
7. **One-Shot Held-Out Test (Cell 7):** Reads locked `(conf, iou, max_det)` directly from `val_evaluation_summary.json`, evaluates all `2,936` official test images **once**, saves `test_evaluation_summary.json`, test confusion/PR/F1 curves, density charts, and error overlays.
8. **Deliverable Packaging (Cell 8):** Saves standalone `models/best.pt` and `full_dataset_deliverables.zip` onto Google Drive.

---

## 3. Running on a Fresh GPU-Enabled Google Account (Using Existing Drive Cache)
When switching to another Google account with GPU quota while reusing the persisted Phase 1 Drive dataset (`Smart_Retail_Inventory_Detection_Full`):
1. **Share Drive Folder:** From the original Drive account (`bassemx85@gmail.com`), share `Smart_Retail_Inventory_Detection_Full` with the fresh Google account (**Editor** permission keeps all training outputs inside the same folder; **Viewer** reads the 28 cached tars safely and writes training outputs to `/content/drive/MyDrive/Smart_Retail_Inventory_Detection_Full_Outputs`).
2. **Add Shortcut to `My Drive`:** On the fresh Google account under **Google Drive → Shared with me**, right-click `Smart_Retail_Inventory_Detection_Full` → **Organize → Add shortcut to Drive → My Drive** (the notebook also auto-scans `/content/drive/.shortcut-targets-by-id/*/Smart_Retail_Inventory_Detection_Full` and supports `CUSTOM_DRIVE_DATASET_ROOT` in Cell 4).
3. **Run Restored Pipeline:** Select **Runtime → Change runtime type → T4 / L4 / A100 GPU**, then run **Cells 2 → 3 → 4 → 6** (`REQUIRE_DRIVE_CACHE = True` guarantees all 28 shards restore directly from Drive with **zero** Hugging Face downloads and fails fast if the Drive cache is missing), followed by **Cell 8 → Cell 10 → Cell 12 → Cell 14 → Cell 16**.

---

## 4. Recovering After a Colab Disconnection
1. Open the same Drive account (or any shared GPU account with shortcut access) and reconnect a GPU runtime.
2. Re-run **Cell 2** (mount Drive & clone repo), **Cell 3**, and **Cell 4** (VRAM-aware setup & Drive root detection).
3. Re-run **Cell 6**: all 28 `.tar` shard files on Drive restore into `/content/sku110k_full/processed` automatically (`skip_hf = True`), skipping Hugging Face downloads.
4. Re-run **Cell 8** (rebuilds `COLAB_TRAIN_CFG` on VM), then **Cell 10** (`AUTO_RESUME = True`): `train_yolo` restores `DRIVE_RUN_BACKUP/weights/last.pt` (with `weights_prev/last.pt` fallback), inspects `ckpt["epoch"]`, and continues cleanly from the exact interrupted epoch rather than restarting Epoch 0.

---

## 5. Executed Colab Run & Local Integration Summary (Verified)
The complete 28-shard pipeline completed cleanly on Google Colab Tesla T4 (`bassemx513@gmail.com` runtime with persisted outputs under `/content/drive/MyDrive/Smart_Retail_Inventory_Detection_Full_Outputs`):
- **Phase 1 (Data & Integrity):** `8,210 train / 587 val / 2,935 test` clean images (`1,729,257` boxes), `0` missing images, `0` invalid boxes, `6` cross-split dHash pairs filtered (`train`/`val` only).
- **Phase 2 (Resumable Epoch 15 Training):** Trained `YOLO11s @ 960px` (`amp=True`, `batch=8`, `TRAIN_MAX_DET=900`), verified interrupt/resume recovery via Google Drive, and stopped at **Epoch 15/50** (MLflow run `58fda7da9a0e4d439292d17fcf15af5f`, `best_fitness = 0.57985`, raw `val mAP@0.5 = 0.92215`).
- **Phase 3 (`val` Only Threshold & `max_det` Study):** Selected `(conf=0.20, iou=0.40, max_det=718)` (`val mAP@0.5 = 0.8651`, `MAE = 14.02`, `0` truncated shelves vs `2` at `600`).
- **Phase 4 (One-Shot Locked Held-Out Test):** Evaluated all `2,935` held-out test images (`431,419` boxes) once: `Precision = 0.8739`, `Recall = 0.8945`, `F1 = 0.8841`, `mAP@0.5 = 0.8726`, `mAP@0.5:0.95 = 0.5528`, Counting `MAE = 13.42`, `RMSE = 22.81`, `MAPE = 9.98%`.
- **Phase 5 (Local Windows Serving):** Save `best.pt` to `models/full_dataset/best.pt` (`models/registry.json` active version `full_yolo11s_960`, rollback `local_tuned_yolo11s_960`) and start with `powershell -ExecutionPolicy Bypass -File scripts/start_local.ps1` or `uvicorn api.main:app --host 127.0.0.1 --port 8000`.
