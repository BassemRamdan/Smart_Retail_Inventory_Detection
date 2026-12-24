# Model Checkpoints & Registry

This directory tracks promoted and rollback checkpoints for **Smart Retail Inventory Detection** via [`registry.json`](registry.json). Binary checkpoints (`*.pt`, `*.pth`, `*.onnx`) are excluded by `.gitignore` to keep the Git repository lightweight.

## Directory Layout

- `registry.json` — Model version catalog, validation/test metrics, and `active_version` / `rollback_version` pointers.
- `full_dataset/best.pt` — **Primary Production Checkpoint**: Full 28-shard (`11,738` clean images) **YOLO11s @ 960px** checkpoint saved at Epoch 15 on Colab T4 (`MODEL_PATH` in `configs/inference.yaml`).
- `best.pt` / `local_tuned_yolo11s_960_best.pt` — Preserved **Shard-0 RTX 4060** promoted checkpoint (`433 / 294 / 420` split baseline).
- `local_baseline_yolo11n_640_best.pt` — Preserved Shard-0 YOLO11n @ 640px baseline (`rollback_version` option).
- `local_faster_rcnn_comparison_best.pth` — Preserved Shard-0 Faster R-CNN ResNet50-FPN v2 comparison checkpoint.

## Obtaining Heavy Weights

1. After executing [`notebooks/04_full_dataset_colab.ipynb`](../notebooks/04_full_dataset_colab.ipynb), download `best.pt` from Google Drive (`Smart_Retail_Inventory_Detection_Full_Outputs/models/best.pt`).
2. Save it locally to `models/full_dataset/best.pt`.
3. Verify it loads cleanly with `python scripts/verify_environment.py`.
