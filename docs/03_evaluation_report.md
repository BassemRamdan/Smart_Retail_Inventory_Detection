# Evaluation Report (Milestone 2)

> Populate only after training models and running final evaluation on the held-out `test` split.

## 1. Validation Experiments & Model Justification
| Experiment | Architecture | Input Size | `conf` | `iou` | `max_det` | Val `mAP@0.5` | Val `MAE` | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | *[e.g., YOLO11n]* | `640` | `0.25` | `0.50` | `500` | — | — | — |
| Tuned YOLO | *[e.g., YOLO11s]* | `960` | — | — | `500` | — | — | — |
| Faster R-CNN | `ResNet50-FPN v2` | `640` | — | — | `500` | — | — | — |

## 2. Held-Out Test Set Detection Metrics (`src/evaluation/evaluate_detection.py`)
- `mAP@0.5`: —
- `mAP@0.5:0.95`: —
- `Precision@0.5`: —
- `Recall@0.5`: —

## 3. Separate Counting Error Analysis (`src/evaluation/evaluate_counting.py`)
- `MAE`: —
- `RMSE`: —
- `MAPE (%)`: —
- `Mean Bias`: —
- Breakdown by density bucket (`0-50`, `51-100`, `101-150`, `151-200`, `201-300`, `300+`): —

## 4. Error Analysis & Limitations
- Missed small/occluded boxes vs. duplicate overlapping boxes.
- Single-class (`object`) limitation on SKU-110K and sensitivity to severe motion blur / oblique shelf angles.
