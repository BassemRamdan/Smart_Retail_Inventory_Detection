"""Validation sweep over confidence and NMS IoU thresholds."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.evaluate_counting import compute_counting_metrics
from src.evaluation.evaluate_detection import evaluate_detection_dataset
from src.models.counting import nms_boxes


def tune_thresholds(
    raw_predictions: list[tuple[np.ndarray, np.ndarray]],
    ground_truths: list[np.ndarray],
    conf_grid: list[float] | None = None,
    iou_grid: list[float] | None = None,
    max_det: int = 500,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Grid-search `(conf, iou)` on the validation set to balance detection F1 and count MAE."""
    confs = conf_grid or [0.15, 0.20, 0.25, 0.30, 0.35, 0.45]
    ious = iou_grid or [0.40, 0.45, 0.50, 0.60]
    y_true = [len(gt) for gt in ground_truths]
    rows: list[dict[str, Any]] = []

    for conf in confs:
        for iou in ious:
            filtered: list[tuple[np.ndarray, np.ndarray]] = []
            y_pred: list[int] = []
            for boxes, scores in raw_predictions:
                mask = scores >= conf
                b, s = boxes[mask], scores[mask]
                keep = nms_boxes(b, s, iou_threshold=iou)[:max_det]
                b_kept, s_kept = b[keep], s[keep]
                filtered.append((b_kept, s_kept))
                y_pred.append(len(b_kept))

            det_metrics = evaluate_detection_dataset(filtered, ground_truths, iou_thresholds=[0.50])
            cnt_metrics = compute_counting_metrics(y_true, y_pred)
            rows.append(
                {
                    "conf": conf,
                    "iou": iou,
                    "f1_50": det_metrics["f1_50"],
                    "precision_50": det_metrics["precision_50"],
                    "recall_50": det_metrics["recall_50"],
                    "mae": cnt_metrics["mae"],
                    "rmse": cnt_metrics["rmse"],
                    "mean_bias": cnt_metrics["mean_bias"],
                }
            )

    results = pd.DataFrame(rows).sort_values(["mae", "f1_50"], ascending=[True, False]).reset_index(drop=True)
    best = results.iloc[0].to_dict()
    return best, results
