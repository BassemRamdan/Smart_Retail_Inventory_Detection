"""Validation sweep over confidence, NMS IoU, and data-justified max_det caps."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.evaluate_counting import compute_counting_metrics
from src.evaluation.evaluate_detection import evaluate_detection_dataset
from src.models.counting import nms_boxes


def derive_candidate_max_det_values(gt_counts: list[int]) -> list[int]:
    """Derive non-arbitrary candidate `max_det` values directly from validation GT counts."""
    arr = np.asarray(gt_counts, dtype=np.int64)
    if len(arr) == 0:
        return [300, 600]
    p95 = int(np.ceil(np.percentile(arr, 95) / 50.0) * 50)
    p99 = int(np.ceil(np.percentile(arr, 99) / 50.0) * 50)
    max_gt = int(arr.max())
    headroom_10 = int(np.ceil((max_gt * 1.10) / 50.0) * 50)
    headroom_25 = int(np.ceil((max_gt * 1.25) / 50.0) * 50)
    candidates = sorted({300, 600, max(50, p95), max(50, p99), max_gt, headroom_10, headroom_25})
    return [c for c in candidates if c >= 300]


def tune_thresholds(
    raw_predictions: list[tuple[np.ndarray, np.ndarray]],
    ground_truths: list[np.ndarray],
    conf_grid: list[float] | None = None,
    iou_grid: list[float] | None = None,
    max_det: int = 600,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Grid-search `(conf, iou)` on validation predictions to balance counting MAE and F1@0.5."""
    confs = conf_grid or [0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    ious = iou_grid or [0.40, 0.45, 0.50, 0.60]
    y_true = [len(gt) for gt in ground_truths]
    rows: list[dict[str, Any]] = []

    for conf in confs:
        for iou in ious:
            filtered: list[tuple[np.ndarray, np.ndarray]] = []
            y_pred: list[int] = []
            truncated = 0
            for boxes, scores in raw_predictions:
                mask = scores >= conf
                b, s = boxes[mask], scores[mask]
                keep = nms_boxes(b, s, iou_threshold=iou)
                if len(keep) >= max_det:
                    truncated += 1
                keep = keep[:max_det]
                b_kept, s_kept = b[keep], s[keep]
                filtered.append((b_kept, s_kept))
                y_pred.append(len(b_kept))

            det_metrics = evaluate_detection_dataset(filtered, ground_truths, iou_thresholds=[0.50])
            cnt_metrics = compute_counting_metrics(y_true, y_pred)
            rows.append(
                {
                    "conf": conf,
                    "iou": iou,
                    "max_det": max_det,
                    "f1_50": det_metrics["f1_50"],
                    "precision_50": det_metrics["precision_50"],
                    "recall_50": det_metrics["recall_50"],
                    "mae": cnt_metrics["mae"],
                    "rmse": cnt_metrics["rmse"],
                    "mape_pct": cnt_metrics["mape_pct"],
                    "mean_bias": cnt_metrics["mean_bias"],
                    "truncated_images": truncated,
                }
            )

    results = pd.DataFrame(rows).sort_values(["mae", "f1_50"], ascending=[True, False]).reset_index(drop=True)
    best = results.iloc[0].to_dict()
    return best, results


def investigate_max_det(
    raw_predictions: list[tuple[np.ndarray, np.ndarray]],
    ground_truths: list[np.ndarray],
    conf: float,
    iou: float,
    candidate_max_dets: list[int] | None = None,
    crowded_threshold: int = 200,
) -> tuple[int, pd.DataFrame]:
    """Evaluate validation detection, counting, and truncation across data-driven `max_det` caps.

    Prefers the lowest `max_det` that causes zero (or minimal) truncation on crowded
    validation shelves while maximizing recall / minimizing counting MAE.
    """
    gt_counts = [len(gt) for gt in ground_truths]
    candidates = candidate_max_dets or derive_candidate_max_det_values(gt_counts)
    crowded_idx = [i for i, c in enumerate(gt_counts) if c >= crowded_threshold]

    pre_cap_kept: list[tuple[np.ndarray, np.ndarray]] = []
    pre_cap_counts: list[int] = []
    for boxes, scores in raw_predictions:
        mask = scores >= conf
        b, s = boxes[mask], scores[mask]
        keep = nms_boxes(b, s, iou_threshold=iou)
        pre_cap_kept.append((b[keep], s[keep]))
        pre_cap_counts.append(len(keep))

    rows: list[dict[str, Any]] = []
    for cap in candidates:
        capped = [(b[:cap], s[:cap]) for b, s in pre_cap_kept]
        y_pred = [len(b) for b, _ in capped]
        truncated_imgs = sum(1 for raw_n in pre_cap_counts if raw_n > cap)
        at_cap_imgs = sum(1 for c in y_pred if c == cap)

        det_m = evaluate_detection_dataset(capped, ground_truths, iou_thresholds=[0.50])
        cnt_m = compute_counting_metrics(gt_counts, y_pred)

        crowded_recall = None
        crowded_mae = None
        if crowded_idx:
            c_det = evaluate_detection_dataset(
                [capped[i] for i in crowded_idx],
                [ground_truths[i] for i in crowded_idx],
                iou_thresholds=[0.50],
            )
            c_cnt = compute_counting_metrics(
                [gt_counts[i] for i in crowded_idx],
                [y_pred[i] for i in crowded_idx],
            )
            crowded_recall = c_det["recall_50"]
            crowded_mae = c_cnt["mae"]

        rows.append(
            {
                "max_det": int(cap),
                "max_pre_cap_pred": int(max(pre_cap_counts) if pre_cap_counts else 0),
                "truncated_images": int(truncated_imgs),
                "at_cap_images": int(at_cap_imgs),
                "precision_50": det_m["precision_50"],
                "recall_50": det_m["recall_50"],
                "f1_50": det_m["f1_50"],
                "map_50": det_m["map_50"],
                "mae": cnt_m["mae"],
                "rmse": cnt_m["rmse"],
                "mape_pct": cnt_m["mape_pct"],
                "crowded_recall_50": crowded_recall,
                "crowded_mae": crowded_mae,
            }
        )

    df = pd.DataFrame(rows)
    # Pick smallest max_det among candidates minimizing truncation & MAE / maximizing F1
    zero_trunc = df[df["truncated_images"] == 0]
    pool = zero_trunc if len(zero_trunc) else df
    best_row = pool.sort_values(["mae", "f1_50", "max_det"], ascending=[True, False, True]).iloc[0]
    return int(best_row["max_det"]), df
