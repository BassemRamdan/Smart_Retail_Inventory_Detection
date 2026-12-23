"""Detection metrics (Precision, Recall, AP@0.5, mAP@0.5:0.95) for held-out test set."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.models.counting import compute_iou_matrix


def match_predictions_single_image(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.50,
) -> tuple[np.ndarray, int, int, int]:
    """Greedy IoU matching for one image; returns TP flags (sorted by score), TP, FP, FN."""
    if len(pred_boxes) == 0:
        return np.zeros((0,), dtype=bool), 0, 0, len(gt_boxes)
    if len(gt_boxes) == 0:
        return np.zeros((len(pred_boxes),), dtype=bool), 0, len(pred_boxes), 0

    order = np.argsort(-pred_scores)
    sorted_preds = pred_boxes[order]
    ious = compute_iou_matrix(sorted_preds, gt_boxes)

    matched_gt: set[int] = set()
    tp_flags = np.zeros(len(sorted_preds), dtype=bool)
    for i in range(len(sorted_preds)):
        best_gt = int(np.argmax(ious[i]))
        if ious[i, best_gt] >= iou_threshold and best_gt not in matched_gt:
            matched_gt.add(best_gt)
            tp_flags[i] = True

    tp = int(tp_flags.sum())
    fp = int(len(tp_flags) - tp)
    fn = int(len(gt_boxes) - len(matched_gt))
    return tp_flags, tp, fp, fn


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detection_dataset(
    predictions: list[tuple[np.ndarray, np.ndarray]],
    ground_truths: list[np.ndarray],
    iou_thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Compute dataset-level Precision, Recall, AP@0.5, and mAP@0.5:0.95."""
    thresholds = iou_thresholds or [round(0.5 + 0.05 * i, 2) for i in range(10)]
    total_gt = sum(len(gt) for gt in ground_truths)

    def eval_at(iou_thr: float) -> tuple[float, float, float, int, int, int]:
        all_scores: list[np.ndarray] = []
        all_tp: list[np.ndarray] = []
        tp_sum, fp_sum, fn_sum = 0, 0, 0
        for (p_boxes, p_scores), gt_boxes in zip(predictions, ground_truths):
            order = np.argsort(-p_scores) if len(p_scores) else np.empty((0,), dtype=np.int64)
            tp_flags, tp, fp, fn = match_predictions_single_image(
                p_boxes, p_scores, gt_boxes, iou_threshold=iou_thr
            )
            all_scores.append(p_scores[order] if len(order) else np.empty((0,), dtype=np.float32))
            all_tp.append(tp_flags)
            tp_sum += tp
            fp_sum += fp
            fn_sum += fn

        if total_gt == 0 or not any(len(s) for s in all_scores):
            return 0.0, 0.0, 0.0, tp_sum, fp_sum, fn_sum

        scores_cat = np.concatenate(all_scores)
        tp_cat = np.concatenate(all_tp).astype(np.float64)
        global_order = np.argsort(-scores_cat)
        tp_cum = np.cumsum(tp_cat[global_order])
        fp_cum = np.cumsum(1.0 - tp_cat[global_order])
        recalls = tp_cum / max(1, total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        ap = _compute_ap(recalls, precisions)
        prec = tp_sum / max(1, tp_sum + fp_sum)
        rec = tp_sum / max(1, tp_sum + fn_sum)
        return ap, prec, rec, tp_sum, fp_sum, fn_sum

    ap50, p50, r50, tp50, fp50, fn50 = eval_at(0.50)
    aps = [eval_at(t)[0] for t in thresholds]
    return {
        "precision_50": round(p50, 4),
        "recall_50": round(r50, 4),
        "f1_50": round(2 * p50 * r50 / max(1e-9, p50 + r50), 4),
        "map_50": round(ap50, 4),
        "map_50_95": round(float(np.mean(aps)), 4),
        "tp_50": tp50,
        "fp_50": fp50,
        "fn_50": fn50,
    }
