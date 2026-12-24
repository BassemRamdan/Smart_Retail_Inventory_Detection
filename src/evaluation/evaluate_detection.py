"""Detection metrics (Precision, Recall, AP@0.5, mAP@0.5:0.95) plus size/density breakdown."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.evaluate_counting import DENSITY_BINS, DENSITY_LABELS, compute_counting_metrics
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
    best_gts = np.argmax(ious, axis=1)
    best_ious = ious[np.arange(len(sorted_preds)), best_gts]

    for i, (best_gt, best_iou) in enumerate(zip(best_gts.tolist(), best_ious.tolist())):
        if best_iou >= iou_threshold and best_gt not in matched_gt:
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
    """Compute Precision, Recall, AP@0.5, and mAP@0.5:0.95 with single-pass cached IoU matching."""
    thresholds = iou_thresholds or [round(0.5 + 0.05 * i, 2) for i in range(10)]
    total_gt = sum(len(gt) for gt in ground_truths)
    num_thr = len(thresholds)

    per_thr_scores: list[list[np.ndarray]] = [[] for _ in range(num_thr)]
    per_thr_tp: list[list[np.ndarray]] = [[] for _ in range(num_thr)]
    tp_sums = [0] * num_thr
    fp_sums = [0] * num_thr
    fn_sums = [0] * num_thr

    for (p_boxes, p_scores), gt_boxes in zip(predictions, ground_truths):
        n_p = len(p_boxes)
        n_g = len(gt_boxes)
        if n_p == 0:
            empty_f = np.empty((0,), dtype=np.float32)
            empty_b = np.zeros((0,), dtype=bool)
            for t in range(num_thr):
                per_thr_scores[t].append(empty_f)
                per_thr_tp[t].append(empty_b)
                fn_sums[t] += n_g
            continue

        order = np.argsort(-p_scores)
        sorted_scores = p_scores[order]
        if n_g == 0:
            zeros_b = np.zeros((n_p,), dtype=bool)
            for t in range(num_thr):
                per_thr_scores[t].append(sorted_scores)
                per_thr_tp[t].append(zeros_b)
                fp_sums[t] += n_p
            continue

        # Compute IoU matrix ONCE per image instead of once per IoU threshold
        ious = compute_iou_matrix(p_boxes[order], gt_boxes)
        best_gts = np.argmax(ious, axis=1).tolist()
        best_ious = ious[np.arange(n_p), best_gts].tolist()

        for t, thr in enumerate(thresholds):
            matched_gt: set[int] = set()
            tp_flags = np.zeros(n_p, dtype=bool)
            for i, (best_gt, best_iou) in enumerate(zip(best_gts, best_ious)):
                if best_iou >= thr and best_gt not in matched_gt:
                    matched_gt.add(best_gt)
                    tp_flags[i] = True
            tp = int(tp_flags.sum())
            per_thr_scores[t].append(sorted_scores)
            per_thr_tp[t].append(tp_flags)
            tp_sums[t] += tp
            fp_sums[t] += n_p - tp
            fn_sums[t] += n_g - len(matched_gt)

    aps: list[float] = []
    idx_50 = 0
    best_diff = abs(thresholds[0] - 0.50)
    for idx, val in enumerate(thresholds):
        if abs(val - 0.50) < best_diff:
            best_diff = abs(val - 0.50)
            idx_50 = idx

    precs: list[float] = []
    recs: list[float] = []
    for t in range(num_thr):
        if total_gt == 0 or not any(len(s) for s in per_thr_scores[t]):
            aps.append(0.0)
            precs.append(0.0)
            recs.append(0.0)
            continue
        scores_cat = np.concatenate(per_thr_scores[t])
        tp_cat = np.concatenate(per_thr_tp[t]).astype(np.float64)
        global_order = np.argsort(-scores_cat)
        tp_cum = np.cumsum(tp_cat[global_order])
        fp_cum = np.cumsum(1.0 - tp_cat[global_order])
        recalls = tp_cum / max(1, total_gt)
        precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
        aps.append(_compute_ap(recalls, precisions))
        precs.append(tp_sums[t] / max(1, tp_sums[t] + fp_sums[t]))
        recs.append(tp_sums[t] / max(1, tp_sums[t] + fn_sums[t]))

    p50 = precs[idx_50]
    r50 = recs[idx_50]
    ap50 = aps[idx_50]
    return {
        "precision_50": round(p50, 4),
        "recall_50": round(r50, 4),
        "f1_50": round(2 * p50 * r50 / max(1e-9, p50 + r50), 4),
        "map_50": round(ap50, 4),
        "map_50_95": round(float(np.mean(aps)), 4),
        "tp_50": tp_sums[idx_50],
        "fp_50": fp_sums[idx_50],
        "fn_50": fn_sums[idx_50],
    }


def _size_bucket_indices(boxes: np.ndarray, scale_to_640: float) -> np.ndarray:
    """Classify xyxy boxes into 0=small (<32px), 1=medium (32-96px), 2=large (>=96px) at 640px."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    w = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * scale_to_640
    h = np.maximum(0.0, boxes[:, 3] - boxes[:, 1]) * scale_to_640
    side = np.sqrt(w * h)
    buckets = np.zeros(len(boxes), dtype=np.int64)
    buckets[(side >= 32.0) & (side < 96.0)] = 1
    buckets[side >= 96.0] = 2
    return buckets


def evaluate_detection_by_size(
    predictions: list[tuple[np.ndarray, np.ndarray]],
    ground_truths: list[np.ndarray],
    reference_image_size: int = 1280,
    iou_threshold: float = 0.50,
) -> list[dict[str, Any]]:
    """Evaluate Recall@0.5, Precision@0.5, F1@0.5, and AP@0.5 across small/medium/large boxes."""
    scale_to_640 = 640.0 / max(1.0, float(reference_image_size))
    bucket_names = {0: "small (<32px)", 1: "medium (32-96px)", 2: "large (>=96px)"}
    gt_totals = {0: 0, 1: 0, 2: 0}
    tp_totals = {0: 0, 1: 0, 2: 0}
    fp_totals = {0: 0, 1: 0, 2: 0}
    scores_by_b: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: []}
    tps_by_b: dict[int, list[np.ndarray]] = {0: [], 1: [], 2: []}

    for (p_boxes, p_scores), gt_boxes in zip(predictions, ground_truths):
        gt_b = _size_bucket_indices(gt_boxes, scale_to_640)
        for b in (0, 1, 2):
            gt_totals[b] += int((gt_b == b).sum())

        if len(p_boxes) == 0:
            continue

        order = np.argsort(-p_scores)
        sorted_p = p_boxes[order]
        sorted_s = p_scores[order]
        pred_b = _size_bucket_indices(sorted_p, scale_to_640)

        if len(gt_boxes) == 0:
            for b in (0, 1, 2):
                mask = pred_b == b
                if mask.any():
                    fp_totals[b] += int(mask.sum())
                    scores_by_b[b].append(sorted_s[mask])
                    tps_by_b[b].append(np.zeros(int(mask.sum()), dtype=bool))
            continue

        ious = compute_iou_matrix(sorted_p, gt_boxes)
        best_gts = np.argmax(ious, axis=1).tolist()
        best_ious = ious[np.arange(len(sorted_p)), best_gts].tolist()

        matched_gt: set[int] = set()
        img_scores: dict[int, list[float]] = {0: [], 1: [], 2: []}
        img_tp: dict[int, list[bool]] = {0: [], 1: [], 2: []}

        for i, (g_idx, iou_v, s_v) in enumerate(zip(best_gts, best_ious, sorted_s.tolist())):
            if iou_v >= iou_threshold and g_idx not in matched_gt:
                matched_gt.add(g_idx)
                b_idx = int(gt_b[g_idx])
                tp_totals[b_idx] += 1
                img_scores[b_idx].append(s_v)
                img_tp[b_idx].append(True)
            else:
                b_idx = int(pred_b[i])
                fp_totals[b_idx] += 1
                img_scores[b_idx].append(s_v)
                img_tp[b_idx].append(False)

        for b in (0, 1, 2):
            if img_scores[b]:
                scores_by_b[b].append(np.array(img_scores[b], dtype=np.float32))
                tps_by_b[b].append(np.array(img_tp[b], dtype=bool))

    rows: list[dict[str, Any]] = []
    for b in (0, 1, 2):
        gt_n = gt_totals[b]
        tp_n = tp_totals[b]
        fp_n = fp_totals[b]
        fn_n = max(0, gt_n - tp_n)
        prec = tp_n / max(1, tp_n + fp_n)
        rec = tp_n / max(1, gt_n)
        ap = 0.0
        if gt_n > 0 and scores_by_b[b]:
            sc = np.concatenate(scores_by_b[b])
            tp_c = np.concatenate(tps_by_b[b]).astype(np.float64)
            ord_g = np.argsort(-sc)
            tp_cum = np.cumsum(tp_c[ord_g])
            fp_cum = np.cumsum(1.0 - tp_c[ord_g])
            ap = _compute_ap(tp_cum / gt_n, tp_cum / np.maximum(tp_cum + fp_cum, 1e-9))
        rows.append(
            {
                "size_bucket": bucket_names[b],
                "gt_boxes": gt_n,
                "tp_50": tp_n,
                "fp_50": fp_n,
                "fn_50": fn_n,
                "precision_50": round(prec, 4),
                "recall_50": round(rec, 4),
                "f1_50": round(2 * prec * rec / max(1e-9, prec + rec), 4),
                "ap_50": round(ap, 4),
            }
        )
    return rows


def evaluate_detection_by_density(
    predictions: list[tuple[np.ndarray, np.ndarray]],
    ground_truths: list[np.ndarray],
    crowded_threshold: int = 200,
) -> dict[str, Any]:
    """Stratify detection and counting performance by shelf density and crowded threshold."""
    gt_counts = np.array([len(g) for g in ground_truths], dtype=np.int64)
    bucket_rows: list[dict[str, Any]] = []

    for low, high, label in zip(DENSITY_BINS[:-1], DENSITY_BINS[1:], DENSITY_LABELS):
        idx = [i for i, c in enumerate(gt_counts) if low < c <= high]
        if not idx:
            continue
        sub_p = [predictions[i] for i in idx]
        sub_g = [ground_truths[i] for i in idx]
        det_m = evaluate_detection_dataset(sub_p, sub_g, iou_thresholds=[0.50])
        cnt_m = compute_counting_metrics([len(g) for g in sub_g], [len(b) for b, _ in sub_p])
        bucket_rows.append(
            {
                "density_group": label,
                "images": len(idx),
                "precision_50": det_m["precision_50"],
                "recall_50": det_m["recall_50"],
                "f1_50": det_m["f1_50"],
                "map_50": det_m["map_50"],
                "mae": cnt_m["mae"],
                "rmse": cnt_m["rmse"],
                "mape_pct": cnt_m["mape_pct"],
                "mean_bias": cnt_m["mean_bias"],
            }
        )

    subsets = {
        f"standard (<{crowded_threshold})": [i for i, c in enumerate(gt_counts) if c < crowded_threshold],
        f"crowded (>={crowded_threshold})": [i for i, c in enumerate(gt_counts) if c >= crowded_threshold],
        "ultra_dense (>=300)": [i for i, c in enumerate(gt_counts) if c >= 300],
    }
    summary_groups: list[dict[str, Any]] = []
    for name, idx in subsets.items():
        if not idx:
            continue
        sub_p = [predictions[i] for i in idx]
        sub_g = [ground_truths[i] for i in idx]
        det_m = evaluate_detection_dataset(sub_p, sub_g)
        cnt_m = compute_counting_metrics([len(g) for g in sub_g], [len(b) for b, _ in sub_p])
        summary_groups.append(
            {
                "group": name,
                "images": len(idx),
                **det_m,
                "mae": cnt_m["mae"],
                "rmse": cnt_m["rmse"],
                "mape_pct": cnt_m["mape_pct"],
                "mean_bias": cnt_m["mean_bias"],
            }
        )

    return {"by_density_bucket": bucket_rows, "crowded_summary": summary_groups}
