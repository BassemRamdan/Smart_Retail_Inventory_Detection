"""Tests for cached detection metrics, size/density stratification, and max_det investigation."""

from __future__ import annotations

import numpy as np

from src.evaluation.evaluate_detection import (
    evaluate_detection_by_density,
    evaluate_detection_by_size,
    evaluate_detection_dataset,
)
from src.evaluation.threshold_tuning import derive_candidate_max_det_values, investigate_max_det


def test_size_and_density_detection_and_max_det_study() -> None:
    # Image 1: small box (<32px @ 640 -> <64px @ 1280) + medium box + large box
    gt1 = np.array(
        [
            [10.0, 10.0, 50.0, 50.0],     # 40px @1280 -> 20px @640 (small)
            [100.0, 100.0, 220.0, 220.0], # 120px @1280 -> 60px @640 (medium)
            [300.0, 300.0, 550.0, 550.0], # 250px @1280 -> 125px @640 (large)
        ],
        dtype=np.float32,
    )
    pred1 = (
        np.array(
            [
                [10.0, 10.0, 50.0, 50.0],
                [100.0, 100.0, 220.0, 220.0],
                [300.0, 300.0, 550.0, 550.0],
                [700.0, 700.0, 730.0, 730.0], # 1 small FP
            ],
            dtype=np.float32,
        ),
        np.array([0.95, 0.90, 0.85, 0.40], dtype=np.float32),
    )

    overall = evaluate_detection_dataset([pred1], [gt1])
    assert overall["tp_50"] == 3 and overall["fp_50"] == 1 and overall["fn_50"] == 0

    by_size = {r["size_bucket"]: r for r in evaluate_detection_by_size([pred1], [gt1], reference_image_size=1280)}
    assert by_size["small (<32px)"]["gt_boxes"] == 1
    assert by_size["small (<32px)"]["fp_50"] == 1
    assert by_size["medium (32-96px)"]["recall_50"] == 1.0
    assert by_size["large (>=96px)"]["precision_50"] == 1.0

    density_res = evaluate_detection_by_density([pred1], [gt1], crowded_threshold=2)
    assert density_res["by_density_bucket"][0]["images"] == 1
    assert any("crowded" in row["group"] for row in density_res["crowded_summary"])

    # Simulate crowded shelf where max_det=3 truncates 5 valid non-overlapping items
    five_boxes = np.array([[i * 40.0, 10.0, i * 40.0 + 25.0, 50.0] for i in range(5)], dtype=np.float32)
    five_scores = np.array([0.9, 0.88, 0.86, 0.84, 0.82], dtype=np.float32)

    best_cap, study_df = investigate_max_det(
        raw_predictions=[(five_boxes, five_scores)],
        ground_truths=[five_boxes],
        conf=0.25,
        iou=0.50,
        candidate_max_dets=[3, 5, 10],
        crowded_threshold=4,
    )
    assert best_cap == 5
    row_3 = study_df[study_df["max_det"] == 3].iloc[0]
    row_5 = study_df[study_df["max_det"] == 5].iloc[0]
    assert row_3["truncated_images"] == 1 and row_3["mae"] == 2.0
    assert row_5["truncated_images"] == 0 and row_5["mae"] == 0.0 and row_5["crowded_recall_50"] == 1.0

    candidates = derive_candidate_max_det_values([120, 450, 718])
    assert max(candidates) >= 718
