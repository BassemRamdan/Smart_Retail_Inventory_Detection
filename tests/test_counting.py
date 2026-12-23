"""Tests for NMS counting, low-stock flags, evaluation metrics, and leakage filtering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.export_sku110k import image_hash
from src.data.leakage_check import find_near_duplicate_pairs, write_clean_splits_and_yaml
from src.evaluation.evaluate_counting import compute_counting_metrics, counting_error_by_density
from src.evaluation.evaluate_detection import evaluate_detection_dataset
from src.evaluation.threshold_tuning import tune_thresholds
from src.models.counting import filter_and_deduplicate, summarize_shelf_inventory


def test_filter_nms_and_zone_low_stock_flagging() -> None:
    # Two near-duplicate boxes on Left zone + one valid box on Left; Center and Right empty
    boxes = np.array(
        [
            [20.0, 50.0, 80.0, 150.0],
            [22.0, 52.0, 82.0, 152.0],  # duplicate of box 0 -> suppressed by NMS
            [110.0, 50.0, 170.0, 150.0],
            [200.0, 50.0, 240.0, 150.0],  # low confidence -> dropped
        ],
        dtype=np.float32,
    )
    scores = np.array([0.92, 0.70, 0.85, 0.15], dtype=np.float32)

    dets = filter_and_deduplicate(boxes, scores, conf_threshold=0.25, iou_threshold=0.50, max_det=500)
    assert len(dets) == 2

    summary = summarize_shelf_inventory(
        dets,
        image_width=900.0,
        low_stock_threshold=5,
        zone_count=3,
        zone_low_stock_threshold=2,
        empty_gap_ratio=0.25,
    )
    assert summary["total_count"] == 2
    assert summary["is_low_stock"] is True
    assert summary["stock_status"] == "low"
    assert "Center" in summary["flagged_zones"]
    assert "Right" in summary["flagged_zones"]


def test_counting_and_detection_evaluation_metrics() -> None:
    metrics = compute_counting_metrics([10, 20, 30], [10, 18, 33])
    assert metrics["mae"] == round((0 + 2 + 3) / 3, 4)
    assert metrics["exact_match_rate"] == round(1 / 3, 4)

    bucket_df = counting_error_by_density([10, 75, 250], [11, 70, 245])
    assert set(bucket_df["density_group"]) == {"0-50", "51-100", "201-300"}

    gt = [np.array([[10, 10, 50, 50], [100, 100, 160, 160]], dtype=np.float32)]
    preds = [
        (
            np.array([[10, 10, 50, 50], [100, 100, 160, 160]], dtype=np.float32),
            np.array([0.95, 0.88], dtype=np.float32),
        )
    ]
    det_metrics = evaluate_detection_dataset(preds, gt)
    assert det_metrics["map_50"] == 1.0
    assert det_metrics["precision_50"] == 1.0
    assert det_metrics["recall_50"] == 1.0

    best, grid = tune_thresholds(preds, gt, conf_grid=[0.25, 0.5], iou_grid=[0.5])
    assert best["mae"] == 0.0
    assert len(grid) == 2


def test_leakage_detection_keeps_test_untouched(tmp_path: Path) -> None:
    img_a = Image.new("RGB", (64, 64), color=(10, 20, 30))
    # Draw pattern so dHash has distinct structure
    for x in range(32):
        img_a.putpixel((x, x), (240, 240, 240))
    h_same = image_hash(img_a)

    img_b = Image.new("RGB", (64, 64), color=(240, 240, 240))
    for x in range(0, 64, 2):
        for y in range(64):
            img_b.putpixel((x, y), (10, 10, 10))
    h_diff = image_hash(img_b)

    meta = pd.DataFrame(
        [
            {"split": "train", "name": "tr_1", "hash": h_same},
            {"split": "train", "name": "tr_2", "hash": h_diff},
            {"split": "val", "name": "va_1", "hash": h_same},
            {"split": "test", "name": "te_1", "hash": h_same},
        ]
    )
    pairs = find_near_duplicate_pairs(meta, max_distance=10)
    assert "te_1" not in set(pairs["image_a"])
    assert {"va_1", "tr_1"}.issubset(set(pairs["image_a"]))

    processed = tmp_path / "processed"
    meta_dir = tmp_path / "meta"
    split_tbl = write_clean_splits_and_yaml(meta, pairs, processed, meta_dir)
    assert split_tbl.loc["test", "removed for leakage"] == 0
    assert (processed / "data.yaml").exists()
    assert "te_1" in (processed / "test.txt").read_text(encoding="utf-8")
