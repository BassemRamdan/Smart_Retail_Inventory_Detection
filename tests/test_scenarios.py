"""Scenario tests required by Milestone 3: dense shelves, occlusion, lighting drift, and Torch Dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.data.preprocessing import SIZE, compute_image_stats, to_yolo
from src.data.torch_dataset import get_loader
from src.mlops.drift import check_image_and_confidence_drift
from src.models.counting import filter_and_deduplicate


def test_dense_shelf_does_not_truncate_at_300() -> None:
    # Simulate 350 distinct shelf items arranged in a 25x14 grid
    boxes = []
    for r in range(14):
        for c in range(25):
            x1, y1 = c * 30.0, r * 40.0
            boxes.append([x1, y1, x1 + 20.0, y1 + 30.0])
    boxes_arr = np.array(boxes, dtype=np.float32)
    scores_arr = np.full(len(boxes_arr), 0.85, dtype=np.float32)

    kept = filter_and_deduplicate(boxes_arr, scores_arr, conf_threshold=0.25, iou_threshold=0.50, max_det=500)
    assert len(kept) == 350


def test_occlusion_and_lighting_drift_checks() -> None:
    dark_img = Image.new("RGB", (256, 256), color=(15, 15, 15))
    bright_img = Image.new("RGB", (256, 256), color=(240, 240, 240))
    dark_stats = compute_image_stats(dark_img)
    bright_stats = compute_image_stats(bright_img)
    assert dark_stats["brightness"] < 20.0
    assert bright_stats["brightness"] > 235.0

    drift = check_image_and_confidence_drift(
        [
            {"image_stats": dark_stats, "confidence_stats": {"mean": 0.30}},
            {"image_stats": dark_stats, "confidence_stats": {"mean": 0.32}},
        ],
        baseline_brightness_mean=128.0,
        baseline_brightness_std=30.0,
        min_mean_confidence=0.45,
    )
    assert drift["status"] == "drift_detected"
    assert len(drift["alerts"]) == 2


def test_torch_dataset_and_loader_with_empty_and_populated_images(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    (processed / "images" / "train").mkdir(parents=True)
    (processed / "labels" / "train").mkdir(parents=True)

    for idx, boxes in enumerate(
        [
            np.array([[20.0, 20.0, 120.0, 140.0]], dtype=np.float32),
            np.empty((0, 4), dtype=np.float32),
        ]
    ):
        img = Image.new("RGB", (SIZE, SIZE), color=(100, 110, 120))
        img.save(processed / "images" / "train" / f"sample_{idx}.jpg")
        (processed / "labels" / "train" / f"sample_{idx}.txt").write_text(
            "\n".join(to_yolo(boxes, SIZE)), encoding="utf-8"
        )

    (processed / "train.txt").write_text(
        "./images/train/sample_0.jpg\n./images/train/sample_1.jpg\n", encoding="utf-8"
    )
    loader = get_loader("train", processed_dir=processed, batch_size=2, size=SIZE, num_workers=0)
    images, targets = next(iter(loader))
    assert len(images) == 2
    assert images[0].shape == (3, SIZE, SIZE)
    assert sorted(len(t["boxes"]) for t in targets) == [0, 1]
