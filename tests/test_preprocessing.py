"""Tests guaranteeing train/inference preprocessing parity, EXIF handling, and box round-trips."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image

from src.data.preprocessing import (
    EXPORT_SIZE,
    SIZE,
    boxes_to_original,
    from_yolo,
    preprocess,
    preprocess_photo,
    to_yolo,
)


def test_train_and_inference_pixel_parity() -> None:
    rng = np.random.default_rng(42)
    photo = Image.fromarray(rng.integers(0, 255, (816, 612, 3), dtype=np.uint8))
    buffer = BytesIO()
    photo.save(buffer, format="PNG")
    buffer.seek(0)

    xywh = np.array([[50, 60, 100, 200], [500, 700, 112, 116]], dtype=np.float32)
    train_img, train_boxes = preprocess({"image": photo, "objects": {"bbox": xywh}}, EXPORT_SIZE)
    train_img = train_img.resize((SIZE, SIZE), Image.BILINEAR)
    train_boxes = train_boxes * SIZE / EXPORT_SIZE

    api_img, info = preprocess_photo(buffer, size=SIZE, export_size=EXPORT_SIZE)
    assert np.array_equal(np.array(train_img), np.array(api_img))

    xyxy = np.concatenate([xywh[:, :2], xywh[:, :2] + xywh[:, 2:]], axis=1)
    assert np.allclose(boxes_to_original(train_boxes, info), xyxy, atol=0.05)


def test_yolo_round_trip_and_empty_labels() -> None:
    boxes = np.array([[12.0, 24.0, 120.0, 240.0], [300.0, 100.0, 410.0, 260.0]], dtype=np.float32)
    lines = to_yolo(boxes, size=SIZE)
    restored = from_yolo(lines, size=SIZE)
    assert np.allclose(restored, boxes, atol=0.01)

    empty = from_yolo([], size=SIZE)
    assert empty.shape == (0, 4)
    assert to_yolo(empty, size=SIZE) == []


def test_exif_orientation_transposition() -> None:
    # Create an asymmetrical landscape image (120x80) tagged with EXIF Orientation=6 (90 deg CW -> 80x120)
    img = Image.new("RGB", (120, 80), color=(20, 120, 220))
    exif = img.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    buf = BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    buf.seek(0)

    _, info = preprocess_photo(buf, size=SIZE, export_size=EXPORT_SIZE)
    assert info["w"] == 80.0
    assert info["h"] == 120.0
