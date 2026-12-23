"""Shared preprocessing and coordinate conversion for training and inference.

This module is the single source of truth imported by both Milestone 1/2
training pipelines and the Milestone 3 FastAPI inference service.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any, Union

import numpy as np
from PIL import Image, ImageFilter, ImageOps

SIZE = 640
EXPORT_SIZE = 1280
MIN_SIDE = 2

PhotoInput = Union[str, Path, BytesIO, Image.Image]


def letterbox(img: Image.Image, size: int = SIZE) -> tuple[Image.Image, dict[str, float]]:
    """Resize RGB image keeping aspect ratio and pad onto a square gray canvas."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    scale = size / max(w, h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    px, py = (size - nw) // 2, (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(rgb.resize((nw, nh), Image.BILINEAR), (px, py))
    info = {
        "w": float(w),
        "h": float(h),
        "sx": float(nw / w),
        "sy": float(nh / h),
        "px": float(px),
        "py": float(py),
    }
    return canvas, info


def preprocess(
    sample: dict[str, Any],
    size: int = SIZE,
    min_side: float = MIN_SIDE,
) -> tuple[Image.Image, np.ndarray]:
    """Apply letterbox resizing and clip/filter xywh boxes into xyxy coordinates."""
    canvas, t = letterbox(sample["image"], size)
    raw = sample.get("objects", {}).get("bbox", [])
    b = np.array(raw, dtype=np.float32).reshape(-1, 4)
    if len(b) == 0:
        return canvas, b
    b[:, 2:] += b[:, :2]  # xywh -> xyxy
    b[:, [0, 2]] = b[:, [0, 2]].clip(0, t["w"]) * t["sx"] + t["px"]
    b[:, [1, 3]] = b[:, [1, 3]].clip(0, t["h"]) * t["sy"] + t["py"]
    keep = ((b[:, 2] - b[:, 0]) >= min_side) & ((b[:, 3] - b[:, 1]) >= min_side)
    return canvas, b[keep]


def _open_photo(photo: PhotoInput) -> Image.Image:
    if isinstance(photo, Image.Image):
        return ImageOps.exif_transpose(photo)
    with Image.open(photo) as opened:
        transposed = ImageOps.exif_transpose(opened)
        return transposed.copy()


def preprocess_photo(
    photo: PhotoInput,
    size: int = SIZE,
    export_size: int = EXPORT_SIZE,
) -> tuple[Image.Image, dict[str, float]]:
    """Preprocess an unlabeled shelf photo identically to exported training data.

    Applies EXIF orientation normalization, letterboxes at `export_size`, and
    resizes to `size` so pixel alignment matches the Dataset/DataLoader path.
    """
    img = _open_photo(photo)
    canvas, t = letterbox(img, export_size)
    if size != export_size:
        canvas = canvas.resize((size, size), Image.BILINEAR)
        scale_factor = size / export_size
        t.update({k: t[k] * scale_factor for k in ("sx", "sy", "px", "py")})
    return canvas, t


def boxes_to_original(boxes: Any, t: dict[str, float]) -> np.ndarray:
    """Map predicted xyxy boxes from the padded square back to original photo coordinates."""
    b = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    if len(b) == 0:
        return b
    b[:, [0, 2]] = ((b[:, [0, 2]] - t["px"]) / t["sx"]).clip(0, t["w"])
    b[:, [1, 3]] = ((b[:, [1, 3]] - t["py"]) / t["sy"]).clip(0, t["h"])
    return b


def to_yolo(boxes: Any, size: int = SIZE, class_id: int = 0) -> list[str]:
    """Convert xyxy pixel boxes into normalized YOLO label strings."""
    b = np.array(boxes, dtype=np.float32).reshape(-1, 4)
    return [
        f"{class_id} {(x1 + x2) / 2 / size:.6f} {(y1 + y2) / 2 / size:.6f} "
        f"{(x2 - x1) / size:.6f} {(y2 - y1) / size:.6f}"
        for x1, y1, x2, y2 in b
    ]


def from_yolo(lines: list[str], size: int = SIZE) -> np.ndarray:
    """Convert normalized YOLO label lines back into xyxy pixel coordinates."""
    if not lines:
        return np.empty((0, 4), dtype=np.float32)
    parsed = [line.split()[1:5] for line in lines if line.strip()]
    if not parsed:
        return np.empty((0, 4), dtype=np.float32)
    a = np.array(parsed, dtype=np.float32).reshape(-1, 4)
    return np.concatenate([a[:, :2] - a[:, 2:] / 2, a[:, :2] + a[:, 2:] / 2], axis=1) * size


def compute_image_stats(img: Image.Image) -> dict[str, float]:
    """Compute brightness, contrast, and edge-sharpness statistics for EDA & drift checks."""
    gray = img.convert("L").resize((256, 256), Image.BILINEAR)
    g = np.asarray(gray, dtype=np.float32)
    edges = np.asarray(gray.filter(ImageFilter.FIND_EDGES), dtype=np.float32)[2:-2, 2:-2]
    return {
        "brightness": float(g.mean()),
        "contrast": float(g.std()),
        "sharpness": float(edges.var()),
    }
