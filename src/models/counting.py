"""Counting, NMS post-processing, shelf-zone analysis, and low-stock alerting."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class Detection:
    """Single detected shelf item in original image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    label: str = "object"

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0


@dataclass
class ZoneStatus:
    """Occupancy summary for one horizontal shelf zone."""

    zone_index: int
    zone_name: str
    x_start: float
    x_end: float
    count: int
    is_low_stock: bool
    has_empty_gap: bool
    max_gap_ratio: float


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between two `(N, 4)` and `(M, 4)` xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ix1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    iy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    ix2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    iy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-6)


def nms_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.50,
) -> np.ndarray:
    """Run greedy Non-Maximum Suppression and return indices to keep."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)

    order = np.argsort(-scores)
    keep: list[int] = []
    areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])

    while len(order) > 0:
        i = int(order[0])
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        order = rest[iou <= iou_threshold]

    return np.array(keep, dtype=np.int64)


def filter_and_deduplicate(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray | None = None,
    class_names: dict[int, str] | None = None,
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    max_det: int = 500,
) -> list[Detection]:
    """Filter raw model boxes by confidence, apply NMS, and cap at `max_det`."""
    boxes_arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores_arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes_arr) == 0:
        return []

    if class_ids is None:
        cls_arr = np.zeros(len(boxes_arr), dtype=np.int64)
    else:
        cls_arr = np.asarray(class_ids, dtype=np.int64).reshape(-1)

    mask = scores_arr >= conf_threshold
    boxes_arr, scores_arr, cls_arr = boxes_arr[mask], scores_arr[mask], cls_arr[mask]
    if len(boxes_arr) == 0:
        return []

    keep = nms_boxes(boxes_arr, scores_arr, iou_threshold=iou_threshold)[:max_det]
    names = class_names or {0: "object"}
    return [
        Detection(
            x1=float(boxes_arr[k, 0]),
            y1=float(boxes_arr[k, 1]),
            x2=float(boxes_arr[k, 2]),
            y2=float(boxes_arr[k, 3]),
            confidence=float(scores_arr[k]),
            class_id=int(cls_arr[k]),
            label=names.get(int(cls_arr[k]), str(int(cls_arr[k]))),
        )
        for k in keep
    ]


def _zone_label(index: int, total: int) -> str:
    if total == 3:
        return ("Left", "Center", "Right")[index]
    return f"Zone {index + 1}"


def analyze_shelf_zones(
    detections: list[Detection],
    image_width: float,
    zone_count: int = 3,
    zone_low_stock_threshold: int = 3,
    empty_gap_ratio: float = 0.20,
) -> list[ZoneStatus]:
    """Split shelf horizontally into zones and flag low-stock or wide empty gaps."""
    width = max(float(image_width), 1.0)
    zone_count = max(1, int(zone_count))
    zone_width = width / zone_count
    zones: list[ZoneStatus] = []

    for z in range(zone_count):
        x_start = z * zone_width
        x_end = (z + 1) * zone_width
        in_zone = [
            d
            for d in detections
            if (x_start <= d.cx < x_end) or (z == zone_count - 1 and d.cx == x_end)
        ]

        if not in_zone:
            max_gap = zone_width
        else:
            sorted_x = sorted(in_zone, key=lambda d: d.x1)
            gaps = [max(0.0, sorted_x[0].x1 - x_start)]
            for left_box, right_box in zip(sorted_x, sorted_x[1:]):
                gaps.append(max(0.0, right_box.x1 - left_box.x2))
            gaps.append(max(0.0, x_end - sorted_x[-1].x2))
            max_gap = max(gaps)

        max_gap_ratio = float(max_gap / width)
        count = len(in_zone)
        zones.append(
            ZoneStatus(
                zone_index=z,
                zone_name=_zone_label(z, zone_count),
                x_start=round(x_start, 2),
                x_end=round(x_end, 2),
                count=count,
                is_low_stock=count < zone_low_stock_threshold,
                has_empty_gap=max_gap_ratio >= empty_gap_ratio,
                max_gap_ratio=round(max_gap_ratio, 4),
            )
        )
    return zones


def summarize_shelf_inventory(
    detections: list[Detection],
    image_width: float,
    low_stock_threshold: int = 10,
    zone_count: int = 3,
    zone_low_stock_threshold: int = 3,
    empty_gap_ratio: float = 0.20,
    uncertain_conf_low: float = 0.20,
    uncertain_conf_high: float = 0.45,
) -> dict[str, Any]:
    """Produce visible product counts, category totals, low-stock flags, and confidence stats."""
    total_count = len(detections)
    counts_by_category = dict(Counter(d.label for d in detections))
    if not counts_by_category:
        counts_by_category = {"object": 0}

    is_low_stock = total_count < low_stock_threshold
    if total_count == 0:
        stock_status = "empty"
    elif is_low_stock:
        stock_status = "low"
    else:
        stock_status = "ok"

    zones = analyze_shelf_zones(
        detections=detections,
        image_width=image_width,
        zone_count=zone_count,
        zone_low_stock_threshold=zone_low_stock_threshold,
        empty_gap_ratio=empty_gap_ratio,
    )
    flagged_zones = [
        z.zone_name for z in zones if z.is_low_stock or z.has_empty_gap
    ]

    confs = [d.confidence for d in detections]
    uncertain_count = sum(uncertain_conf_low <= c <= uncertain_conf_high for c in confs)
    uncertain_share = float(uncertain_count / total_count) if total_count else 0.0

    return {
        "total_count": total_count,
        "counts_by_category": counts_by_category,
        "low_stock_threshold": low_stock_threshold,
        "is_low_stock": is_low_stock,
        "stock_status": stock_status,
        "flagged_zones": flagged_zones,
        "zones": [asdict(z) for z in zones],
        "confidence_stats": {
            "mean": round(float(np.mean(confs)), 4) if confs else 0.0,
            "min": round(float(np.min(confs)), 4) if confs else 0.0,
            "max": round(float(np.max(confs)), 4) if confs else 0.0,
            "uncertain_count": uncertain_count,
            "uncertain_share": round(uncertain_share, 4),
        },
        "detections": [asdict(d) for d in detections],
    }
