"""Unified detector inference wrapper supporting YOLO and Faster R-CNN."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.data.preprocessing import (
    EXPORT_SIZE,
    SIZE,
    PhotoInput,
    boxes_to_original,
    compute_image_stats,
    preprocess_photo,
)
from src.models.counting import filter_and_deduplicate, summarize_shelf_inventory


class ShelfDetector:
    """Runs consistent preprocessing, object detection, coordinate restoration, and counting."""

    def __init__(
        self,
        backend: str = "yolo",
        model_path: str | Path = "models/best.pt",
        image_size: int = SIZE,
        export_size: int = EXPORT_SIZE,
        max_det: int = 500,
        device: str | None = None,
        class_names: dict[int, str] | None = None,
        model_version: str = "untracked",
    ) -> None:
        self.backend = backend.lower()
        self.model_path = Path(model_path)
        self.image_size = int(image_size)
        self.export_size = int(export_size)
        self.max_det = int(max_det)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.class_names = class_names or {0: "object"}
        self.model_version = model_version
        self._model = self._load_model()

    def _load_model(self) -> Any:
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{self.model_path}'. "
                "Train a model in Milestone 2 or update MODEL_PATH / configs/inference.yaml."
            )

        if self.backend == "yolo":
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "ultralytics is not installed. Run `pip install ultralytics` to use YOLO."
                ) from exc
            return YOLO(str(self.model_path))

        if self.backend == "faster_rcnn":
            from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2

            model = fasterrcnn_resnet50_fpn_v2(
                weights=None,
                weights_backbone=None,
                num_classes=len(self.class_names) + 1,
                box_detections_per_img=self.max_det,
            )
            state = torch.load(self.model_path, map_location=self.device, weights_only=True)
            model.load_state_dict(state)
            model.to(self.device)
            model.eval()
            return model

        raise ValueError(f"Unsupported detector backend: {self.backend!r}")

    def _infer_square(
        self,
        canvas: Image.Image,
        conf_threshold: float,
        iou_threshold: float,
        max_det: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.backend == "yolo":
            results = self._model.predict(
                source=canvas,
                imgsz=self.image_size,
                conf=conf_threshold,
                iou=iou_threshold,
                max_det=max_det,
                device=self.device,
                verbose=False,
            )
            boxes_obj = results[0].boxes
            if boxes_obj is None or len(boxes_obj) == 0:
                return (
                    np.empty((0, 4), dtype=np.float32),
                    np.empty((0,), dtype=np.float32),
                    np.empty((0,), dtype=np.int64),
                )
            return (
                boxes_obj.xyxy.cpu().numpy().astype(np.float32),
                boxes_obj.conf.cpu().numpy().astype(np.float32),
                boxes_obj.cls.cpu().numpy().astype(np.int64),
            )

        tensor = (
            torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float() / 255.0
        ).to(self.device)
        with torch.no_grad():
            pred = self._model([tensor])[0]
        raw_labels = pred["labels"].cpu().numpy().astype(np.int64) - 1  # 1->0 for Faster R-CNN
        return (
            pred["boxes"].cpu().numpy().astype(np.float32),
            pred["scores"].cpu().numpy().astype(np.float32),
            np.clip(raw_labels, 0, None),
        )

    def predict(
        self,
        photo: PhotoInput,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.50,
        max_det: int | None = None,
        low_stock_threshold: int = 10,
        zone_count: int = 3,
        zone_low_stock_threshold: int = 3,
        empty_gap_ratio: float = 0.20,
        uncertain_conf_low: float = 0.20,
        uncertain_conf_high: float = 0.45,
    ) -> dict[str, Any]:
        """Preprocess image, run detection, map boxes back to original space, and count."""
        t0 = time.perf_counter()
        canvas, transform = preprocess_photo(
            photo, size=self.image_size, export_size=self.export_size
        )
        effective_max_det = max_det or self.max_det
        boxes_sq, scores, cls_ids = self._infer_square(
            canvas, conf_threshold, iou_threshold, effective_max_det
        )
        boxes_orig = boxes_to_original(boxes_sq, transform)
        detections = filter_and_deduplicate(
            boxes=boxes_orig,
            scores=scores,
            class_ids=cls_ids,
            class_names=self.class_names,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_det=effective_max_det,
        )
        summary = summarize_shelf_inventory(
            detections=detections,
            image_width=transform["w"],
            low_stock_threshold=low_stock_threshold,
            zone_count=zone_count,
            zone_low_stock_threshold=zone_low_stock_threshold,
            empty_gap_ratio=empty_gap_ratio,
            uncertain_conf_low=uncertain_conf_low,
            uncertain_conf_high=uncertain_conf_high,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        img_stats = compute_image_stats(canvas)
        return {
            "backend": self.backend,
            "model_version": self.model_version,
            "image_width": int(transform["w"]),
            "image_height": int(transform["h"]),
            "latency_ms": round(latency_ms, 2),
            "image_stats": {k: round(v, 3) for k, v in img_stats.items()},
            **summary,
        }
