"""Inference service wiring config, detector, monitoring, and review queue."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
from typing import Any

import yaml

from src.mlops.drift import check_image_and_confidence_drift
from src.mlops.monitoring import load_events, log_inference_event, summarize_monitoring_metrics
from src.mlops.review_queue import maybe_enqueue_for_review, record_counting_feedback
from src.models.detector import ShelfDetector


def load_inference_config(config_path: Path = Path("configs/inference.yaml")) -> dict[str, Any]:
    """Load `configs/inference.yaml` and apply environment variable overrides."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if os.getenv("DETECTOR_BACKEND"):
        cfg["backend"] = os.environ["DETECTOR_BACKEND"]
    if os.getenv("MODEL_PATH"):
        cfg["model_path"] = os.environ["MODEL_PATH"]
    if os.getenv("IMAGE_SIZE"):
        cfg["image_size"] = int(os.environ["IMAGE_SIZE"])
    if os.getenv("CONF_THRESHOLD"):
        cfg["conf_threshold"] = float(os.environ["CONF_THRESHOLD"])
    if os.getenv("IOU_THRESHOLD"):
        cfg["iou_threshold"] = float(os.environ["IOU_THRESHOLD"])
    if os.getenv("MAX_DET"):
        cfg["max_det"] = int(os.environ["MAX_DET"])
    if os.getenv("LOW_STOCK_THRESHOLD"):
        cfg["counting"]["low_stock_threshold"] = int(os.environ["LOW_STOCK_THRESHOLD"])
    return cfg


class ShelfAnalysisService:
    """Coordinates model loading, image prediction, telemetry logging, and review queuing."""

    def __init__(
        self,
        config_path: Path = Path("configs/inference.yaml"),
        detector: Any | None = None,
        monitoring_log_path: Path | None = None,
        review_queue_path: Path | None = None,
        feedback_log_path: Path | None = None,
    ) -> None:
        self.cfg = load_inference_config(config_path)
        self.monitoring_log_path = monitoring_log_path or Path(
            os.getenv("MONITORING_LOG_PATH", "logs/inference_events.jsonl")
        )
        self.review_queue_path = review_queue_path or Path(
            os.getenv("REVIEW_QUEUE_PATH", "logs/review_queue.jsonl")
        )
        self.feedback_log_path = feedback_log_path or Path(
            os.getenv("FEEDBACK_LOG_PATH", "logs/feedback_events.jsonl")
        )

        self.detector = detector
        self.load_error: str | None = None
        if self.detector is None:
            try:
                self.detector = ShelfDetector(
                    backend=self.cfg["backend"],
                    model_path=self.cfg["model_path"],
                    image_size=int(self.cfg["image_size"]),
                    export_size=int(self.cfg["export_size"]),
                    max_det=int(self.cfg["max_det"]),
                    model_version=str(self.cfg.get("model_version", "untracked")),
                )
            except Exception as exc:
                self.load_error = str(exc)

    def health(self) -> dict[str, Any]:
        loaded = self.detector is not None
        return {
            "status": "ok" if loaded else "degraded",
            "model_loaded": loaded,
            "backend": self.cfg["backend"],
            "model_path": str(self.cfg["model_path"]),
            "reason": self.load_error,
        }

    def analyze_bytes(
        self,
        image_bytes: bytes,
        filename: str | None = None,
        low_stock_threshold: int | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        zone_count: int | None = None,
    ) -> dict[str, Any]:
        if self.detector is None:
            raise RuntimeError(self.load_error or "Detector model is not loaded.")

        counting_cfg = self.cfg["counting"]
        mlops_cfg = self.cfg["mlops"]
        effective_low = (
            low_stock_threshold
            if low_stock_threshold is not None
            else int(counting_cfg["low_stock_threshold"])
        )
        effective_zones = zone_count if zone_count is not None else int(counting_cfg["zone_count"])
        base_zone_low = int(counting_cfg["zone_low_stock_threshold"])
        effective_zone_low = max(base_zone_low, (effective_low + effective_zones - 1) // effective_zones)

        result = self.detector.predict(
            photo=BytesIO(image_bytes),
            conf_threshold=conf_threshold if conf_threshold is not None else float(self.cfg["conf_threshold"]),
            iou_threshold=iou_threshold if iou_threshold is not None else float(self.cfg["iou_threshold"]),
            max_det=int(self.cfg["max_det"]),
            low_stock_threshold=effective_low,
            zone_count=effective_zones,
            zone_low_stock_threshold=effective_zone_low,
            empty_gap_ratio=float(counting_cfg["empty_gap_ratio"]),
            uncertain_conf_low=float(mlops_cfg["uncertain_conf_low"]),
            uncertain_conf_high=float(mlops_cfg["uncertain_conf_high"]),
        )
        event = log_inference_event(self.monitoring_log_path, result, filename=filename)
        queued = maybe_enqueue_for_review(
            self.review_queue_path,
            result,
            event_id=event["event_id"],
            filename=filename,
            uncertain_share_alert=float(mlops_cfg["uncertain_share_alert"]),
        )
        result["event_id"] = event["event_id"]
        result["queued_for_review"] = queued
        return result

    def record_feedback(
        self,
        event_id: str,
        predicted_count: int,
        true_count: int,
        notes: str = "",
    ) -> dict[str, Any]:
        entry = record_counting_feedback(
            self.feedback_log_path,
            event_id=event_id,
            predicted_count=predicted_count,
            true_count=true_count,
            notes=notes,
        )
        return {"event_id": entry["event_id"], "abs_error": entry["abs_error"], "recorded": True}

    def monitoring_report(self) -> dict[str, Any]:
        summary = summarize_monitoring_metrics(self.monitoring_log_path, self.feedback_log_path)
        drift = check_image_and_confidence_drift(load_events(self.monitoring_log_path))
        return {"summary": summary, "drift": drift}
