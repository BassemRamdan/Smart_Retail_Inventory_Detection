"""Unified inference, history persistence, alerts, monitoring, and model metadata service."""

from __future__ import annotations

import os
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from api.core.config import ALLOWED_IMAGE_EXTENSIONS, ALLOWED_PIL_FORMATS, load_inference_config
from api.core.exceptions import (
    EmptyUploadError,
    InvalidImageError,
    ModelNotReadyError,
    PayloadTooLargeError,
    RecordNotFoundError,
    UnsupportedMediaError,
)
from api.core.logging import get_logger
from api.services.history_store import HistoryStore
from api.services.model_metadata import build_model_info
from src.mlops.drift import check_image_and_confidence_drift
from src.mlops.monitoring import load_events, log_inference_event, summarize_monitoring_metrics
from src.mlops.review_queue import maybe_enqueue_for_review, record_counting_feedback
from src.models.detector import ShelfDetector

logger = get_logger("retail_vision.service")


class ShelfAnalysisService:
    """Coordinates model loading, image prediction, persistence, monitoring, and alerts."""

    def __init__(
        self,
        config_path: Path = Path("configs/inference.yaml"),
        detector: Any | None = None,
        monitoring_log_path: Path | None = None,
        review_queue_path: Path | None = None,
        feedback_log_path: Path | None = None,
        history_log_path: Path | None = None,
        history_images_dir: Path | None = None,
    ) -> None:
        self.config_path = config_path
        self.cfg = load_inference_config(config_path)
        self.monitoring_log_path = monitoring_log_path or Path(
            os.getenv("MONITORING_LOG_PATH", "logs/inference_events.jsonl")
        )
        base_log_dir = self.monitoring_log_path.parent
        self.review_queue_path = review_queue_path or Path(
            os.getenv("REVIEW_QUEUE_PATH", str(base_log_dir / "review_queue.jsonl"))
        )
        self.feedback_log_path = feedback_log_path or Path(
            os.getenv("FEEDBACK_LOG_PATH", str(base_log_dir / "feedback_events.jsonl"))
        )
        self.history_store = HistoryStore(
            history_log_path=history_log_path
            or Path(os.getenv("HISTORY_LOG_PATH", str(base_log_dir / "analysis_history.jsonl"))),
            images_dir=history_images_dir
            or Path(os.getenv("HISTORY_IMAGES_DIR", str(base_log_dir / "history_images"))),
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
                logger.info(
                    "Loaded detector backend=%s version=%s path=%s device=%s",
                    self.cfg["backend"],
                    self.cfg.get("model_version"),
                    self.cfg["model_path"],
                    getattr(self.detector, "device", "unknown"),
                )
            except Exception as exc:
                self.load_error = str(exc)
                logger.error("Failed to initialize detector: %s", exc)

    def health(self) -> dict[str, Any]:
        loaded = self.detector is not None
        return {
            "status": "ok" if loaded else "degraded",
            "model_loaded": loaded,
            "backend": self.cfg["backend"],
            "model_path": str(self.cfg["model_path"]),
            "model_version": str(self.cfg.get("model_version", "untracked")),
            "device": getattr(self.detector, "device", None) if loaded else None,
            "reason": self.load_error,
        }

    def validate_upload(
        self,
        image_bytes: bytes,
        filename: str | None = None,
        content_type: str | None = None,
    ) -> str:
        """Validate non-empty upload, size ceiling, extension/MIME, and image readability."""
        if not image_bytes:
            raise EmptyUploadError()

        max_bytes = int(self.cfg.get("max_upload_bytes", 25 * 1024 * 1024))
        if len(image_bytes) > max_bytes:
            raise PayloadTooLargeError(max_mb=max(1, max_bytes // (1024 * 1024)))

        if filename:
            ext = Path(filename).suffix.lower()
            if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
                raise UnsupportedMediaError(
                    f"Unsupported file extension '{ext}'. Accepted formats: JPEG, PNG, WEBP."
                )

        if content_type and content_type.startswith("text/"):
            raise UnsupportedMediaError(
                f"Unsupported media type '{content_type}'. Upload a valid shelf image (JPEG, PNG, WEBP)."
            )

        try:
            with Image.open(BytesIO(image_bytes)) as img:
                fmt = (img.format or "").upper()
                img.verify()
            with Image.open(BytesIO(image_bytes)) as img2:
                img2.load()
                if img2.width < 16 or img2.height < 16:
                    raise InvalidImageError(
                        f"Image dimensions ({img2.width}x{img2.height}) are too small (minimum 16x16)."
                    )
        except InvalidImageError:
            raise
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise InvalidImageError() from exc

        if fmt and fmt not in ALLOWED_PIL_FORMATS:
            raise UnsupportedMediaError(
                f"Unsupported image encoding '{fmt}'. Accepted formats: JPEG, PNG, WEBP."
            )
        return fmt or "JPEG"

    def analyze_bytes(
        self,
        image_bytes: bytes,
        filename: str | None = None,
        content_type: str | None = None,
        low_stock_threshold: int | None = None,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        max_det: int | None = None,
        zone_count: int | None = None,
    ) -> dict[str, Any]:
        """Validate upload, run detector once, persist telemetry/history, and return prediction."""
        if self.detector is None:
            raise ModelNotReadyError(self.load_error or "Detector model is not loaded.")

        img_format = self.validate_upload(image_bytes, filename=filename, content_type=content_type)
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
        effective_max_det = max_det if max_det is not None else int(self.cfg["max_det"])

        result = self.detector.predict(
            photo=BytesIO(image_bytes),
            conf_threshold=conf_threshold if conf_threshold is not None else float(self.cfg["conf_threshold"]),
            iou_threshold=iou_threshold if iou_threshold is not None else float(self.cfg["iou_threshold"]),
            max_det=effective_max_det,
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
        result["timestamp"] = event["timestamp"]
        result["filename"] = filename or "upload.jpg"
        result["queued_for_review"] = queued

        self.history_store.save_run(
            event_id=event["event_id"],
            filename=result["filename"],
            image_bytes=image_bytes,
            image_format=img_format,
            prediction=result,
        )
        logger.info(
            "Analyzed %s: total=%s status=%s latency_ms=%s",
            result["filename"],
            result["total_count"],
            result["stock_status"],
            result["latency_ms"],
        )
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
        reviews = load_events(self.review_queue_path)
        return {
            "summary": summary,
            "drift": drift,
            "review_queue": {
                "pending_count": len(reviews),
                "recent": list(reversed(reviews[-10:])),
            },
        }

    def list_history(self, limit: int = 50) -> list[dict[str, Any]]:
        return self.history_store.list_summaries(limit=limit)

    def get_history_detail(self, event_id: str) -> dict[str, Any]:
        rec = self.history_store.get_detail(event_id)
        if rec is None:
            raise RecordNotFoundError(f"Analysis run '{event_id}' not found.")
        return rec

    def get_history_image_path(self, event_id: str) -> Path:
        img_path = self.history_store.get_image_path(event_id)
        if img_path is None:
            raise RecordNotFoundError(f"Stored image for run '{event_id}' not found.")
        return img_path

    def list_alerts(self, limit: int = 100) -> list[dict[str, Any]]:
        return self.history_store.list_alerts(limit=limit)

    def model_info(self) -> dict[str, Any]:
        return build_model_info(
            cfg=self.cfg,
            model_loaded=self.detector is not None,
            device=getattr(self.detector, "device", None) if self.detector is not None else None,
            load_error=self.load_error,
        )
