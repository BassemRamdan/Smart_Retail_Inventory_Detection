"""JSONL + local image persistence for Analysis History and derived Low-Stock Alerts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_EXT_MAP = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}


class HistoryStore:
    """Persist inference runs, bounding boxes, and uploaded images for interactive inspection."""

    def __init__(self, history_log_path: Path, images_dir: Path, max_entries: int = 200) -> None:
        self.history_log_path = history_log_path
        self.images_dir = images_dir
        self.max_entries = max_entries

    def save_run(
        self,
        event_id: str,
        filename: str,
        image_bytes: bytes,
        image_format: str | None,
        prediction: dict[str, Any],
    ) -> dict[str, Any]:
        """Store prediction record and image copy on disk, returning the serialized entry."""
        self.history_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)

        ext = _EXT_MAP.get((image_format or "").upper()) or Path(filename).suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
            ext = ".jpg"
        stored_name = f"{event_id}{ext}"
        stored_path = self.images_dir / stored_name
        stored_path.write_bytes(image_bytes)

        timestamp = datetime.now(timezone.utc).isoformat()
        zones = prediction.get("zones", [])
        low_thresh = int(prediction.get("low_stock_threshold", 10))
        zone_count = max(1, len(zones))
        zone_thresh = max(3, (low_thresh + zone_count - 1) // zone_count)

        record = {
            "event_id": event_id,
            "timestamp": timestamp,
            "filename": filename or "upload.jpg",
            "image_file": stored_name,
            "backend": prediction.get("backend"),
            "model_version": prediction.get("model_version"),
            "image_width": prediction.get("image_width"),
            "image_height": prediction.get("image_height"),
            "latency_ms": prediction.get("latency_ms"),
            "total_count": prediction.get("total_count"),
            "counts_by_category": prediction.get("counts_by_category", {}),
            "low_stock_threshold": low_thresh,
            "zone_threshold": zone_thresh,
            "is_low_stock": bool(prediction.get("is_low_stock", False)),
            "stock_status": prediction.get("stock_status", "ok"),
            "flagged_zones": prediction.get("flagged_zones", []),
            "zones": zones,
            "confidence_stats": prediction.get("confidence_stats", {}),
            "detections": prediction.get("detections", []),
            "queued_for_review": bool(prediction.get("queued_for_review", False)),
        }
        with self.history_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    def _load_all(self) -> list[dict[str, Any]]:
        if not self.history_log_path.exists():
            return []
        entries: list[dict[str, Any]] = []
        for raw in self.history_log_path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            try:
                entries.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        entries.reverse()
        return entries

    def list_summaries(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return newest-first history summaries (without heavy full detection box lists)."""
        records = self._load_all()[: max(1, min(limit, self.max_entries))]
        summaries: list[dict[str, Any]] = []
        for rec in records:
            img_name = rec.get("image_file")
            has_img = bool(img_name and (self.images_dir / img_name).is_file())
            conf_stats = rec.get("confidence_stats") or {}
            summaries.append(
                {
                    "event_id": rec["event_id"],
                    "timestamp": rec.get("timestamp", ""),
                    "filename": rec.get("filename", "upload"),
                    "total_count": int(rec.get("total_count", 0)),
                    "low_stock_threshold": int(rec.get("low_stock_threshold", 10)),
                    "zone_threshold": int(rec.get("zone_threshold", 3)),
                    "stock_status": rec.get("stock_status", "ok"),
                    "is_low_stock": bool(rec.get("is_low_stock", False)),
                    "flagged_zones": rec.get("flagged_zones", []),
                    "zones": rec.get("zones", []),
                    "latency_ms": float(rec.get("latency_ms", 0.0)),
                    "mean_confidence": float(conf_stats.get("mean", 0.0)),
                    "model_version": rec.get("model_version", ""),
                    "has_image": has_img,
                }
            )
        return summaries

    def get_detail(self, event_id: str) -> dict[str, Any] | None:
        """Return full persisted analysis payload (including boxes & zones) for `event_id`."""
        for rec in self._load_all():
            if rec.get("event_id") == event_id:
                img_name = rec.get("image_file")
                rec["has_image"] = bool(img_name and (self.images_dir / img_name).is_file())
                return rec
        return None

    def get_image_path(self, event_id: str) -> Path | None:
        """Return verified stored image path for `event_id` inside `images_dir`."""
        rec = self.get_detail(event_id)
        if not rec:
            return None
        img_name = Path(str(rec.get("image_file", ""))).name
        if not img_name:
            return None
        resolved = (self.images_dir / img_name).resolve()
        if resolved.parent != self.images_dir.resolve() or not resolved.is_file():
            return None
        return resolved

    def list_alerts(self, limit: int = 100) -> list[dict[str, Any]]:
        """Derive real low-stock, empty-zone, and gap alerts from persisted history."""
        records = self._load_all()
        alerts: list[dict[str, Any]] = []
        for rec in records:
            zone_thresh = int(rec.get("zone_threshold", 3))
            low_thresh = int(rec.get("low_stock_threshold", 10))
            for z in rec.get("zones", []):
                count = int(z.get("count", 0))
                is_low = bool(z.get("is_low_stock"))
                has_gap = bool(z.get("has_empty_gap"))
                if not (count == 0 or is_low or has_gap):
                    continue
                if count == 0:
                    severity = "critical"
                    reason = "No visible products detected in zone"
                elif is_low and has_gap:
                    severity = "high"
                    reason = f"Low count ({count} < {zone_thresh}) & empty gap ({float(z.get('max_gap_ratio', 0))*100:.1f}%)"
                elif is_low:
                    severity = "medium"
                    reason = f"Low visible count ({count} < {zone_thresh})"
                else:
                    severity = "low"
                    reason = f"Horizontal shelf gap detected ({float(z.get('max_gap_ratio', 0))*100:.1f}%)"
                alerts.append(
                    {
                        "event_id": rec["event_id"],
                        "timestamp": rec.get("timestamp", ""),
                        "image_reference": rec.get("filename", "upload"),
                        "zone_name": z.get("zone_name", "Zone"),
                        "detected_count": count,
                        "configured_threshold": zone_thresh,
                        "total_threshold": low_thresh,
                        "max_gap_ratio": float(z.get("max_gap_ratio", 0.0)),
                        "severity": severity,
                        "reason": reason,
                    }
                )
                if len(alerts) >= limit:
                    return alerts
        return alerts
