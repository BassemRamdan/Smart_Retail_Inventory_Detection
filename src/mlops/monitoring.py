"""Runtime inference monitoring logger and metrics summary (Milestone 4)."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def log_inference_event(
    log_path: Path,
    prediction: dict[str, Any],
    filename: str | None = None,
) -> dict[str, Any]:
    """Append structured telemetry for a single API inference call."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    event = {
        "event_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": filename or "upload",
        "backend": prediction.get("backend"),
        "model_version": prediction.get("model_version"),
        "latency_ms": prediction.get("latency_ms"),
        "total_count": prediction.get("total_count"),
        "counts_by_category": prediction.get("counts_by_category"),
        "is_low_stock": prediction.get("is_low_stock"),
        "stock_status": prediction.get("stock_status"),
        "confidence_stats": prediction.get("confidence_stats"),
        "image_stats": prediction.get("image_stats"),
    }
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event) + "\n")
    return event


def load_events(log_path: Path) -> list[dict[str, Any]]:
    """Read logged JSONL inference or feedback events, skipping blank or malformed lines."""
    if not log_path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def summarize_monitoring_metrics(log_path: Path, feedback_path: Path | None = None) -> dict[str, Any]:
    """Aggregate latency, confidence, class frequency, and delayed counting errors."""
    events = load_events(log_path)
    if not events:
        return {"total_requests": 0}

    latencies = [e["latency_ms"] for e in events if e.get("latency_ms") is not None]
    mean_confs = [
        e["confidence_stats"]["mean"]
        for e in events
        if e.get("confidence_stats") and e["confidence_stats"].get("mean") is not None
    ]
    low_stock_hits = sum(1 for e in events if e.get("is_low_stock"))

    summary: dict[str, Any] = {
        "total_requests": len(events),
        "low_stock_rate": round(low_stock_hits / len(events), 4),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2) if latencies else 0.0,
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0,
        "mean_confidence": round(float(np.mean(mean_confs)), 4) if mean_confs else 0.0,
    }

    if feedback_path and feedback_path.exists():
        feedback = load_events(feedback_path)
        errs = [
            abs(f["predicted_count"] - f["true_count"])
            for f in feedback
            if "predicted_count" in f and "true_count" in f
        ]
        summary["labeled_feedback_count"] = len(errs)
        summary["live_counting_mae"] = round(float(np.mean(errs)), 4) if errs else None

    return summary
