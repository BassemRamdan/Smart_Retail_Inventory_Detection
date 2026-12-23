"""Human-in-the-loop uncertain detection queue and ground-truth feedback recording."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def maybe_enqueue_for_review(
    queue_path: Path,
    prediction: dict[str, Any],
    event_id: str,
    filename: str | None = None,
    uncertain_share_alert: float = 0.30,
) -> bool:
    """Queue an image prediction for human review if uncertainty or empty-shelf flags spike."""
    conf_stats = prediction.get("confidence_stats", {})
    uncertain_share = float(conf_stats.get("uncertain_share", 0.0))
    needs_review = (
        uncertain_share >= uncertain_share_alert
        or prediction.get("stock_status") == "empty"
    )
    if not needs_review:
        return False

    queue_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "event_id": event_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "filename": filename or "upload",
        "total_count": prediction.get("total_count"),
        "uncertain_share": uncertain_share,
        "stock_status": prediction.get("stock_status"),
        "status": "pending_review",
    }
    with queue_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return True


def record_counting_feedback(
    feedback_path: Path,
    event_id: str,
    predicted_count: int,
    true_count: int,
    notes: str = "",
) -> dict[str, Any]:
    """Store true human-verified counts when labels arrive for live error tracking."""
    feedback_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "event_id": event_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "predicted_count": int(predicted_count),
        "true_count": int(true_count),
        "abs_error": abs(int(predicted_count) - int(true_count)),
        "notes": notes,
    }
    with feedback_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry
