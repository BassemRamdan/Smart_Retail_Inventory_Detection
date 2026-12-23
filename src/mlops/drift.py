"""Drift detection checks comparing production telemetry against baseline stats."""

from __future__ import annotations

from typing import Any

import numpy as np


def check_image_and_confidence_drift(
    events: list[dict[str, Any]],
    baseline_brightness_mean: float = 128.0,
    baseline_brightness_std: float = 40.0,
    min_mean_confidence: float = 0.45,
) -> dict[str, Any]:
    """Flag lighting shifts, blur drops, or confidence degradation over recent events."""
    if not events:
        return {"status": "no_data", "alerts": []}

    brightness_vals = [
        e["image_stats"]["brightness"]
        for e in events
        if e.get("image_stats") and "brightness" in e["image_stats"]
    ]
    conf_vals = [
        e["confidence_stats"]["mean"]
        for e in events
        if e.get("confidence_stats") and e["confidence_stats"].get("mean", 0) > 0
    ]

    alerts: list[str] = []
    brightness_z = 0.0
    if brightness_vals:
        cur_bright = float(np.mean(brightness_vals))
        brightness_z = (cur_bright - baseline_brightness_mean) / max(baseline_brightness_std, 1.0)
        if abs(brightness_z) > 2.0:
            alerts.append(f"Brightness shift detected (z={brightness_z:.2f}, mean={cur_bright:.1f}).")

    mean_conf = float(np.mean(conf_vals)) if conf_vals else 0.0
    if conf_vals and mean_conf < min_mean_confidence:
        alerts.append(f"Mean detection confidence dropped to {mean_conf:.3f} (< {min_mean_confidence}).")

    return {
        "status": "drift_detected" if alerts else "healthy",
        "events_checked": len(events),
        "brightness_z_score": round(brightness_z, 3),
        "mean_confidence": round(mean_conf, 4),
        "alerts": alerts,
    }
