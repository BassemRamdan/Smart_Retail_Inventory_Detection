"""Reads actual local checkpoint registry, training metadata, and evaluation reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _read_json_safe(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def build_model_info(
    cfg: dict[str, Any],
    model_loaded: bool,
    device: str | None,
    load_error: str | None,
    registry_path: Path = Path("models/registry.json"),
    shard0_eval_path: Path = Path("data/meta/evaluation_summary.json"),
    full_val_eval_path: Path = Path("data/meta_full/val_evaluation_summary.json"),
    full_test_eval_path: Path = Path("data/meta_full/test_evaluation_summary.json"),
    full_integrity_path: Path = Path("data/meta_full/dataset_integrity_report.json"),
) -> dict[str, Any]:
    """Assemble factual model metadata without fabricating unrun metrics."""
    registry = _read_json_safe(registry_path) or {}
    shard0_eval = _read_json_safe(shard0_eval_path)
    full_val = _read_json_safe(full_val_eval_path)
    full_test = _read_json_safe(full_test_eval_path)
    full_integrity = _read_json_safe(full_integrity_path)

    model_path = Path(str(cfg["model_path"]))
    checkpoint_exists = model_path.exists()
    checkpoint_size_mb = (
        round(model_path.stat().st_size / (1024 * 1024), 2) if checkpoint_exists else None
    )

    return {
        "active_model": {
            "architecture": "YOLO11s (Ultralytics)" if cfg["backend"] == "yolo" else "Faster R-CNN ResNet50-FPN v2",
            "backend": cfg["backend"],
            "model_version": cfg.get("model_version", "untracked"),
            "model_path": str(model_path),
            "checkpoint_exists": checkpoint_exists,
            "checkpoint_size_mb": checkpoint_size_mb,
            "model_loaded": model_loaded,
            "device": device or "cpu",
            "load_error": load_error,
            "image_size": int(cfg["image_size"]),
            "export_size": int(cfg["export_size"]),
            "conf_threshold": float(cfg["conf_threshold"]),
            "iou_threshold": float(cfg["iou_threshold"]),
            "max_det": int(cfg["max_det"]),
            "low_stock_threshold": int(cfg["counting"]["low_stock_threshold"]),
            "zone_count": int(cfg["counting"]["zone_count"]),
            "empty_gap_ratio": float(cfg["counting"]["empty_gap_ratio"]),
        },
        "registry": {
            "active_version": registry.get("active_version"),
            "rollback_version": registry.get("rollback_version"),
            "versions": registry.get("versions", []),
        },
        "evaluations": {
            "full_dataset": {
                "available": bool(full_val or full_test),
                "dataset_integrity": full_integrity.get("split") if full_integrity else None,
                "validation": full_val,
                "test": full_test,
            },
            "shard0_baseline": {
                "available": bool(shard0_eval),
                "validation": shard0_eval.get("val_summary")
                or ((shard0_eval.get("val_top5_grid") or [None])[0])
                if shard0_eval
                else None,
                "test_detection": shard0_eval.get("test_detection") if shard0_eval else None,
                "test_counting": shard0_eval.get("test_counting") if shard0_eval else None,
                "best_thresholds": shard0_eval.get("best_thresholds") if shard0_eval else None,
            },
        },
    }
