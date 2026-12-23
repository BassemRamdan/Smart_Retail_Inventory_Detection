"""Tests for model registry versioning, rollback, and pipeline module imports."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.mlops.tracking import log_training_run, register_model_version, rollback_active_version
from src.models.train_yolo import sanitize_mlflow_metrics


def test_log_training_run_with_local_file_uri(tmp_path: Path) -> None:
    metrics = sanitize_mlflow_metrics(
        {"metrics/precision(B)": 0.88, "metrics/mAP50-95(B)": 0.51, "bad_nan": float("nan")}
    )
    assert "metrics/precision_B_" in metrics
    assert "bad_nan" not in metrics
    run_id = log_training_run(
        tracking_uri=f"file:{(tmp_path / 'mlruns').as_posix()}",
        experiment_name="unit-test-exp",
        run_name="smoke",
        params={"imgsz": 640},
        metrics=metrics,
    )
    assert isinstance(run_id, str) and len(run_id) > 0


def test_registry_versioning_and_rollback(tmp_path: Path) -> None:
    reg_path = tmp_path / "registry.json"
    w1 = tmp_path / "v1.pt"
    w2 = tmp_path / "v2.pt"
    w1.write_bytes(b"v1")
    w2.write_bytes(b"v2")

    register_model_version(reg_path, "v1", "yolo", w1, "run1", {"map_50": 0.72}, activate=True)
    reg = register_model_version(reg_path, "v2", "yolo", w2, "run2", {"map_50": 0.78}, activate=True)
    assert reg["active_version"] == "v2"
    assert reg["rollback_version"] == "v1"

    rolled = rollback_active_version(reg_path)
    assert rolled["active_version"] == "v1"
    assert rolled["rollback_version"] == "v2"


    reg_empty = tmp_path / "empty_registry.json"
    register_model_version(reg_empty, "v1", "yolo", w1, "run1", {"map_50": 0.72}, activate=True)
    with pytest.raises(ValueError, match="No rollback_version"):
        rollback_active_version(reg_empty)


def test_training_and_milestone1_modules_import_cleanly() -> None:
    for mod in (
        "src.data.run_milestone1",
        "src.data.eda",
        "src.models.detector",
        "src.models.train_yolo",
        "src.models.train_faster_rcnn",
    ):
        assert importlib.import_module(mod) is not None
