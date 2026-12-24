"""Train a YOLO shelf-product detector using Ultralytics and log to MLflow."""

from __future__ import annotations

import argparse
import os
import re
import shutil
from pathlib import Path

from typing import Any

import yaml

from src.mlops.tracking import log_training_run, register_model_version


def sanitize_mlflow_metrics(raw_metrics: dict[str, Any]) -> dict[str, float]:
    """Replace characters disallowed by MLflow metric names (such as parentheses)."""
    cleaned: dict[str, float] = {}
    for k, v in raw_metrics.items():
        if isinstance(v, (int, float)):
            val = float(v)
            if val == val:  # filter NaN
                safe_key = re.sub(r"[^a-zA-Z0-9_.\- /:]", "_", str(k).strip())
                cleaned[safe_key] = val
    return cleaned


def train_yolo(
    data_yaml: Path,
    train_cfg_path: Path,
    mlflow_cfg_path: Path,
    model_weights: str | None = None,
    imgsz: int | None = None,
    epochs: int | None = None,
    batch: int | None = None,
    max_det: int | None = None,
    run_name: str | None = None,
) -> Path:
    """Train YOLO on SKU-110K `data.yaml`, copy best weights to `models/`, and log to MLflow."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("Install `ultralytics` (`pip install ultralytics`) before training YOLO.") from exc

    cfg = yaml.safe_load(train_cfg_path.read_text(encoding="utf-8"))
    yolo_cfg = cfg["yolo"]
    mlflow_cfg = yaml.safe_load(mlflow_cfg_path.read_text(encoding="utf-8"))

    weights = model_weights or yolo_cfg["model"]
    resolved_imgsz = imgsz or int(yolo_cfg["imgsz"])
    resolved_epochs = epochs or int(yolo_cfg["epochs"])
    resolved_batch = batch or int(yolo_cfg["batch"])
    resolved_max_det = max_det or int(yolo_cfg["max_det"])
    resolved_name = run_name or f"{yolo_cfg['name']}_{resolved_imgsz}"

    model = YOLO(weights)
    results = model.train(
        data=str(data_yaml),
        imgsz=resolved_imgsz,
        epochs=resolved_epochs,
        batch=resolved_batch,
        patience=int(yolo_cfg.get("patience", 15)),
        max_det=resolved_max_det,
        seed=int(cfg.get("seed", 42)),
        workers=2 if os.name == "nt" else 4,
        project=str(Path(yolo_cfg.get("project", "runs/detect")).resolve()),
        name=resolved_name,
        exist_ok=True,
    )

    save_dir = Path(results.save_dir)
    best_pt = save_dir / "weights" / "best.pt"
    dest_pt = Path("models") / f"{resolved_name}_best.pt"
    dest_pt.parent.mkdir(parents=True, exist_ok=True)
    if best_pt.exists():
        shutil.copy2(best_pt, dest_pt)

    metrics = sanitize_mlflow_metrics(getattr(results, "results_dict", {}))
    params = {
        "backend": "yolo",
        "base_weights": weights,
        "imgsz": resolved_imgsz,
        "epochs": resolved_epochs,
        "batch": resolved_batch,
        "max_det": resolved_max_det,
        "data_yaml": str(data_yaml),
    }
    run_id = log_training_run(
        tracking_uri=mlflow_cfg["tracking_uri"],
        experiment_name=mlflow_cfg["experiment_name"],
        run_name=resolved_name,
        params=params,
        metrics=metrics,
        artifacts=[p for p in (dest_pt, save_dir / "results.csv") if p.exists()],
    )
    register_model_version(
        registry_path=Path("models/registry.json"),
        version_id=resolved_name,
        backend="yolo",
        weights_path=dest_pt,
        mlflow_run_id=run_id,
        metrics=metrics,
        activate=True,
    )
    return dest_pt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO detector on SKU-110K.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/data.yaml"))
    parser.add_argument("--train-cfg", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--mlflow-cfg", type=Path, default=Path("configs/mlflow.yaml"))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--max-det", type=int, default=None)
    parser.add_argument("--name", type=str, default=None)
    args = parser.parse_args()

    out = train_yolo(
        data_yaml=args.data,
        train_cfg_path=args.train_cfg,
        mlflow_cfg_path=args.mlflow_cfg,
        model_weights=args.model,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        max_det=args.max_det,
        run_name=args.name,
    )
    print("Saved best YOLO weights to:", out)


if __name__ == "__main__":
    main()
