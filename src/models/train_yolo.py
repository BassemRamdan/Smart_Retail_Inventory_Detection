"""Train a YOLO shelf-product detector with atomic checkpointing, resume, and MLflow logging."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import torch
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


def is_valid_yolo_checkpoint(ckpt_path: Path) -> bool:
    """Return True if `ckpt_path` exists, is non-empty, and is a valid zip/PyTorch archive."""
    return ckpt_path.exists() and ckpt_path.is_file() and ckpt_path.stat().st_size > 0 and zipfile.is_zipfile(ckpt_path)


def inspect_checkpoint(ckpt_path: Path) -> dict[str, Any]:
    """Inspect an Ultralytics checkpoint without mutating it.

    Ultralytics sets `epoch = -1` once training reaches the configured total epochs,
    and sets `0 <= epoch < total_epochs - 1` (0-indexed last completed epoch) for
    interrupted runs.
    """
    if not is_valid_yolo_checkpoint(ckpt_path):
        raise FileNotFoundError(f"Invalid or missing YOLO checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_epoch = int(ckpt.get("epoch", -1))
    train_args = ckpt.get("train_args", {}) or {}
    target_epochs = int(train_args.get("epochs", 0) or 0)
    is_finished = raw_epoch < 0
    completed_epochs = target_epochs if is_finished else raw_epoch + 1
    next_epoch = None if is_finished else completed_epochs + 1
    return {
        "checkpoint": str(ckpt_path),
        "raw_epoch_index": raw_epoch,
        "completed_epochs": completed_epochs,
        "target_epochs": target_epochs,
        "next_epoch": next_epoch,
        "is_finished": is_finished,
        "best_fitness": float(ckpt.get("best_fitness", 0.0) or 0.0),
    }


def atomic_backup_file(
    src: Path,
    dst: Path,
    rolling_backup: Path | None = None,
    require_zip_pt: bool = False,
) -> bool:
    """Atomically copy `src` to `dst`, never overwriting a valid destination with an invalid file."""
    if not src.exists() or not src.is_file() or src.stat().st_size == 0:
        return False
    if require_zip_pt and not zipfile.is_zipfile(src):
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp_dst)
    if require_zip_pt and not zipfile.is_zipfile(tmp_dst):
        tmp_dst.unlink(missing_ok=True)
        return False

    if dst.exists() and rolling_backup is not None:
        rolling_ok = (not require_zip_pt) or zipfile.is_zipfile(dst)
        if dst.stat().st_size > 0 and rolling_ok:
            rolling_backup.parent.mkdir(parents=True, exist_ok=True)
            rolling_tmp = rolling_backup.with_name(f".{rolling_backup.name}.tmp")
            shutil.copy2(dst, rolling_tmp)
            os.replace(rolling_tmp, rolling_backup)

    os.replace(tmp_dst, dst)
    return True


def sync_run_artifacts(save_dir: Path, backup_dir: Path) -> None:
    """Sync checkpoints, logs, config, and plots from `save_dir` to `backup_dir` safely."""
    weights_src = save_dir / "weights"
    weights_dst = backup_dir / "weights"
    rolling_dir = backup_dir / "weights_prev"

    for name in ("last.pt", "best.pt"):
        src_pt = weights_src / name
        dst_pt = weights_dst / name
        if src_pt.exists():
            if name == "last.pt" and is_valid_yolo_checkpoint(dst_pt) and is_valid_yolo_checkpoint(src_pt):
                src_info = inspect_checkpoint(src_pt)
                dst_info = inspect_checkpoint(dst_pt)
                if not src_info["is_finished"] and not dst_info["is_finished"]:
                    if src_info["completed_epochs"] < dst_info["completed_epochs"]:
                        continue  # Never regress an existing newer backup
            atomic_backup_file(src_pt, dst_pt, rolling_backup=rolling_dir / name, require_zip_pt=True)

    for epoch_pt in weights_src.glob("epoch*.pt"):
        atomic_backup_file(epoch_pt, weights_dst / epoch_pt.name, require_zip_pt=True)

    for fname in ("results.csv", "args.yaml"):
        src_f = save_dir / fname
        if src_f.exists():
            atomic_backup_file(src_f, backup_dir / fname, rolling_backup=rolling_dir / fname)

    for plot_f in save_dir.glob("*.png"):
        atomic_backup_file(plot_f, backup_dir / plot_f.name)


def restore_run_from_backup(backup_dir: Path, save_dir: Path) -> Path | None:
    """Restore `weights/last.pt`, `best.pt`, `results.csv`, and `args.yaml` into `save_dir` if newer."""
    backup_last = backup_dir / "weights" / "last.pt"
    prev_last = backup_dir / "weights_prev" / "last.pt"
    candidate = backup_last if is_valid_yolo_checkpoint(backup_last) else (
        prev_last if is_valid_yolo_checkpoint(prev_last) else None
    )
    local_last = save_dir / "weights" / "last.pt"

    if candidate is None:
        return local_last if is_valid_yolo_checkpoint(local_last) else None

    use_backup = True
    if is_valid_yolo_checkpoint(local_last):
        local_info = inspect_checkpoint(local_last)
        back_info = inspect_checkpoint(candidate)
        if local_info["is_finished"] or (
            not back_info["is_finished"] and local_info["completed_epochs"] >= back_info["completed_epochs"]
        ):
            use_backup = False

    if use_backup:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "weights").mkdir(parents=True, exist_ok=True)
        atomic_backup_file(candidate, local_last, require_zip_pt=True)
        if is_valid_yolo_checkpoint(backup_dir / "weights" / "best.pt"):
            atomic_backup_file(backup_dir / "weights" / "best.pt", save_dir / "weights" / "best.pt", require_zip_pt=True)
        for fname in ("results.csv", "args.yaml"):
            if (backup_dir / fname).exists():
                atomic_backup_file(backup_dir / fname, save_dir / fname)
        return local_last
    return local_last


def extract_val_losses(results_csv: Path) -> dict[str, float]:
    """Extract validation losses, best epoch, and total epochs from Ultralytics `results.csv`."""
    if not results_csv.exists():
        return {}
    df = pd.read_csv(results_csv)
    if len(df) == 0:
        return {}
    df.columns = [c.strip() for c in df.columns]

    out: dict[str, float] = {"epochs_completed": float(len(df))}
    last = df.iloc[-1]
    loss_cols = [c for c in ("val/box_loss", "val/cls_loss", "val/dfl_loss") if c in df.columns]
    for col in loss_cols:
        out[f"final_{col}"] = round(float(last[col]), 5)
    if loss_cols:
        out["final_val_total_loss"] = round(float(sum(last[c] for c in loss_cols)), 5)

    score_col = "metrics/mAP50-95(B)" if "metrics/mAP50-95(B)" in df.columns else None
    if score_col:
        best_idx = int(df[score_col].astype(float).idxmax())
        best_row = df.iloc[best_idx]
        if "epoch" in df.columns:
            out["best_epoch"] = float(best_row["epoch"])
        for col in loss_cols:
            out[f"best_{col}"] = round(float(best_row[col]), 5)
        if loss_cols:
            out["best_val_total_loss"] = round(float(sum(best_row[c] for c in loss_cols)), 5)
    return out


def _collect_run_artifacts(dest_pt: Path, last_pt: Path, save_dir: Path) -> list[Path]:
    artifacts: list[Path] = []
    for p in (dest_pt, last_pt, save_dir / "results.csv", save_dir / "args.yaml"):
        if p.exists():
            artifacts.append(p)
    for png in sorted(save_dir.glob("*.png")):
        if png.name.startswith(
            ("results", "confusion_matrix", "BoxPR_curve", "PR_curve", "BoxF1_curve", "F1_curve", "BoxP_curve", "BoxR_curve", "val_batch")
        ):
            artifacts.append(png)
    return artifacts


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
    save_period: int | None = None,
    amp: bool | None = None,
    resume: bool = False,
    resume_from: Path | None = None,
    models_dir: Path = Path("models"),
    registry_path: Path = Path("models/registry.json"),
    drive_backup_dir: Path | None = None,
    disable_ultralytics_mlflow: bool = True,
    device: str | None = None,
    workers: int | None = None,
) -> Path:
    """Train or resume YOLO on SKU-110K `data.yaml`, preserving `best.pt`, `last.pt`, and MLflow logs."""
    try:
        from ultralytics import YOLO, settings
    except ImportError as exc:
        raise ImportError("Install `ultralytics` (`pip install ultralytics`) before training YOLO.") from exc

    if disable_ultralytics_mlflow:
        settings.update({"mlflow": False})

    cfg = yaml.safe_load(train_cfg_path.read_text(encoding="utf-8"))
    yolo_cfg = cfg["yolo"]
    mlflow_cfg = yaml.safe_load(mlflow_cfg_path.read_text(encoding="utf-8"))

    weights = model_weights or yolo_cfg["model"]
    resolved_imgsz = imgsz or int(yolo_cfg["imgsz"])
    resolved_epochs = epochs or int(yolo_cfg["epochs"])
    resolved_batch = batch or int(yolo_cfg["batch"])
    resolved_max_det = max_det or int(yolo_cfg["max_det"])
    base_cfg_name = str(yolo_cfg["name"])
    default_name = (
        base_cfg_name
        if base_cfg_name.endswith(f"_{resolved_imgsz}")
        else f"{base_cfg_name}_{resolved_imgsz}"
    )
    resolved_name = run_name or default_name
    resolved_save_period = save_period if save_period is not None else int(yolo_cfg.get("save_period", -1))
    resolved_amp = bool(amp if amp is not None else yolo_cfg.get("amp", True))
    resolved_workers = workers if workers is not None else (2 if os.name == "nt" else 4)
    project_dir = Path(yolo_cfg.get("project", "runs/detect")).resolve()
    save_dir = project_dir / resolved_name

    resume_ckpt: Path | None = None
    already_finished = False
    if resume_from is not None:
        resume_ckpt = resume_from
    elif resume:
        if drive_backup_dir is not None:
            resume_ckpt = restore_run_from_backup(drive_backup_dir, save_dir)
        elif is_valid_yolo_checkpoint(save_dir / "weights" / "last.pt"):
            resume_ckpt = save_dir / "weights" / "last.pt"

    if resume_ckpt is not None:
        ckpt_info = inspect_checkpoint(resume_ckpt)
        if ckpt_info["is_finished"]:
            already_finished = True
            print(
                f"Checkpoint {resume_ckpt} already finished ({ckpt_info['completed_epochs']} epochs); skipping retrain."
            )

    results_dict: dict[str, Any] = {}
    if not already_finished:
        if resume_ckpt is not None:
            model = YOLO(str(resume_ckpt))
            resume_arg: Any = str(resume_ckpt)
        else:
            model = YOLO(weights)
            resume_arg = False

        if drive_backup_dir is not None:
            def _on_fit_epoch_end(trainer: Any) -> None:
                sync_run_artifacts(Path(trainer.save_dir), drive_backup_dir)

            model.add_callback("on_fit_epoch_end", _on_fit_epoch_end)

        train_kwargs: dict[str, Any] = {
            "data": str(data_yaml),
            "imgsz": resolved_imgsz,
            "epochs": resolved_epochs,
            "batch": resolved_batch,
            "patience": int(yolo_cfg.get("patience", 15)),
            "max_det": resolved_max_det,
            "save_period": resolved_save_period,
            "amp": resolved_amp,
            "seed": int(cfg.get("seed", 42)),
            "workers": resolved_workers,
            "project": str(project_dir),
            "name": resolved_name,
            "exist_ok": True,
            "plots": True,
        }
        if resume_arg:
            train_kwargs["resume"] = resume_arg
        if device is not None:
            train_kwargs["device"] = device
        for aug_key in ("flipud", "fliplr", "hsv_h", "hsv_s", "hsv_v", "mosaic", "close_mosaic"):
            if aug_key in yolo_cfg:
                train_kwargs[aug_key] = float(yolo_cfg[aug_key]) if isinstance(yolo_cfg[aug_key], float) else int(yolo_cfg[aug_key])

        res = model.train(**train_kwargs)
        save_dir = Path(res.save_dir)
        results_dict = getattr(res, "results_dict", {}) or {}
    elif (save_dir / "results.csv").exists():
        df_csv = pd.read_csv(save_dir / "results.csv")
        df_csv.columns = [c.strip() for c in df_csv.columns]
        if len(df_csv):
            results_dict = df_csv.iloc[-1].to_dict()

    if drive_backup_dir is not None:
        sync_run_artifacts(save_dir, drive_backup_dir)

    models_dir.mkdir(parents=True, exist_ok=True)
    best_src = save_dir / "weights" / "best.pt"
    last_src = save_dir / "weights" / "last.pt"
    dest_best = models_dir / f"{resolved_name}_best.pt"
    dest_last = models_dir / f"{resolved_name}_last.pt"
    if best_src.exists():
        atomic_backup_file(best_src, dest_best, require_zip_pt=True)
    if last_src.exists():
        atomic_backup_file(last_src, dest_last, require_zip_pt=True)

    loss_metrics = extract_val_losses(save_dir / "results.csv")
    metrics = sanitize_mlflow_metrics({**results_dict, **loss_metrics})
    params = {
        "backend": "yolo",
        "base_weights": weights,
        "imgsz": resolved_imgsz,
        "epochs": resolved_epochs,
        "batch": resolved_batch,
        "max_det": resolved_max_det,
        "save_period": resolved_save_period,
        "amp": resolved_amp,
        "resumed": resume_ckpt is not None,
        "data_yaml": str(data_yaml),
    }
    run_id = log_training_run(
        tracking_uri=mlflow_cfg["tracking_uri"],
        experiment_name=mlflow_cfg["experiment_name"],
        run_name=resolved_name,
        params=params,
        metrics=metrics,
        artifacts=_collect_run_artifacts(dest_best, dest_last, save_dir),
    )
    register_model_version(
        registry_path=registry_path,
        version_id=resolved_name,
        backend="yolo",
        weights_path=dest_best,
        mlflow_run_id=run_id,
        metrics=metrics,
        activate=True,
    )
    return dest_best


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or resume YOLO detector on SKU-110K.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/data.yaml"))
    parser.add_argument("--train-cfg", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--mlflow-cfg", type=Path, default=Path("configs/mlflow.yaml"))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--max-det", type=int, default=None)
    parser.add_argument("--save-period", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--registry", type=Path, default=Path("models/registry.json"))
    parser.add_argument("--backup-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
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
        save_period=args.save_period,
        amp=False if args.no_amp else None,
        resume=args.resume,
        resume_from=args.resume_from,
        models_dir=args.models_dir,
        registry_path=args.registry,
        drive_backup_dir=args.backup_dir,
        device=args.device,
        workers=args.workers,
        run_name=args.name,
    )
    print("Saved best YOLO weights to:", out)


if __name__ == "__main__":
    main()
