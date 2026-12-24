"""Practical interruption + resume verification for YOLO training and atomic checkpoint backups."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from src.models.train_yolo import (
    atomic_backup_file,
    extract_val_losses,
    inspect_checkpoint,
    train_yolo,
)


def _create_tiny_yolo_dataset(root: Path) -> Path:
    for split, n_imgs in (("train", 4), ("val", 2)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        for idx in range(n_imgs):
            img_path = root / "images" / split / f"img_{idx}.jpg"
            Image.new("RGB", (64, 64), color=(110 + idx * 10, 120, 130)).save(img_path)
            (root / "labels" / split / f"img_{idx}.txt").write_text(
                "0 0.300000 0.400000 0.250000 0.350000\n0 0.720000 0.550000 0.200000 0.300000\n",
                encoding="utf-8",
            )
            paths.append(f"./images/{split}/img_{idx}.jpg")
        (root / f"{split}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")

    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        f"path: {root.resolve().as_posix()}\ntrain: train.txt\nval: val.txt\nnames:\n  0: object\n",
        encoding="utf-8",
    )
    return data_yaml


def test_atomic_backup_refuses_corrupt_or_empty_checkpoint(tmp_path: Path) -> None:
    valid_src = Path("yolo11n.pt")
    if not valid_src.exists():
        pytest.skip("yolo11n.pt base weights not present locally")

    dst = tmp_path / "backup" / "weights" / "last.pt"
    rolling = tmp_path / "backup" / "weights_prev" / "last.pt"
    assert atomic_backup_file(valid_src, dst, rolling_backup=rolling, require_zip_pt=True) is True
    orig_size = dst.stat().st_size

    bad_empty = tmp_path / "empty.pt"
    bad_empty.write_bytes(b"")
    assert atomic_backup_file(bad_empty, dst, rolling_backup=rolling, require_zip_pt=True) is False
    assert dst.stat().st_size == orig_size

    bad_corrupt = tmp_path / "corrupt.pt"
    bad_corrupt.write_bytes(b"not-a-valid-zip-pt")
    assert atomic_backup_file(bad_corrupt, dst, rolling_backup=rolling, require_zip_pt=True) is False
    assert dst.stat().st_size == orig_size


def test_practical_interrupt_and_resume_from_last_pt(tmp_path: Path) -> None:
    base_weights = Path("yolo11n.pt")
    if not base_weights.exists():
        pytest.skip("yolo11n.pt base weights not present locally")

    from ultralytics import YOLO, settings

    settings.update({"mlflow": False})

    data_yaml = _create_tiny_yolo_dataset(tmp_path / "dataset")
    project_dir = tmp_path / "runs"
    drive_backup = tmp_path / "drive_backup"
    models_dir = tmp_path / "models_out"
    registry_path = models_dir / "registry.json"

    train_cfg = tmp_path / "train.yaml"
    train_cfg.write_text(
        yaml.safe_dump(
            {
                "seed": 42,
                "yolo": {
                    "model": str(base_weights.resolve()),
                    "imgsz": 64,
                    "epochs": 4,
                    "batch": 2,
                    "patience": 10,
                    "max_det": 50,
                    "save_period": 1,
                    "amp": False,
                    "project": str(project_dir),
                    "name": "resume_smoke",
                },
            }
        ),
        encoding="utf-8",
    )
    mlflow_cfg = tmp_path / "mlflow.yaml"
    mlflow_cfg.write_text(
        yaml.safe_dump(
            {
                "tracking_uri": f"file:{(tmp_path / 'mlruns').as_posix()}",
                "experiment_name": "resume-smoke-test",
            }
        ),
        encoding="utf-8",
    )

    # 1. Start a 4-epoch run and simulate a hard interruption after epoch 2 (epoch index 1)
    class _SimulatedDisconnect(RuntimeError):
        pass

    model = YOLO(str(base_weights))

    def _interrupt_after_epoch_2(trainer) -> None:
        from src.models.train_yolo import sync_run_artifacts

        sync_run_artifacts(Path(trainer.save_dir), drive_backup)
        if trainer.epoch >= 1:  # Completed epochs 1 and 2 -> stop cleanly before epoch 3
            raise _SimulatedDisconnect("Simulated Colab session timeout after Epoch 2")

    model.add_callback("on_fit_epoch_end", _interrupt_after_epoch_2)
    with pytest.raises(_SimulatedDisconnect):
        model.train(
            data=str(data_yaml),
            imgsz=64,
            epochs=4,
            batch=2,
            save_period=1,
            amp=False,
            workers=0,
            device="cpu",
            project=str(project_dir),
            name="resume_smoke",
            exist_ok=True,
            plots=False,
        )

    # Verify backup checkpoint genuinely captured epoch 2/4 (not finished and not epoch 0)
    backup_last = drive_backup / "weights" / "last.pt"
    ckpt_info = inspect_checkpoint(backup_last)
    assert ckpt_info["is_finished"] is False
    assert ckpt_info["completed_epochs"] == 2
    assert ckpt_info["next_epoch"] == 3
    csv_before = pd.read_csv(drive_backup / "results.csv")
    csv_before.columns = [c.strip() for c in csv_before.columns]
    assert list(csv_before["epoch"].astype(int)) == [1, 2]

    # 2. Wipe ephemeral local VM run directory cleanly to mirror fresh Colab VM
    for child in sorted((project_dir / "resume_smoke").rglob("*"), reverse=True):
        if child.is_file():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    (project_dir / "resume_smoke").rmdir()

    # 3. Resume via train_yolo(..., resume=True) and confirm continuation from epoch 3 -> 4
    best_pt = train_yolo(
        data_yaml=data_yaml,
        train_cfg_path=train_cfg,
        mlflow_cfg_path=mlflow_cfg,
        run_name="resume_smoke",
        resume=True,
        models_dir=models_dir,
        registry_path=registry_path,
        drive_backup_dir=drive_backup,
        device="cpu",
        workers=0,
    )
    assert best_pt.exists()
    assert (models_dir / "resume_smoke_last.pt").exists()

    final_info = inspect_checkpoint(drive_backup / "weights" / "last.pt")
    assert final_info["is_finished"] is True

    csv_after = pd.read_csv(drive_backup / "results.csv")
    csv_after.columns = [c.strip() for c in csv_after.columns]
    assert list(csv_after["epoch"].astype(int)) == [1, 2, 3, 4]

    losses = extract_val_losses(drive_backup / "results.csv")
    assert "final_val/box_loss" in losses and losses["epochs_completed"] == 4.0
