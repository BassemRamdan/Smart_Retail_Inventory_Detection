"""Train a torchvision Faster R-CNN detector using Milestone 1 `ShelfDataset`."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm.auto import tqdm

from src.data.torch_dataset import get_loader
from src.mlops.tracking import log_training_run, register_model_version


def build_faster_rcnn(num_classes: int = 2, box_detections_per_img: int = 500) -> torch.nn.Module:
    """Create Faster R-CNN ResNet50-FPN v2 adapted for dense retail shelf counts."""
    model = fasterrcnn_resnet50_fpn_v2(
        weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
        box_detections_per_img=box_detections_per_img,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_faster_rcnn(
    processed_dir: Path,
    train_cfg_path: Path,
    mlflow_cfg_path: Path,
    epochs: int | None = None,
    batch_size: int | None = None,
    imgsz: int | None = None,
    run_name: str = "faster_rcnn_baseline",
) -> Path:
    """Fine-tune Faster R-CNN on `ShelfDataset`, save best checkpoint, and log to MLflow."""
    cfg = yaml.safe_load(train_cfg_path.read_text(encoding="utf-8"))
    fr_cfg = cfg["faster_rcnn"]
    mlflow_cfg = yaml.safe_load(mlflow_cfg_path.read_text(encoding="utf-8"))

    resolved_epochs = epochs or int(fr_cfg["epochs"])
    resolved_batch = batch_size or int(fr_cfg["batch_size"])
    resolved_imgsz = imgsz or int(fr_cfg["imgsz"])
    max_det = int(fr_cfg.get("box_detections_per_img", 500))
    lr = float(fr_cfg.get("lr", 0.0005))
    seed = int(cfg.get("seed", 42))

    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = get_loader("train", processed_dir=processed_dir, batch_size=resolved_batch, size=resolved_imgsz, seed=seed)
    val_loader = get_loader("val", processed_dir=processed_dir, batch_size=resolved_batch, size=resolved_imgsz, seed=seed)

    model = build_faster_rcnn(num_classes=2, box_detections_per_img=max_det).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=float(fr_cfg.get("weight_decay", 0.0001)),
    )

    best_val_loss = float("inf")
    save_path = Path(fr_cfg.get("save_dir", "models")) / f"{run_name}_best.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    last_train_loss, last_val_loss = 0.0, 0.0

    for epoch in range(1, resolved_epochs + 1):
        model.train()
        train_losses = []
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch}/{resolved_epochs} [train]"):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        val_losses = []
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc=f"Epoch {epoch}/{resolved_epochs} [val]"):
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)
                val_losses.append(float(sum(loss_dict.values()).item()))

        last_train_loss = sum(train_losses) / max(1, len(train_losses))
        last_val_loss = sum(val_losses) / max(1, len(val_losses))
        print(f"Epoch {epoch}: train_loss={last_train_loss:.4f} val_loss={last_val_loss:.4f}")
        if last_val_loss < best_val_loss:
            best_val_loss = last_val_loss
            torch.save(model.state_dict(), save_path)

    metrics = {
        "best_val_loss": best_val_loss,
        "final_train_loss": last_train_loss,
        "final_val_loss": last_val_loss,
    }
    params = {
        "backend": "faster_rcnn",
        "backbone": fr_cfg["backbone"],
        "imgsz": resolved_imgsz,
        "epochs": resolved_epochs,
        "batch_size": resolved_batch,
        "lr": lr,
        "box_detections_per_img": max_det,
    }
    run_id = log_training_run(
        tracking_uri=mlflow_cfg["tracking_uri"],
        experiment_name=mlflow_cfg["experiment_name"],
        run_name=run_name,
        params=params,
        metrics=metrics,
        artifacts=[save_path] if save_path.exists() else [],
    )
    register_model_version(
        registry_path=Path("models/registry.json"),
        version_id=run_name,
        backend="faster_rcnn",
        weights_path=save_path,
        mlflow_run_id=run_id,
        metrics=metrics,
        activate=False,
    )
    return save_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Faster R-CNN baseline on SKU-110K.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-cfg", type=Path, default=Path("configs/train.yaml"))
    parser.add_argument("--mlflow-cfg", type=Path, default=Path("configs/mlflow.yaml"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    parser.add_argument("--name", type=str, default="faster_rcnn_baseline")
    args = parser.parse_args()

    out = train_faster_rcnn(
        processed_dir=args.processed_dir,
        train_cfg_path=args.train_cfg,
        mlflow_cfg_path=args.mlflow_cfg,
        epochs=args.epochs,
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        run_name=args.name,
    )
    print("Saved Faster R-CNN weights to:", out)


if __name__ == "__main__":
    main()
