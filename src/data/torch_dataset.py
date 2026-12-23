"""PyTorch Dataset and DataLoader for torchvision detectors (e.g., Faster R-CNN)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.preprocessing import SIZE, from_yolo


class ShelfDataset(Dataset):
    """Loads exported letterboxed shelf images and YOLO labels as xyxy tensors."""

    def __init__(self, split: str, processed_dir: Path = Path("data/processed"), size: int = SIZE):
        self.processed_dir = Path(processed_dir)
        split_file = self.processed_dir / f"{split}.txt"
        lines = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.files = [self.processed_dir / line for line in lines]
        self.size = size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        path = self.files[idx]
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if rgb.width != self.size or rgb.height != self.size:
                rgb = rgb.resize((self.size, self.size), Image.BILINEAR)
            arr = np.array(rgb)

        label_path = self.processed_dir / "labels" / path.parent.name / f"{path.stem}.txt"
        label_lines = label_path.read_text(encoding="utf-8").splitlines()
        boxes_np = from_yolo(label_lines, self.size)
        boxes = torch.from_numpy(boxes_np)

        x = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        area = (
            (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            if len(boxes)
            else torch.zeros((0,), dtype=torch.float32)
        )
        target = {
            "boxes": boxes,
            "labels": torch.ones(len(boxes), dtype=torch.int64),
            "image_id": torch.tensor(idx, dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }
        return x, target


def collate_fn(batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]]) -> tuple:
    """Custom collate for variable box counts per shelf image."""
    return tuple(zip(*batch))


def get_loader(
    split: str,
    processed_dir: Path = Path("data/processed"),
    batch_size: int = 4,
    size: int = SIZE,
    seed: int = 42,
    num_workers: int | None = None,
) -> DataLoader:
    """Build a reproducible PyTorch DataLoader for the requested split."""
    if num_workers is None:
        num_workers = 0 if os.name == "nt" else 2
    dataset = ShelfDataset(split=split, processed_dir=processed_dir, size=size)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        collate_fn=collate_fn,
        num_workers=num_workers,
        generator=torch.Generator().manual_seed(seed),
    )
