"""Reproducible SKU-110K download, YOLO export, and data-quality validation."""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import islice
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm.auto import tqdm

from src.data.preprocessing import (
    EXPORT_SIZE,
    MIN_SIDE,
    SIZE,
    compute_image_stats,
    preprocess,
    to_yolo,
)

REPO = "benjamintli/sku110k"
SPLIT_NAMES = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
}


def image_hash(img: Image.Image) -> str:
    """Compute a 256-bit difference hash (dHash) hex digest for near-duplicate checks."""
    g = np.asarray(img.convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return np.packbits(g[:, 1:] > g[:, :-1]).tobytes().hex()


def covered_share(boxes: np.ndarray) -> np.ndarray:
    """Compute each box's largest intersection fraction covered by another box."""
    if len(boxes) < 2:
        return np.zeros(len(boxes), dtype=np.float32)
    iw = np.minimum(boxes[:, None, 2], boxes[None, :, 2]) - np.maximum(
        boxes[:, None, 0], boxes[None, :, 0]
    )
    ih = np.minimum(boxes[:, None, 3], boxes[None, :, 3]) - np.maximum(
        boxes[:, None, 1], boxes[None, :, 1]
    )
    inter = iw.clip(0) * ih.clip(0)
    np.fill_diagonal(inter, 0)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter.max(axis=1) / np.maximum(areas, 1e-6)


def write_class_mapping(meta_dir: Path) -> pd.DataFrame:
    """Write class_mapping.csv documenting YOLO and Faster R-CNN IDs."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    class_map = pd.DataFrame(
        [
            {
                "dataset label": "object",
                "meaning": "any visible product on the shelf",
                "YOLO id": 0,
                "Faster R-CNN id": 1,
            },
            {
                "dataset label": "-",
                "meaning": "background",
                "YOLO id": "not used",
                "Faster R-CNN id": 0,
            },
        ]
    )
    class_map.to_csv(meta_dir / "class_mapping.csv", index=False)
    return class_map


def export_one(
    job: tuple[str, str, dict[str, Any]],
    processed_dir: Path,
    size: int = SIZE,
    export_size: int = EXPORT_SIZE,
    min_side: float = MIN_SIDE,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Decode one Parquet sample, save letterboxed JPEG and YOLO label, return stats."""
    split, name, record = job
    try:
        img = Image.open(BytesIO(record["image"]["bytes"]))
        rotated = img.getexif().get(274, 1) != 1
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as error:
        return {"split": split, "name": name, "error": str(error)}, None

    raw = np.array(record["objects"]["bbox"], dtype=np.float32).reshape(-1, 4)
    sample = {"image": img, "objects": {"bbox": raw}}
    outside = (
        (raw[:, 0] + raw[:, 2] > img.width + 2)
        | (raw[:, 1] + raw[:, 3] > img.height + 2)
    ).sum() if len(raw) else 0

    scaled_min_side = min_side * export_size / size
    canvas, boxes = preprocess(sample, size=export_size, min_side=scaled_min_side)
    canvas.save(processed_dir / "images" / split / f"{name}.jpg", quality=95)
    (processed_dir / "labels" / split / f"{name}.txt").write_text(
        "\n".join(to_yolo(boxes, export_size)), encoding="utf-8"
    )

    stats = compute_image_stats(img)
    dup_count = len(raw) - len(np.unique(raw, axis=0)) if len(raw) else 0
    row = {
        "split": split,
        "name": name,
        "error": "",
        "width": img.width,
        "height": img.height,
        "boxes_raw": len(raw),
        "boxes": len(boxes),
        "rotated": int(rotated),
        "boxes_outside": int(outside),
        "duplicate_boxes": int(dup_count),
        "brightness": stats["brightness"],
        "contrast": stats["contrast"],
        "sharpness": stats["sharpness"],
        "hash": image_hash(img),
    }
    wh = (boxes[:, 2:] - boxes[:, :2]) * size / export_size
    return row, np.column_stack([wh, covered_share(boxes)])


def download_shard(repo: str, filename: str, raw_dir: Path, tries: int = 8) -> Path:
    """Download a single dataset shard with exponential backoff retries."""
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    for attempt in range(tries):
        try:
            return Path(
                hf_hub_download(repo, filename, repo_type="dataset", local_dir=raw_dir)
            )
        except Exception as error:
            print(f"Download error ({type(error).__name__}), retry {attempt + 1}/{tries}")
            time.sleep(min(60, 5 * 2**attempt))
    raise RuntimeError(f"Failed to download {filename} after {tries} attempts.")


def export_dataset(
    processed_dir: Path,
    meta_dir: Path,
    raw_dir: Path,
    repo: str = REPO,
    max_shards: dict[str, int | None] | None = None,
    size: int = SIZE,
    export_size: int = EXPORT_SIZE,
    min_side: float = MIN_SIDE,
) -> None:
    """Download SKU-110K Parquet shards, export images/labels, and record metadata."""
    from datasets import Image as HFImage
    from datasets import load_dataset
    from huggingface_hub import HfApi

    max_shards = max_shards or {"train": None, "val": None, "test": None}
    meta_dir.mkdir(parents=True, exist_ok=True)
    write_class_mapping(meta_dir)

    files = sorted(
        f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")
    )
    shards: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for f in files:
        key = Path(f).name.split("-")[0]
        if key in SPLIT_NAMES:
            shards[SPLIT_NAMES[key]].append(f)

    for split, names in shards.items():
        if not names:
            raise RuntimeError(f"No parquet shards found for split '{split}' in {repo}.")
        (processed_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (processed_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

        limit = max_shards.get(split)
        for k, filename in enumerate(names[:limit]):
            done = meta_dir / f"{split}_{k:03d}.csv"
            if done.exists():
                continue
            path = download_shard(repo, filename, raw_dir)
            data = load_dataset("parquet", data_files=str(path), split="train", streaming=True)
            data = iter(data.cast_column("image", HFImage(decode=False)))

            rows, objects, idx = [], [], 0
            bar = tqdm(desc=f"{split} {k + 1}/{len(names)}", unit="img")
            with ThreadPoolExecutor() as pool:
                while batch := list(islice(data, 32)):
                    jobs = [
                        (split, f"{split}_{k:03d}_{idx + j:05d}", rec)
                        for j, rec in enumerate(batch)
                    ]
                    for row, obj in pool.map(
                        lambda job: export_one(job, processed_dir, size, export_size, min_side),
                        jobs,
                    ):
                        rows.append(row)
                        if obj is not None and len(obj):
                            objects.append(obj)
                    idx += len(batch)
                    bar.update(len(batch))
            bar.close()

            stacked = (
                np.concatenate(objects).astype(np.float32)
                if objects
                else np.empty((0, 3), dtype=np.float32)
            )
            np.save(meta_dir / f"{split}_{k:03d}.npy", stacked)
            pd.DataFrame(rows).to_csv(done, index=False)
            del data
            try:
                path.unlink()
            except OSError:
                pass


def run_quality_checks(processed_dir: Path, meta_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate exported image/label pairs and aggregate data-quality metrics per split."""
    csv_files = sorted(meta_dir.glob("*_*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No shard metadata CSVs found in {meta_dir}")

    meta = pd.concat(
        [pd.read_csv(f, dtype={"hash": str}, keep_default_na=False) for f in csv_files],
        ignore_index=True,
    )
    damaged = meta[meta["error"] != ""]
    meta = meta[meta["error"] == ""].reset_index(drop=True)

    numeric = [
        "width",
        "height",
        "rotated",
        "boxes_outside",
        "boxes_raw",
        "boxes",
        "duplicate_boxes",
        "brightness",
        "contrast",
        "sharpness",
    ]
    meta[numeric] = meta[numeric].astype(float)

    for row in tqdm(meta.itertuples(), total=len(meta), desc="checking labels"):
        img_path = processed_dir / "images" / row.split / f"{row.name}.jpg"
        lbl_path = processed_dir / "labels" / row.split / f"{row.name}.txt"
        assert img_path.exists(), f"Missing image: {img_path}"
        lines = [line for line in lbl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(lines) == int(row.boxes), f"Box count mismatch for {row.name}"
        if lines:
            arr = np.array([line.split() for line in lines], dtype=float)
            assert (arr[:, 0] == 0).all(), f"Invalid class id in {row.name}"
            assert (arr[:, 1:] >= 0).all() and (arr[:, 1:] <= 1).all(), f"Out-of-bounds in {row.name}"

    quality = (
        meta.groupby("split")
        .agg(
            images=("name", "size"),
            boxes_before=("boxes_raw", "sum"),
            boxes_after=("boxes", "sum"),
            repeated_boxes=("duplicate_boxes", "sum"),
            boxes_outside_photo=("boxes_outside", "sum"),
            rotated_photos=("rotated", "sum"),
            images_without_boxes=("boxes", lambda s: int((s == 0).sum())),
        )
        .astype(int)
    )
    quality["boxes_removed"] = quality["boxes_before"] - quality["boxes_after"]
    quality["damaged_images"] = damaged.groupby("split").size().reindex(quality.index, fill_value=0)
    quality = quality.reindex(["train", "val", "test"]).dropna(how="all")
    return meta, quality


def main() -> None:
    parser = argparse.ArgumentParser(description="Export and verify SKU-110K dataset.")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--meta-dir", type=Path, default=Path("data/meta"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--train-shards", type=int, default=None)
    parser.add_argument("--val-shards", type=int, default=None)
    parser.add_argument("--test-shards", type=int, default=None)
    args = parser.parse_args()

    max_shards = {
        "train": args.train_shards,
        "val": args.val_shards,
        "test": args.test_shards,
    }
    export_dataset(args.processed_dir, args.meta_dir, args.raw_dir, max_shards=max_shards)
    _, quality = run_quality_checks(args.processed_dir, args.meta_dir)
    print(quality)


if __name__ == "__main__":
    main()
