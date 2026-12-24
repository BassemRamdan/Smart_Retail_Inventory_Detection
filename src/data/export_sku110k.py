"""Reproducible SKU-110K download, YOLO export, and data-quality validation."""

from __future__ import annotations

import argparse
import re
import tarfile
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
SHARD_CSV_RE = re.compile(r"^(train|val|test)_\d+\.csv$")
SPLIT_NAMES = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
}


def list_shard_csvs(meta_dir: Path) -> list[Path]:
    """Return only per-shard metadata CSVs (`<split>_<shard>.csv`), ignoring summary CSVs."""
    return sorted(p for p in meta_dir.glob("*.csv") if SHARD_CSV_RE.match(p.name))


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
    deduplicate_boxes: bool = True,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Decode one Parquet sample, deduplicate & save letterboxed JPEG and YOLO label, return stats."""
    split, name, record = job
    try:
        img = Image.open(BytesIO(record["image"]["bytes"]))
        rotated = img.getexif().get(274, 1) != 1
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as error:
        return {"split": split, "name": name, "error": str(error)}, None

    raw = np.array(record["objects"]["bbox"], dtype=np.float32).reshape(-1, 4)
    if len(raw):
        _, uniq_idx = np.unique(raw, axis=0, return_index=True)
        dup_count = int(len(raw) - len(uniq_idx))
        raw_used = raw[np.sort(uniq_idx)] if (deduplicate_boxes and dup_count > 0) else raw
    else:
        dup_count = 0
        raw_used = raw

    outside = (
        (raw_used[:, 0] + raw_used[:, 2] > img.width + 2)
        | (raw_used[:, 1] + raw_used[:, 3] > img.height + 2)
    ).sum() if len(raw_used) else 0

    scaled_min_side = min_side * export_size / size
    canvas, boxes = preprocess({"image": img, "objects": {"bbox": raw_used}}, size=export_size, min_side=scaled_min_side)
    invalid_filtered = int(len(raw_used) - len(boxes))

    yolo_lines = to_yolo(boxes, export_size)
    post_dup_removed = 0
    if deduplicate_boxes and len(yolo_lines) > 1:
        seen_lines: set[str] = set()
        keep_mask: list[int] = []
        unique_yolo: list[str] = []
        for idx_line, line in enumerate(yolo_lines):
            if line not in seen_lines:
                seen_lines.add(line)
                unique_yolo.append(line)
                keep_mask.append(idx_line)
            else:
                post_dup_removed += 1
        if post_dup_removed:
            yolo_lines = unique_yolo
            boxes = boxes[keep_mask]

    canvas.save(processed_dir / "images" / split / f"{name}.jpg", quality=95)
    (processed_dir / "labels" / split / f"{name}.txt").write_text(
        "\n".join(yolo_lines), encoding="utf-8"
    )

    stats = compute_image_stats(img)
    dup_removed = (dup_count if deduplicate_boxes else 0) + post_dup_removed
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
        "duplicate_boxes": dup_count,
        "duplicate_boxes_removed": dup_removed,
        "invalid_boxes_filtered": invalid_filtered,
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


def _cache_shard_tar(
    shard_tar: Path,
    processed_dir: Path,
    meta_dir: Path,
    split: str,
    shard_idx: int,
) -> None:
    shard_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp_tar = shard_tar.with_suffix(".tar.tmp")
    prefix = f"{split}_{shard_idx:03d}"
    with tarfile.open(tmp_tar, "w") as tf:
        for img_p in (processed_dir / "images" / split).glob(f"{prefix}_*.jpg"):
            tf.add(img_p, arcname=f"processed/images/{split}/{img_p.name}")
        for lbl_p in (processed_dir / "labels" / split).glob(f"{prefix}_*.txt"):
            tf.add(lbl_p, arcname=f"processed/labels/{split}/{lbl_p.name}")
        for ext in ("csv", "npy"):
            m_p = meta_dir / f"{prefix}.{ext}"
            if m_p.exists():
                tf.add(m_p, arcname=f"meta/{m_p.name}")
    tmp_tar.replace(shard_tar)


def _restore_shard_tar(shard_tar: Path, processed_dir: Path, meta_dir: Path) -> None:
    with tarfile.open(shard_tar, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel = Path(member.name)
            if rel.parts[0] == "processed":
                dest = processed_dir.joinpath(*rel.parts[1:])
            elif rel.parts[0] == "meta":
                dest = meta_dir.joinpath(*rel.parts[1:])
            else:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(member) as src_fh, dest.open("wb") as dst_fh:
                if src_fh is not None:
                    dst_fh.write(src_fh.read())


def export_dataset(
    processed_dir: Path,
    meta_dir: Path,
    raw_dir: Path,
    repo: str = REPO,
    max_shards: dict[str, int | None] | None = None,
    size: int = SIZE,
    export_size: int = EXPORT_SIZE,
    min_side: float = MIN_SIDE,
    deduplicate_boxes: bool = True,
    shard_cache_dir: Path | None = None,
) -> None:
    """Download SKU-110K Parquet shards, export images/labels, and record metadata.

    When `shard_cache_dir` is provided (e.g. on Google Drive), previously processed
    shard tarballs are restored locally in seconds so interrupted Colab exports resume
    without re-downloading or re-encoding finished shards.
    """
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
            done_npy = meta_dir / f"{split}_{k:03d}.npy"
            shard_tar = shard_cache_dir / f"{split}_{k:03d}.tar" if shard_cache_dir else None

            if not (done.exists() and done_npy.exists()) and shard_tar is not None and shard_tar.exists():
                _restore_shard_tar(shard_tar, processed_dir, meta_dir)

            if done.exists() and done_npy.exists():
                shard_df = pd.read_csv(done, usecols=["name"])
                if len(shard_df) == 0 or (
                    (processed_dir / "images" / split / f"{shard_df.iloc[0]['name']}.jpg").exists()
                    and (processed_dir / "images" / split / f"{shard_df.iloc[-1]['name']}.jpg").exists()
                ):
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
                        lambda job: export_one(
                            job,
                            processed_dir,
                            size,
                            export_size,
                            min_side,
                            deduplicate_boxes=deduplicate_boxes,
                        ),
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
            np.save(done_npy, stacked)
            pd.DataFrame(rows).to_csv(done, index=False)
            if shard_tar is not None:
                _cache_shard_tar(shard_tar, processed_dir, meta_dir, split, k)
            del data
            try:
                path.unlink()
            except OSError:
                pass


def run_quality_checks(
    processed_dir: Path,
    meta_dir: Path,
    strict: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate exported image/label pairs and aggregate data-quality metrics per split."""
    csv_files = list_shard_csvs(meta_dir)
    if not csv_files:
        raise FileNotFoundError(f"No shard metadata CSVs found in {meta_dir}")

    meta = pd.concat(
        [pd.read_csv(f, dtype={"hash": str}, keep_default_na=False) for f in csv_files],
        ignore_index=True,
    )
    for col in ("duplicate_boxes_removed", "invalid_boxes_filtered"):
        if col not in meta.columns:
            meta[col] = 0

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
        "duplicate_boxes_removed",
        "invalid_boxes_filtered",
        "brightness",
        "contrast",
        "sharpness",
    ]
    meta[numeric] = meta[numeric].astype(float)

    missing_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    invalid_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    verified_imgs_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    verified_ann_by_split: dict[str, int] = {"train": 0, "val": 0, "test": 0}

    for row in tqdm(meta.itertuples(), total=len(meta), desc="checking labels"):
        img_path = processed_dir / "images" / row.split / f"{row.name}.jpg"
        lbl_path = processed_dir / "labels" / row.split / f"{row.name}.txt"
        if not img_path.exists():
            missing_by_split[row.split] = missing_by_split.get(row.split, 0) + 1
            if strict:
                raise AssertionError(f"Missing image: {img_path}")
            continue
        if not lbl_path.exists():
            invalid_by_split[row.split] = invalid_by_split.get(row.split, 0) + 1
            if strict:
                raise AssertionError(f"Missing label: {lbl_path}")
            continue

        lines = [line for line in lbl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        valid = len(lines) == int(row.boxes)
        if valid and lines:
            arr = np.array([line.split() for line in lines], dtype=float)
            valid = bool(
                arr.shape[1] == 5
                and (arr[:, 0] == 0).all()
                and (arr[:, 1:] >= 0).all()
                and (arr[:, 1:] <= 1).all()
            )
        if not valid:
            invalid_by_split[row.split] = invalid_by_split.get(row.split, 0) + 1
            if strict:
                raise AssertionError(f"Invalid or mismatched annotation for {row.name}")
            continue

        verified_imgs_by_split[row.split] = verified_imgs_by_split.get(row.split, 0) + 1
        verified_ann_by_split[row.split] = verified_ann_by_split.get(row.split, 0) + len(lines)

    quality = (
        meta.groupby("split")
        .agg(
            images=("name", "size"),
            boxes_before=("boxes_raw", "sum"),
            boxes_after=("boxes", "sum"),
            repeated_boxes=("duplicate_boxes", "sum"),
            duplicate_boxes_removed=("duplicate_boxes_removed", "sum"),
            invalid_boxes_filtered=("invalid_boxes_filtered", "sum"),
            boxes_outside_photo=("boxes_outside", "sum"),
            rotated_photos=("rotated", "sum"),
            images_without_boxes=("boxes", lambda s: int((s == 0).sum())),
        )
        .astype(int)
    )
    quality["boxes_removed"] = quality["boxes_before"] - quality["boxes_after"]
    quality["damaged_images"] = damaged.groupby("split").size().reindex(quality.index, fill_value=0)
    quality["parquet_records"] = quality["images"] + quality["damaged_images"]
    quality["missing_images"] = [missing_by_split.get(s, 0) for s in quality.index]
    quality["invalid_annotations"] = [invalid_by_split.get(s, 0) for s in quality.index]
    quality["verified_images"] = [verified_imgs_by_split.get(s, 0) for s in quality.index]
    quality["verified_annotations"] = [verified_ann_by_split.get(s, 0) for s in quality.index]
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
