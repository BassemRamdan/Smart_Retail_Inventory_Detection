"""Tests for full-dataset shard CSV glob safety, duplicate box removal, and integrity reports."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.eda import (
    build_eda_tables,
    build_object_count_distribution,
    export_summary_json,
    load_object_arrays,
)
from src.data.export_sku110k import export_one, list_shard_csvs, run_quality_checks
from src.data.leakage_check import find_near_duplicate_pairs, write_clean_splits_and_yaml


def _jpeg_bytes(w: int = 320, h: int = 240) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), color=(140, 150, 160)).save(buf, format="JPEG")
    return buf.getvalue()


def test_shard_glob_ignores_non_shard_csvs_and_deduplicates_boxes(tmp_path: Path) -> None:
    processed = tmp_path / "processed"
    meta_dir = tmp_path / "meta"
    for sp in ("train", "val", "test"):
        (processed / "images" / sp).mkdir(parents=True)
        (processed / "labels" / sp).mkdir(parents=True)
    meta_dir.mkdir(parents=True)

    # Non-shard CSVs containing underscores that previously matched `*_* .csv`
    (meta_dir / "class_mapping.csv").write_text("dataset label,meaning\nobject,item\n", encoding="utf-8")
    (meta_dir / "near_duplicate_pairs.csv").write_text("split_a,image_a,split_b,image_b,distance\n", encoding="utf-8")

    rec_train = {
        "image": {"bytes": _jpeg_bytes()},
        "objects": {"bbox": [[10, 10, 40, 50], [10, 10, 40, 50], [100, 20, 35, 45]]},
    }
    rec_val = {"image": {"bytes": _jpeg_bytes(200, 200)}, "objects": {"bbox": [[15, 15, 30, 30]]}}
    rec_test = {"image": {"bytes": _jpeg_bytes(250, 250)}, "objects": {"bbox": [[20, 20, 40, 40]]}}

    rows_by_split: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    objs_by_split: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    for sp, idx, rec in [("train", 0, rec_train), ("val", 0, rec_val), ("test", 0, rec_test)]:
        row, obj = export_one((sp, f"{sp}_000_{idx:05d}", rec), processed, deduplicate_boxes=True)
        rows_by_split[sp].append(row)
        objs_by_split[sp].append(obj)
        pd.DataFrame(rows_by_split[sp]).to_csv(meta_dir / f"{sp}_000.csv", index=False)
        np.save(meta_dir / f"{sp}_000.npy", np.concatenate(objs_by_split[sp]))

    shard_csvs = list_shard_csvs(meta_dir)
    assert [p.name for p in shard_csvs] == ["test_000.csv", "train_000.csv", "val_000.csv"]

    meta, quality = run_quality_checks(processed, meta_dir)
    assert quality.loc["train", "boxes_before"] == 3
    assert quality.loc["train", "boxes_after"] == 2
    assert quality.loc["train", "duplicate_boxes_removed"] == 1
    assert quality.loc["train", "missing_images"] == 0
    assert quality.loc["train", "invalid_annotations"] == 0
    assert quality.loc["train", "parquet_records"] == 1
    assert quality.loc["train", "verified_images"] == 1
    assert quality.loc["train", "verified_annotations"] == 2

    objects = load_object_arrays(meta_dir)
    assert set(objects.keys()) == {"train", "val", "test"}

    gt_dist = build_object_count_distribution(meta)
    assert gt_dist.loc["train", "max"] == 2
    assert "p99" in gt_dist.columns and "p95" in gt_dist.columns and "median" in gt_dist.columns

    eda_table, density_groups = build_eda_tables(meta, objects)
    pairs = find_near_duplicate_pairs(meta, max_distance=10)
    split_table = write_clean_splits_and_yaml(meta, pairs, processed, meta_dir)
    export_summary_json(meta, quality, eda_table, density_groups, split_table, pairs, {"repo": "test"}, meta_dir / "summary.json")

    integrity = json.loads((meta_dir / "dataset_integrity_report.json").read_text(encoding="utf-8"))
    assert len(integrity["object_count_distribution"]) == 3
    assert len(integrity["quality"]) == 3
