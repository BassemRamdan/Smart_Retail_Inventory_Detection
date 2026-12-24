"""End-to-end Milestone 1 runner (export, quality checks, EDA, leakage check, report bundle)."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.data.eda import (
    build_eda_tables,
    export_summary_json,
    generate_eda_figures,
    load_object_arrays,
    package_report_zip,
)
from src.data.export_sku110k import export_dataset, run_quality_checks
from src.data.leakage_check import find_near_duplicate_pairs, write_clean_splits_and_yaml


def run_milestone1(
    config_path: Path = Path("configs/data.yaml"),
    raw_dir: Path = Path("data/raw"),
    processed_dir: Path = Path("data/processed"),
    meta_dir: Path = Path("data/meta"),
    skip_download: bool = False,
    max_shards_override: dict[str, int | None] | None = None,
    shard_cache_dir: Path | None = None,
) -> Path:
    """Execute Milestone 1 pipeline reproducibly using settings in `configs/data.yaml`."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    pipe = cfg["pipeline"]
    max_shards = max_shards_override if max_shards_override is not None else pipe["max_shards"]
    dedup = bool(pipe.get("deduplicate_boxes", True))

    if not skip_download:
        export_dataset(
            processed_dir=processed_dir,
            meta_dir=meta_dir,
            raw_dir=raw_dir,
            repo=pipe["repo"],
            max_shards=max_shards,
            size=int(pipe["size"]),
            export_size=int(pipe["export_size"]),
            min_side=float(pipe["min_side"]),
            deduplicate_boxes=dedup,
            shard_cache_dir=shard_cache_dir,
        )

    meta, quality = run_quality_checks(processed_dir, meta_dir)
    objects = load_object_arrays(meta_dir)
    eda_table, density_groups = build_eda_tables(meta, objects)
    generate_eda_figures(
        meta=meta,
        objects=objects,
        processed_dir=processed_dir,
        figures_dir=meta_dir / "figures",
        seed=int(pipe["seed"]),
    )
    pairs = find_near_duplicate_pairs(meta, max_distance=int(pipe["max_distance"]))
    split_table = write_clean_splits_and_yaml(meta, pairs, processed_dir, meta_dir)

    export_summary_json(
        meta=meta,
        quality=quality,
        eda_table=eda_table,
        density_groups=density_groups,
        split_table=split_table,
        pairs=pairs,
        settings=pipe,
        out_path=meta_dir / "summary.json",
    )
    return package_report_zip(meta_dir, processed_dir, meta_dir / "report_files")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Milestone 1 data & EDA pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--meta-dir", type=Path, default=Path("data/meta"))
    parser.add_argument("--shard-cache-dir", type=Path, default=None)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--train-shards", type=int, default=None)
    parser.add_argument("--val-shards", type=int, default=None)
    parser.add_argument("--test-shards", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    resolved_processed = args.processed_dir or Path(cfg.get("path", "data/processed"))
    override = (
        {"train": args.train_shards, "val": args.val_shards, "test": args.test_shards}
        if any(v is not None for v in (args.train_shards, args.val_shards, args.test_shards))
        else None
    )

    zip_path = run_milestone1(
        config_path=args.config,
        raw_dir=args.raw_dir,
        processed_dir=resolved_processed,
        meta_dir=args.meta_dir,
        skip_download=args.skip_download,
        max_shards_override=override,
        shard_cache_dir=args.shard_cache_dir,
    )
    print("Milestone 1 report bundle saved to:", zip_path.resolve())


if __name__ == "__main__":
    main()
