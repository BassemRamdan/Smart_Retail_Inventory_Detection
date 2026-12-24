"""EDA statistics and chart generation for Milestone 1 reporting."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.data.preprocessing import EXPORT_SIZE, from_yolo

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {"train": "#2a6fbb", "val": "#e08a1e", "test": "#3a9a5b"}
SHARD_NPY_RE = re.compile(r"^(train|val|test)_\d+\.npy$")


def load_object_arrays(meta_dir: Path) -> dict[str, np.ndarray]:
    """Load per-split object `(w, h, covered_share)` arrays from shard `meta/*.npy`."""
    objects: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        files = sorted(
            p for p in meta_dir.glob(f"{split}_*.npy") if SHARD_NPY_RE.match(p.name)
        )
        if files:
            objects[split] = np.concatenate([np.load(f) for f in files])
    return objects


def build_object_count_distribution(meta: pd.DataFrame) -> pd.DataFrame:
    """Compute min, median, mean, p95, p99, max, and crowded-shelf counts per split."""
    rows: list[dict[str, Any]] = []
    for split in ("train", "val", "test"):
        counts = meta.loc[meta["split"] == split, "boxes"]
        if len(counts) == 0:
            continue
        arr = counts.to_numpy(dtype=np.float64)
        rows.append(
            {
                "split": split,
                "images": int(len(arr)),
                "min": int(arr.min()),
                "median": round(float(np.median(arr)), 1),
                "mean": round(float(np.mean(arr)), 1),
                "p95": round(float(np.percentile(arr, 95)), 1),
                "p99": round(float(np.percentile(arr, 99)), 1),
                "max": int(arr.max()),
                "gt_over_300": int((arr > 300).sum()),
                "gt_over_500": int((arr > 500).sum()),
                "gt_over_600": int((arr > 600).sum()),
                "gt_over_700": int((arr > 700).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("split") if rows else pd.DataFrame()


def build_eda_tables(
    meta: pd.DataFrame, objects: dict[str, np.ndarray]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build object-size/density summary table and density-group crosstab."""
    rows: list[dict[str, Any]] = []
    for split, arr in objects.items():
        per_image = meta.loc[meta["split"] == split, "boxes"]
        if len(arr) == 0:
            continue
        side = np.sqrt(arr[:, 0] * arr[:, 1])
        rows.append(
            {
                "split": split,
                "images": len(per_image),
                "objects": len(arr),
                "mean per image": per_image.mean(),
                "median per image": per_image.median(),
                "max per image": per_image.max(),
                "small <32px (%)": (side < 32).mean() * 100,
                "medium 32-96px (%)": ((side >= 32) & (side < 96)).mean() * 100,
                "large >=96px (%)": (side >= 96).mean() * 100,
                "median side (px)": np.median(side),
                "overlapped >20% (%)": (arr[:, 2] > 0.2).mean() * 100,
            }
        )
    eda_table = pd.DataFrame(rows).set_index("split").round(1) if rows else pd.DataFrame()

    groups = pd.cut(
        meta["boxes"],
        [-1, 50, 100, 150, 200, 300, np.inf],
        labels=["0-50", "51-100", "101-150", "151-200", "201-300", "300+"],
    )
    density_groups = (pd.crosstab(groups, meta["split"], normalize="columns") * 100).round(1)
    available_cols = [s for s in ("train", "val", "test") if s in density_groups.columns]
    density_groups = density_groups[available_cols]
    return eda_table, density_groups


def _save_fig(figures_dir: Path, name: str) -> Path:
    figures_dir.mkdir(parents=True, exist_ok=True)
    out = figures_dir / f"{name}.png"
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def generate_eda_figures(
    meta: pd.DataFrame,
    objects: dict[str, np.ndarray],
    processed_dir: Path,
    figures_dir: Path,
    seed: int = 42,
) -> list[Path]:
    """Generate object size, density, occlusion/lighting, extreme, and camera-angle charts."""
    saved: list[Path] = []

    plt.figure(figsize=(8, 4))
    bins = np.linspace(0, 160, 81)
    for split, arr in objects.items():
        if len(arr) == 0:
            continue
        side = np.sqrt(arr[:, 0] * arr[:, 1])
        plt.hist(
            side,
            bins=bins,
            weights=np.full(len(side), 100 / len(side)),
            histtype="step",
            linewidth=1.8,
            color=COLORS[split],
            label=split,
        )
    for limit in (32, 96):
        plt.axvline(limit, color="gray", linestyle="--", linewidth=1)
    plt.title("Object size distribution (dashed lines: 32 px and 96 px)")
    plt.xlabel("square root of box area at 640 x 640 (px)")
    plt.ylabel("% of objects")
    plt.legend()
    saved.append(_save_fig(figures_dir, "object_size_distribution"))

    plt.figure(figsize=(8, 4))
    bins = np.linspace(0, max(10, float(meta["boxes"].max())), 41)
    for split in objects:
        n = meta.loc[meta["split"] == split, "boxes"]
        plt.hist(
            n,
            bins=bins,
            weights=np.full(len(n), 100 / len(n)),
            histtype="step",
            linewidth=1.8,
            color=COLORS[split],
            label=split,
        )
    plt.title("Shelf density")
    plt.xlabel("products per image")
    plt.ylabel("% of images")
    plt.legend()
    saved.append(_save_fig(figures_dir, "shelf_density"))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for split, arr in objects.items():
        if len(arr):
            axes[0].hist(
                arr[:, 2] * 100,
                bins=np.linspace(0, 100, 41),
                weights=np.full(len(arr), 100 / len(arr)),
                histtype="step",
                linewidth=1.8,
                color=COLORS[split],
                label=split,
            )
        v = meta.loc[meta["split"] == split, "brightness"]
        if len(v):
            axes[1].hist(
                v,
                bins=np.linspace(0, 255, 41),
                weights=np.full(len(v), 100 / len(v)),
                histtype="step",
                linewidth=1.8,
                color=COLORS[split],
                label=split,
            )
    axes[0].set(
        title="Overlap between boxes (occlusion proxy)",
        xlabel="% of a box covered by another box",
        ylabel="% of objects",
    )
    axes[1].set(
        title="Lighting",
        xlabel="mean brightness (0 dark, 255 bright)",
        ylabel="% of images",
    )
    axes[0].legend()
    saved.append(_save_fig(figures_dir, "occlusion_and_lighting"))

    train = meta[(meta["split"] == "train") & (meta["boxes"] > 0)]
    if len(train):
        picks = {
            "darkest": train["brightness"].idxmin(),
            "brightest": train["brightness"].idxmax(),
            "least sharp": train["sharpness"].idxmin(),
            "most products": train["boxes"].idxmax(),
            "fewest products": train["boxes"].idxmin(),
            "median density": (train["boxes"] - train["boxes"].median()).abs().idxmin(),
        }
        rows = [meta.loc[i] for i in picks.values()]
        titles = [f"{k}: {int(r['boxes'])} products" for k, r in zip(picks, rows)]
        saved.append(
            _plot_grid(rows, titles, processed_dir, figures_dir, "extreme_cases", cols=3, draw_boxes=True)
        )

        sample = train.sample(min(12, len(train)), random_state=seed)
        sample_rows = [r for _, r in sample.iterrows()]
        sample_titles = [r["name"] for r in sample_rows]
        saved.append(
            _plot_grid(
                sample_rows,
                sample_titles,
                processed_dir,
                figures_dir,
                "camera_angles",
                cols=4,
                draw_boxes=False,
            )
        )

    return saved


def _plot_grid(
    rows: list[Any],
    titles: list[str],
    processed_dir: Path,
    figures_dir: Path,
    filename: str,
    cols: int = 3,
    draw_boxes: bool = True,
) -> Path:
    n = len(rows)
    lines = -(-n // cols)
    fig, axes = plt.subplots(lines, cols, figsize=(4 * cols, 4.3 * lines), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, row, title in zip(axes.flat, rows, titles):
        img = Image.open(processed_dir / "images" / row["split"] / f"{row['name']}.jpg")
        if draw_boxes:
            draw = ImageDraw.Draw(img)
            lbl_lines = (processed_dir / "labels" / row["split"] / f"{row['name']}.txt").read_text(
                encoding="utf-8"
            ).splitlines()
            for box in from_yolo(lbl_lines, EXPORT_SIZE).tolist():
                draw.rectangle(box, outline="red", width=3)
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
    return _save_fig(figures_dir, filename)


def export_summary_json(
    meta: pd.DataFrame,
    quality: pd.DataFrame,
    eda_table: pd.DataFrame,
    density_groups: pd.DataFrame,
    split_table: pd.DataFrame,
    pairs: pd.DataFrame,
    settings: dict[str, Any],
    out_path: Path,
) -> None:
    """Write `summary.json` and `dataset_integrity_report.json` capturing Milestone 1 metrics."""
    def _plain(df: pd.DataFrame) -> list[dict[str, Any]]:
        return json.loads(df.reset_index().to_json(orient="records"))

    gt_dist = build_object_count_distribution(meta)
    pair_breakdown = (
        pairs.groupby(["split_a", "split_b"]).size().rename("pairs").reset_index().to_dict(orient="records")
        if len(pairs)
        else []
    )
    summary = {
        "settings": settings,
        "quality": _plain(quality),
        "eda": _plain(eda_table),
        "object_count_distribution": _plain(gt_dist),
        "density_groups": _plain(density_groups),
        "split": _plain(split_table),
        "near_duplicate_pairs": len(pairs),
        "near_duplicate_breakdown": pair_breakdown,
        "brightness": _plain(meta.groupby("split")["brightness"].describe().round(1)),
        "original_sizes": _plain(
            meta.groupby(["width", "height"])
            .size()
            .rename("images")
            .sort_values(ascending=False)
            .head(10)
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    integrity = {
        "settings": settings,
        "quality": summary["quality"],
        "split": summary["split"],
        "object_count_distribution": summary["object_count_distribution"],
        "near_duplicate_pairs": len(pairs),
        "near_duplicate_breakdown": pair_breakdown,
    }
    (out_path.parent / "dataset_integrity_report.json").write_text(
        json.dumps(integrity, indent=2), encoding="utf-8"
    )


def package_report_zip(meta_dir: Path, processed_dir: Path, out_zip_stem: Path) -> Path:
    """Bundle EDA figures, summary JSON, mapping CSVs, and data.yaml into a zip archive."""
    staging = meta_dir / "_report_staging"
    shutil.rmtree(staging, ignore_errors=True)
    if (meta_dir / "figures").exists():
        shutil.copytree(meta_dir / "figures", staging / "figures")
    for fname in ("summary.json", "dataset_integrity_report.json", "class_mapping.csv", "near_duplicate_pairs.csv"):
        src = meta_dir / fname
        if src.exists():
            staging.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, staging / fname)
    if (processed_dir / "data.yaml").exists():
        shutil.copy(processed_dir / "data.yaml", staging / "data.yaml")
    archive = shutil.make_archive(str(out_zip_stem), "zip", staging)
    shutil.rmtree(staging, ignore_errors=True)
    return Path(archive)
