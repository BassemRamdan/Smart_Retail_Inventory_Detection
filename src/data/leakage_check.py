"""Cross-split near-duplicate detection and leakage-free split generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _bitwise_popcount(arr: np.ndarray) -> np.ndarray:
    """Count set bits per row, supporting both NumPy 2.x and NumPy 1.x."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(arr).sum(axis=1)
    as_bytes = arr.view(np.uint8).reshape(arr.shape[0], -1)
    return _POPCOUNT_LUT[as_bytes].sum(axis=1)


def find_near_duplicate_pairs(
    meta: pd.DataFrame,
    max_distance: int = 25,
) -> pd.DataFrame:
    """Find cross-split image pairs whose 256-bit dHash distance <= max_distance.

    Comparisons follow strict priority so `test` stays untouched:
    `val` vs `test`, `train` vs `val`, and `train` vs `test`.
    """
    splits = [s for s in ("train", "val", "test") if (meta["split"] == s).any()]
    bits = {
        s: np.array(
            [np.frombuffer(bytes.fromhex(h), dtype=np.uint64) for h in meta.loc[meta["split"] == s, "hash"]]
        )
        for s in splits
    }
    indices = {s: meta.index[meta["split"] == s].to_numpy() for s in splits}

    def compare(split_a: str, split_b: str) -> list[dict[str, object]]:
        if split_a not in bits or split_b not in bits or len(bits[split_a]) == 0 or len(bits[split_b]) == 0:
            return []
        found: list[dict[str, object]] = []
        for i, h in enumerate(bits[split_a]):
            distances = _bitwise_popcount(bits[split_b] ^ h)
            for j in np.flatnonzero(distances <= max_distance):
                found.append(
                    {
                        "split_a": split_a,
                        "image_a": meta.at[indices[split_a][i], "name"],
                        "split_b": split_b,
                        "image_b": meta.at[indices[split_b][j], "name"],
                        "distance": int(distances[j]),
                    }
                )
        return found

    rows = compare("val", "test") + compare("train", "val") + compare("train", "test")
    pairs = pd.DataFrame(rows, columns=["split_a", "image_a", "split_b", "image_b", "distance"])
    if len(pairs):
        pairs = pairs.sort_values("distance").reset_index(drop=True)
    return pairs


def write_clean_splits_and_yaml(
    meta: pd.DataFrame,
    pairs: pd.DataFrame,
    processed_dir: Path,
    meta_dir: Path,
) -> pd.DataFrame:
    """Exclude leaked images (`image_a`) and write split lists + portable `data.yaml`."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    pairs.to_csv(meta_dir / "near_duplicate_pairs.csv", index=False)
    removed = set(pairs["image_a"]) if len(pairs) else set()
    updated = meta.copy()
    updated["used"] = ~updated["name"].isin(removed)

    for split in ("train", "val", "test"):
        names = updated.loc[(updated["split"] == split) & updated["used"], "name"]
        (processed_dir / f"{split}.txt").write_text(
            "\n".join(f"./images/{split}/{n}.jpg" for n in names) + ("\n" if len(names) else ""),
            encoding="utf-8",
        )

    (processed_dir / "data.yaml").write_text(
        f"path: {processed_dir.resolve().as_posix()}\n"
        "train: train.txt\n"
        "val: val.txt\n"
        "test: test.txt\n"
        "names:\n"
        "  0: object\n",
        encoding="utf-8",
    )

    split_table = updated.groupby("split").agg(images=("name", "size"), used=("used", "sum"))
    split_table["removed for leakage"] = split_table["images"] - split_table["used"]
    if "boxes" in updated.columns:
        retained_boxes = updated[updated["used"]].groupby("split")["boxes"].sum().astype(int)
        split_table["annotations_used"] = retained_boxes.reindex(split_table.index, fill_value=0)
    total_used = max(1, int(split_table["used"].sum()))
    split_table["share of used (%)"] = (split_table["used"] / total_used * 100).round(1)
    return split_table.reindex(["train", "val", "test"]).dropna(how="all")
