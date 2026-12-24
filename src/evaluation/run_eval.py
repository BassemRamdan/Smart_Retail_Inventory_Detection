"""Held-out evaluation and validation threshold tuning runner (Milestone 2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image
from tqdm.auto import tqdm

from src.data.preprocessing import EXPORT_SIZE, from_yolo
from src.evaluation.evaluate_counting import compute_counting_metrics, counting_error_by_density
from src.evaluation.evaluate_detection import (
    evaluate_detection_dataset,
    match_predictions_single_image,
)
from src.evaluation.threshold_tuning import tune_thresholds
from src.mlops.tracking import log_training_run
from src.models.counting import nms_boxes
from src.models.detector import ShelfDetector


def _collect_split_predictions(
    detector: ShelfDetector,
    processed_dir: Path,
    split: str,
    raw_conf: float = 0.05,
    raw_iou: float = 0.70,
) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]], list[np.ndarray]]:
    """Run detector on `split` once at low conf so `(conf, iou)` can be swept cleanly."""
    split_file = processed_dir / f"{split}.txt"
    rel_paths = [ln.strip() for ln in split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    raw_preds: list[tuple[np.ndarray, np.ndarray]] = []
    ground_truths: list[np.ndarray] = []
    names: list[str] = []

    for rel in tqdm(rel_paths, desc=f"Evaluating {split}"):
        img_path = processed_dir / rel
        names.append(img_path.stem)
        with Image.open(img_path) as im:
            w, _ = im.size
        lbl_path = processed_dir / "labels" / img_path.parent.name / f"{img_path.stem}.txt"
        lbl_lines = lbl_path.read_text(encoding="utf-8").splitlines()
        gt_boxes = from_yolo(lbl_lines, size=w if w > 0 else EXPORT_SIZE)
        ground_truths.append(gt_boxes)

        canvas, transform = __import__(
            "src.data.preprocessing", fromlist=["preprocess_photo"]
        ).preprocess_photo(img_path, size=detector.image_size, export_size=detector.export_size)
        boxes_sq, scores, _ = detector._infer_square(
            canvas, conf_threshold=raw_conf, iou_threshold=raw_iou, max_det=detector.max_det
        )
        boxes_orig = __import__(
            "src.data.preprocessing", fromlist=["boxes_to_original"]
        ).boxes_to_original(boxes_sq, transform)
        raw_preds.append((boxes_orig, scores))

    return names, raw_preds, ground_truths


def _filter_preds(
    raw_preds: list[tuple[np.ndarray, np.ndarray]],
    conf: float,
    iou: float,
    max_det: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    filtered: list[tuple[np.ndarray, np.ndarray]] = []
    for boxes, scores in raw_preds:
        mask = scores >= conf
        b, s = boxes[mask], scores[mask]
        keep = nms_boxes(b, s, iou_threshold=iou)[:max_det]
        filtered.append((b[keep], s[keep]))
    return filtered


def run_evaluation(
    model_path: Path,
    backend: str = "yolo",
    image_size: int = 960,
    max_det: int = 600,
    processed_dir: Path = Path("data/processed"),
    out_path: Path = Path("data/meta/evaluation_summary.json"),
    mlflow_cfg_path: Path = Path("configs/mlflow.yaml"),
    model_version: str = "local_tuned",
) -> dict[str, Any]:
    """Tune `(conf, iou)` on `val`, evaluate detection and counting separately on `test`."""
    detector = ShelfDetector(
        backend=backend,
        model_path=model_path,
        image_size=image_size,
        export_size=EXPORT_SIZE,
        max_det=max_det,
        model_version=model_version,
    )

    _, val_raw, val_gt = _collect_split_predictions(detector, processed_dir, "val")
    best_params, val_grid = tune_thresholds(
        val_raw,
        val_gt,
        conf_grid=[0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
        iou_grid=[0.40, 0.45, 0.50, 0.60],
        max_det=max_det,
    )
    best_conf = float(best_params["conf"])
    best_iou = float(best_params["iou"])

    test_names, test_raw, test_gt = _collect_split_predictions(detector, processed_dir, "test")
    test_filtered = _filter_preds(test_raw, best_conf, best_iou, max_det)

    test_detection = evaluate_detection_dataset(test_filtered, test_gt)
    y_true = [len(g) for g in test_gt]
    y_pred = [len(b) for b, _ in test_filtered]
    test_counting = compute_counting_metrics(y_true, y_pred)
    density_df = counting_error_by_density(y_true, y_pred)

    # Error analysis: top missed (FN) and overcounted (FP) test samples
    per_image_errors: list[dict[str, Any]] = []
    for name, (p_b, p_s), gt_b in zip(test_names, test_filtered, test_gt):
        _, tp, fp, fn = match_predictions_single_image(p_b, p_s, gt_b, iou_threshold=0.50)
        per_image_errors.append(
            {
                "image": name,
                "true_count": int(len(gt_b)),
                "pred_count": int(len(p_b)),
                "count_diff": int(len(p_b) - len(gt_b)),
                "abs_error": int(abs(len(p_b) - len(gt_b))),
                "tp": tp,
                "fp_duplicates_or_extra": fp,
                "fn_missed": fn,
            }
        )
    worst_cases = sorted(per_image_errors, key=lambda r: r["abs_error"], reverse=True)[:5]

    summary = {
        "model_path": str(model_path),
        "model_version": model_version,
        "backend": backend,
        "image_size": image_size,
        "max_det": max_det,
        "val_images": len(val_gt),
        "test_images": len(test_gt),
        "best_thresholds": {"conf": best_conf, "iou": best_iou},
        "val_top5_grid": val_grid.head(5).to_dict(orient="records"),
        "test_detection": test_detection,
        "test_counting": test_counting,
        "test_counting_by_density": density_df.to_dict(orient="records"),
        "worst_test_cases": worst_cases,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if mlflow_cfg_path.exists():
        mlflow_cfg = yaml.safe_load(mlflow_cfg_path.read_text(encoding="utf-8"))
        flat_metrics = {
            **{f"test_{k}": float(v) for k, v in test_detection.items() if isinstance(v, (int, float))},
            **{f"test_count_{k}": float(v) for k, v in test_counting.items() if isinstance(v, (int, float))},
        }
        log_training_run(
            tracking_uri=mlflow_cfg["tracking_uri"],
            experiment_name=mlflow_cfg["experiment_name"],
            run_name=f"eval_{model_version}",
            params={
                "model_version": model_version,
                "image_size": image_size,
                "best_conf": best_conf,
                "best_iou": best_iou,
                "max_det": max_det,
            },
            metrics=flat_metrics,
            artifacts=[out_path],
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune thresholds on val and evaluate held-out test set.")
    parser.add_argument("--model", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--backend", type=str, default="yolo")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--max-det", type=int, default=600)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("data/meta/evaluation_summary.json"))
    parser.add_argument("--version", type=str, default="local_tuned")
    args = parser.parse_args()

    res = run_evaluation(
        model_path=args.model,
        backend=args.backend,
        image_size=args.imgsz,
        max_det=args.max_det,
        processed_dir=args.processed_dir,
        out_path=args.out,
        model_version=args.version,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
