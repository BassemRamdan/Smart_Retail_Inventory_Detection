"""Validation study (thresholds, max_det, size/density analysis) and one-shot held-out test runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image
from tqdm.auto import tqdm

from src.data.preprocessing import EXPORT_SIZE, boxes_to_original, from_yolo, preprocess_photo
from src.evaluation.evaluate_counting import compute_counting_metrics, counting_error_by_density
from src.evaluation.evaluate_detection import (
    evaluate_detection_by_density,
    evaluate_detection_by_size,
    evaluate_detection_dataset,
    match_predictions_single_image,
)
from src.evaluation.threshold_tuning import (
    derive_candidate_max_det_values,
    investigate_max_det,
    tune_thresholds,
)
from src.mlops.tracking import log_training_run
from src.models.counting import nms_boxes
from src.models.detector import ShelfDetector


def _collect_split_predictions(
    detector: ShelfDetector,
    processed_dir: Path,
    split: str,
    raw_conf: float = 0.05,
    raw_iou: float = 0.70,
    raw_max_det: int | None = None,
) -> tuple[list[str], list[tuple[np.ndarray, np.ndarray]], list[np.ndarray], dict[str, int]]:
    """Run detector on `split` once with an unclipped pre-NMS candidate buffer."""
    split_file = processed_dir / f"{split}.txt"
    rel_paths = [ln.strip() for ln in split_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    gt_counts_scan: list[int] = []
    ground_truths: list[np.ndarray] = []
    names: list[str] = []
    for rel in rel_paths:
        img_path = processed_dir / rel
        names.append(img_path.stem)
        with Image.open(img_path) as im:
            w, _ = im.size
        lbl_path = processed_dir / "labels" / img_path.parent.name / f"{img_path.stem}.txt"
        lbl_lines = lbl_path.read_text(encoding="utf-8").splitlines()
        gt_boxes = from_yolo(lbl_lines, size=w if w > 0 else EXPORT_SIZE)
        ground_truths.append(gt_boxes)
        gt_counts_scan.append(len(gt_boxes))

    # Ensure raw collection before NMS never silently truncates valid high-score boxes
    max_gt = max(gt_counts_scan) if gt_counts_scan else 0
    collection_cap = raw_max_det if raw_max_det is not None else max(detector.max_det, max_gt * 3, 2000)

    raw_preds: list[tuple[np.ndarray, np.ndarray]] = []
    raw_saturated = 0
    for rel in tqdm(rel_paths, desc=f"Evaluating {split}"):
        img_path = processed_dir / rel
        canvas, transform = preprocess_photo(img_path, size=detector.image_size, export_size=detector.export_size)
        boxes_sq, scores, _ = detector._infer_square(
            canvas, conf_threshold=raw_conf, iou_threshold=raw_iou, max_det=collection_cap
        )
        if len(boxes_sq) >= collection_cap:
            raw_saturated += 1
        boxes_orig = boxes_to_original(boxes_sq, transform)
        raw_preds.append((boxes_orig, scores))

    collection_diag = {
        "raw_conf": raw_conf,
        "raw_iou": raw_iou,
        "raw_collection_cap": int(collection_cap),
        "raw_saturated_images": int(raw_saturated),
        "split_max_gt": int(max_gt),
    }
    return names, raw_preds, ground_truths, collection_diag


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


def _summarize_split(
    names: list[str],
    filtered: list[tuple[np.ndarray, np.ndarray]],
    ground_truths: list[np.ndarray],
    reference_image_size: int = EXPORT_SIZE,
) -> dict[str, Any]:
    det = evaluate_detection_dataset(filtered, ground_truths)
    y_true = [len(g) for g in ground_truths]
    y_pred = [len(b) for b, _ in filtered]
    counting = compute_counting_metrics(y_true, y_pred)
    density_df = counting_error_by_density(y_true, y_pred)
    size_rows = evaluate_detection_by_size(filtered, ground_truths, reference_image_size=reference_image_size)
    density_det = evaluate_detection_by_density(filtered, ground_truths, crowded_threshold=200)

    per_image_errors: list[dict[str, Any]] = []
    for name, (p_b, p_s), gt_b in zip(names, filtered, ground_truths):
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

    return {
        "detection": det,
        "counting": counting,
        "counting_by_density": density_df.to_dict(orient="records"),
        "detection_by_size": size_rows,
        "detection_by_density": density_det["by_density_bucket"],
        "crowded_vs_standard": density_det["crowded_summary"],
        "worst_cases": worst_cases,
    }


def run_evaluation(
    model_path: Path,
    backend: str = "yolo",
    image_size: int = 960,
    max_det: int = 600,
    processed_dir: Path = Path("data/processed"),
    out_path: Path = Path("data/meta/evaluation_summary.json"),
    mlflow_cfg_path: Path = Path("configs/mlflow.yaml"),
    model_version: str = "local_tuned",
    study_max_det: bool = False,
    val_out_path: Path | None = None,
    val_only: bool = False,
    test_locked: bool = False,
    locked_conf: float | None = None,
    locked_iou: float | None = None,
) -> dict[str, Any]:
    """Run validation-only tuning/study and/or single held-out `test` evaluation."""
    detector = ShelfDetector(
        backend=backend,
        model_path=model_path,
        image_size=image_size,
        export_size=EXPORT_SIZE,
        max_det=max_det,
        model_version=model_version,
    )

    val_summary: dict[str, Any] = {}
    val_report: dict[str, Any] = {}
    val_coll: dict[str, Any] = {}
    max_det_df_records: list[dict[str, Any]] = []
    val_grid_records: list[dict[str, Any]] = []
    n_val = 0

    if test_locked:
        if locked_conf is None or locked_iou is None:
            raise ValueError("test_locked=True requires explicit locked_conf and locked_iou from validation.")
        best_conf = float(locked_conf)
        best_iou = float(locked_iou)
        resolved_max_det = int(max_det)
    else:
        val_names, val_raw, val_gt, val_coll = _collect_split_predictions(detector, processed_dir, "val")
        n_val = len(val_gt)
        val_gt_counts = [len(g) for g in val_gt]
        initial_cap = max(max_det, max(val_gt_counts) if val_gt_counts else max_det) if study_max_det else max_det

        best_params, val_grid = tune_thresholds(
            val_raw,
            val_gt,
            conf_grid=[0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
            iou_grid=[0.40, 0.45, 0.50, 0.60],
            max_det=initial_cap,
        )
        best_conf = float(best_params["conf"])
        best_iou = float(best_params["iou"])

        resolved_max_det = int(max_det)
        if study_max_det:
            candidates = derive_candidate_max_det_values(val_gt_counts)
            resolved_max_det, md_df = investigate_max_det(
                val_raw, val_gt, conf=best_conf, iou=best_iou, candidate_max_dets=candidates
            )
            max_det_df_records = md_df.to_dict(orient="records")
            best_params, val_grid = tune_thresholds(
                val_raw,
                val_gt,
                conf_grid=[0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
                iou_grid=[0.40, 0.45, 0.50, 0.60],
                max_det=resolved_max_det,
            )
            best_conf = float(best_params["conf"])
            best_iou = float(best_params["iou"])

        val_grid_records = val_grid.head(5).to_dict(orient="records")
        val_filtered = _filter_preds(val_raw, best_conf, best_iou, resolved_max_det)
        val_summary = _summarize_split(val_names, val_filtered, val_gt)
        val_report = {
            "model_path": str(model_path),
            "model_version": model_version,
            "backend": backend,
            "image_size": image_size,
            "val_images": n_val,
            "val_collection_diagnostics": val_coll,
            "selected_thresholds": {"conf": best_conf, "iou": best_iou, "max_det": resolved_max_det},
            "val_top5_grid": val_grid_records,
            "max_det_study": max_det_df_records,
            **val_summary,
        }
        target_val_path = val_out_path or (out_path if val_only else None)
        if target_val_path is not None:
            target_val_path.parent.mkdir(parents=True, exist_ok=True)
            target_val_path.write_text(json.dumps(val_report, indent=2), encoding="utf-8")

        if val_only:
            if mlflow_cfg_path.exists():
                mlflow_cfg = yaml.safe_load(mlflow_cfg_path.read_text(encoding="utf-8"))
                val_metrics = {
                    **{f"val_{k}": float(v) for k, v in val_summary["detection"].items() if isinstance(v, (int, float))},
                    **{f"val_count_{k}": float(v) for k, v in val_summary["counting"].items() if isinstance(v, (int, float))},
                }
                log_training_run(
                    tracking_uri=mlflow_cfg["tracking_uri"],
                    experiment_name=mlflow_cfg["experiment_name"],
                    run_name=f"val_{model_version}",
                    params={
                        "model_version": model_version,
                        "image_size": image_size,
                        "best_conf": best_conf,
                        "best_iou": best_iou,
                        "max_det": resolved_max_det,
                    },
                    metrics=val_metrics,
                    artifacts=[target_val_path] if target_val_path is not None else [],
                )
            return val_report

    # Single final held-out test pass using validation-locked (conf, iou, max_det)
    detector.max_det = resolved_max_det
    raw_cap_floor = max(resolved_max_det * 3, val_coll.get("raw_collection_cap", 2000), 2000)
    test_names, test_raw, test_gt, test_coll = _collect_split_predictions(
        detector,
        processed_dir,
        "test",
        raw_conf=best_conf,
        raw_iou=max(0.70, best_iou),
        raw_max_det=raw_cap_floor,
    )
    test_filtered = _filter_preds(test_raw, best_conf, best_iou, resolved_max_det)
    test_summary = _summarize_split(test_names, test_filtered, test_gt)

    summary = {
        "model_path": str(model_path),
        "model_version": model_version,
        "backend": backend,
        "image_size": image_size,
        "max_det": resolved_max_det,
        "val_images": n_val,
        "test_images": len(test_gt),
        "best_thresholds": {"conf": best_conf, "iou": best_iou, "max_det": resolved_max_det},
        "val_top5_grid": val_grid_records,
        "max_det_study": max_det_df_records,
        "val_summary": val_summary,
        "test_collection_diagnostics": test_coll,
        "test_detection": test_summary["detection"],
        "test_counting": test_summary["counting"],
        "test_counting_by_density": test_summary["counting_by_density"],
        "test_detection_by_size": test_summary["detection_by_size"],
        "test_detection_by_density": test_summary["detection_by_density"],
        "test_crowded_vs_standard": test_summary["crowded_vs_standard"],
        "worst_test_cases": test_summary["worst_cases"],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if mlflow_cfg_path.exists():
        mlflow_cfg = yaml.safe_load(mlflow_cfg_path.read_text(encoding="utf-8"))
        flat_metrics: dict[str, float] = {
            **{f"test_{k}": float(v) for k, v in test_summary["detection"].items() if isinstance(v, (int, float))},
            **{f"test_count_{k}": float(v) for k, v in test_summary["counting"].items() if isinstance(v, (int, float))},
        }
        if val_summary:
            flat_metrics.update({f"val_{k}": float(v) for k, v in val_summary["detection"].items() if isinstance(v, (int, float))})
            flat_metrics.update({f"val_count_{k}": float(v) for k, v in val_summary["counting"].items() if isinstance(v, (int, float))})
        artifacts = [out_path]
        if val_out_path is not None and val_out_path.exists():
            artifacts.append(val_out_path)
        log_training_run(
            tracking_uri=mlflow_cfg["tracking_uri"],
            experiment_name=mlflow_cfg["experiment_name"],
            run_name=f"eval_{model_version}",
            params={
                "model_version": model_version,
                "image_size": image_size,
                "best_conf": best_conf,
                "best_iou": best_iou,
                "max_det": resolved_max_det,
            },
            metrics=flat_metrics,
            artifacts=artifacts,
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune thresholds on val and evaluate held-out test set.")
    parser.add_argument("--model", type=Path, default=Path("models/best.pt"))
    parser.add_argument("--backend", type=str, default="yolo")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--max-det", type=int, default=600)
    parser.add_argument("--study-max-det", action="store_true")
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--test-locked", action="store_true")
    parser.add_argument("--conf", type=float, default=None)
    parser.add_argument("--iou", type=float, default=None)
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("data/meta/evaluation_summary.json"))
    parser.add_argument("--val-out", type=Path, default=None)
    parser.add_argument("--mlflow-cfg", type=Path, default=Path("configs/mlflow.yaml"))
    parser.add_argument("--version", type=str, default="local_tuned")
    args = parser.parse_args()

    res = run_evaluation(
        model_path=args.model,
        backend=args.backend,
        image_size=args.imgsz,
        max_det=args.max_det,
        processed_dir=args.processed_dir,
        out_path=args.out,
        mlflow_cfg_path=args.mlflow_cfg,
        model_version=args.version,
        study_max_det=args.study_max_det,
        val_out_path=args.val_out,
        val_only=args.val_only,
        test_locked=args.test_locked,
        locked_conf=args.conf,
        locked_iou=args.iou,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
