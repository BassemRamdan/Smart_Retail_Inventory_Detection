# Full-Dataset Evaluation Report (28 Shards · Google Colab)

- Model version: `full_yolo11s_960` (`imgsz=960`)
- Selected validation thresholds: `conf=0.2`, `iou=0.4`, `max_det=718`

## 1. Full Validation Metrics (`val` only)
```json
{
  "precision_50": 0.8784,
  "recall_50": 0.8881,
  "f1_50": 0.8833,
  "map_50": 0.8651,
  "map_50_95": 0.5484,
  "tp_50": 80688,
  "fp_50": 11165,
  "fn_50": 10164
}
```
```json
{
  "images": 587,
  "mae": 14.0221,
  "rmse": 26.8687,
  "mape_pct": 9.349,
  "mean_bias": 1.7053,
  "exact_match_rate": 0.0511,
  "within_1_rate": 0.1312,
  "within_5_rate": 0.3969
}
```

## 2. Final Held-Out Test Metrics (`test` one-shot evaluation)
```json
{
  "precision_50": 0.8739,
  "recall_50": 0.8945,
  "f1_50": 0.8841,
  "map_50": 0.8726,
  "map_50_95": 0.5528,
  "tp_50": 385905,
  "fp_50": 55674,
  "fn_50": 45514
}
```
```json
{
  "images": 2935,
  "mae": 13.416,
  "rmse": 22.8148,
  "mape_pct": 9.9826,
  "mean_bias": 3.4617,
  "exact_match_rate": 0.0385,
  "within_1_rate": 0.1247,
  "within_5_rate": 0.3908
}
```

## 3. Dataset Integrity Verification
```json
[
  {
    "split": "train",
    "images": 8215,
    "boxes_before": 1207815,
    "boxes_after": 1207812,
    "repeated_boxes": 3,
    "duplicate_boxes_removed": 3,
    "invalid_boxes_filtered": 0,
    "boxes_outside_photo": 3856,
    "rotated_photos": 322,
    "images_without_boxes": 0,
    "boxes_removed": 3,
    "damaged_images": 4,
    "parquet_records": 8219,
    "missing_images": 0,
    "invalid_annotations": 0,
    "verified_images": 8215,
    "verified_annotations": 1207812
  },
  {
    "split": "val",
    "images": 588,
    "boxes_before": 90968,
    "boxes_after": 90968,
    "repeated_boxes": 0,
    "duplicate_boxes_removed": 0,
    "invalid_boxes_filtered": 0,
    "boxes_outside_photo": 253,
    "rotated_photos": 29,
    "images_without_boxes": 0,
    "boxes_removed": 0,
    "damaged_images": 0,
    "parquet_records": 588,
    "missing_images": 0,
    "invalid_annotations": 0,
    "verified_images": 588,
    "verified_annotations": 90968
  },
  {
    "split": "test",
    "images": 2935,
    "boxes_before": 431419,
    "boxes_after": 431419,
    "repeated_boxes": 0,
    "duplicate_boxes_removed": 0,
    "invalid_boxes_filtered": 0,
    "boxes_outside_photo": 1327,
    "rotated_photos": 145,
    "images_without_boxes": 0,
    "boxes_removed": 0,
    "damaged_images": 1,
    "parquet_records": 2936,
    "missing_images": 0,
    "invalid_annotations": 0,
    "verified_images": 2935,
    "verified_annotations": 431419
  }
]
```