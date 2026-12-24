# Configuration Files (`configs/`)

Central YAML configuration files separating dataset preparation, training hyperparameters, API serving defaults, and MLflow tracking:

- `data.yaml` — Shard-0 SKU-110K pipeline paths, EXIF + `1280px` letterbox preprocessing, and 256-bit dHash threshold.
- `data_full.yaml` — Full 28-shard SKU-110K pipeline configuration (`data/meta_full`, isolated from Shard-0).
- `train.yaml` — Local RTX 4060 YOLO11n / YOLO11s training settings.
- `train_full.yaml` — Google Colab YOLO11s `960px` full-dataset training configuration (`save_period=2`, AMP).
- `inference.yaml` — FastAPI serving model path, image size, validation-selected thresholds (`conf`, `iou`, `max_det`), counting zone parameters, and MLOps thresholds.
- `mlflow.yaml` — SQLite MLflow tracking URI (`sqlite:///mlflow.db`), experiment name, and registered model name.
