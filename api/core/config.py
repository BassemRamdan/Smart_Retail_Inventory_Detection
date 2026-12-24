"""Explicit backend configuration loader combining YAML defaults with environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
DEFAULT_MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB


def load_dotenv_if_present(dotenv_path: Path = Path(".env")) -> None:
    """Populate unset environment variables from a local `.env` file if present."""
    if not dotenv_path.exists() or not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_inference_config(config_path: Path = Path("configs/inference.yaml")) -> dict[str, Any]:
    """Load `configs/inference.yaml` and apply environment variable overrides."""
    load_dotenv_if_present()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if os.getenv("DETECTOR_BACKEND"):
        cfg["backend"] = os.environ["DETECTOR_BACKEND"]
    if os.getenv("MODEL_PATH"):
        cfg["model_path"] = os.environ["MODEL_PATH"]
    if os.getenv("MODEL_VERSION"):
        cfg["model_version"] = os.environ["MODEL_VERSION"]
    if os.getenv("IMAGE_SIZE"):
        cfg["image_size"] = int(os.environ["IMAGE_SIZE"])
    if os.getenv("EXPORT_SIZE"):
        cfg["export_size"] = int(os.environ["EXPORT_SIZE"])
    if os.getenv("CONF_THRESHOLD"):
        cfg["conf_threshold"] = float(os.environ["CONF_THRESHOLD"])
    if os.getenv("IOU_THRESHOLD"):
        cfg["iou_threshold"] = float(os.environ["IOU_THRESHOLD"])
    if os.getenv("MAX_DET"):
        cfg["max_det"] = int(os.environ["MAX_DET"])
    if os.getenv("LOW_STOCK_THRESHOLD"):
        cfg["counting"]["low_stock_threshold"] = int(os.environ["LOW_STOCK_THRESHOLD"])
    if os.getenv("SHELF_ZONES"):
        cfg["counting"]["zone_count"] = int(os.environ["SHELF_ZONES"])

    max_mb = int(os.getenv("MAX_UPLOAD_MB", "25"))
    cfg["max_upload_bytes"] = max(1, max_mb) * 1024 * 1024
    origins_raw = os.getenv("CORS_ALLOW_ORIGINS", "*")
    cfg["cors_origins"] = [o.strip() for o in origins_raw.split(",") if o.strip()] or ["*"]
    return cfg
