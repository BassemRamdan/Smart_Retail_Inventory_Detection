"""Environment and artifact readiness check for Smart Retail Inventory Detection."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.core.config import load_inference_config  # noqa: E402


def main() -> int:
    required_modules = [
        "torch",
        "torchvision",
        "ultralytics",
        "fastapi",
        "uvicorn",
        "pydantic",
        "PIL",
        "yaml",
        "mlflow",
        "httpx",
    ]
    missing = []
    for mod in required_modules:
        try:
            importlib.import_module(mod)
        except Exception as exc:  # pragma: no cover
            missing.append(f"{mod} ({exc})")

    cfg = load_inference_config(ROOT / "configs" / "inference.yaml")
    model_path = ROOT / cfg["model_path"]
    registry_path = ROOT / "models" / "registry.json"
    web_index = ROOT / "web" / "index.html"

    registry = {}
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))

    report = {
        "python": sys.version.split()[0],
        "missing_packages": missing,
        "inference_config": {
            "backend": cfg.get("backend"),
            "model_version": cfg.get("model_version"),
            "model_path": str(model_path),
            "model_exists": model_path.exists(),
            "model_size_mb": round(model_path.stat().st_size / (1024 * 1024), 2) if model_path.exists() else 0.0,
            "image_size": cfg.get("image_size"),
            "conf_threshold": cfg.get("conf_threshold"),
            "iou_threshold": cfg.get("iou_threshold"),
            "max_det": cfg.get("max_det"),
        },
        "registry_active_version": registry.get("active_version"),
        "web_ui_present": web_index.exists(),
    }
    print(json.dumps(report, indent=2))
    if missing or not model_path.exists() or not web_index.exists():
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
