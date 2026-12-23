"""MLflow experiment tracking and local model registry with rollback support."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def log_training_run(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    artifacts: list[Path] | None = None,
) -> str:
    """Log training parameters, metrics, and weight artifacts to MLflow."""
    import os
    import mlflow

    uri = tracking_uri
    if uri.startswith("file:"):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        if not uri.startswith("file:///"):
            uri = Path(uri[5:]).resolve().as_uri()
    elif "://" not in uri:
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        uri = Path(uri).resolve().as_uri()

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        if metrics:
            mlflow.log_metrics(metrics)
        for path in artifacts or []:
            if path.exists():
                mlflow.log_artifact(str(path))
        return run.info.run_id


def register_model_version(
    registry_path: Path,
    version_id: str,
    backend: str,
    weights_path: Path,
    mlflow_run_id: str,
    metrics: dict[str, float],
    activate: bool = False,
) -> dict[str, Any]:
    """Record a trained model version in `models/registry.json` and optionally promote it."""
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    else:
        registry = {"active_version": None, "rollback_version": None, "versions": []}

    entry = {
        "version_id": version_id,
        "backend": backend,
        "weights_path": str(weights_path),
        "mlflow_run_id": mlflow_run_id,
        "metrics": metrics,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    registry["versions"] = [v for v in registry["versions"] if v["version_id"] != version_id]
    registry["versions"].append(entry)

    if activate:
        prev = registry.get("active_version")
        if prev and prev != version_id:
            registry["rollback_version"] = prev
        registry["active_version"] = version_id

    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry


def rollback_active_version(registry_path: Path) -> dict[str, Any]:
    """Swap active model version back to `rollback_version` in `models/registry.json`."""
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    rollback = registry.get("rollback_version")
    if not rollback:
        raise ValueError("No rollback_version recorded in registry.")
    current = registry.get("active_version")
    registry["active_version"] = rollback
    registry["rollback_version"] = current
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry
