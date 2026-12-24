"""Shelf photo inference and sample gallery endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from api.core.config import ALLOWED_IMAGE_EXTENSIONS
from api.schemas import PredictionResponse

router = APIRouter()


def _resolve_samples_dirs() -> list[Path]:
    return [Path("data/samples"), Path("data/processed/images/test")]


@router.post("/predict", response_model=PredictionResponse, tags=["inference"])
async def predict(
    request: Request,
    file: UploadFile = File(..., description="Shelf photo (JPEG/PNG/WEBP)"),
    low_stock_threshold: int | None = Form(None, ge=0, le=5000),
    conf_threshold: float | None = Form(None, ge=0.01, le=0.99),
    iou_threshold: float | None = Form(None, ge=0.05, le=0.95),
    max_det: int | None = Form(None, ge=1, le=5000),
    zone_count: int | None = Form(None, ge=1, le=10),
) -> dict[str, Any]:
    payload = await file.read()
    return request.app.state.service.analyze_bytes(
        image_bytes=payload,
        filename=file.filename,
        content_type=file.content_type,
        low_stock_threshold=low_stock_threshold,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
        max_det=max_det,
        zone_count=zone_count,
    )


@router.get("/samples", tags=["demo"])
def list_samples() -> dict[str, list[str]]:
    """List up to 6 held-out test shelf photos available locally for one-click demos."""
    seen: list[str] = []
    for samples_dir in _resolve_samples_dirs():
        if not samples_dir.exists():
            continue
        for p in sorted(samples_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTENSIONS and p.name not in seen:
                seen.append(p.name)
            if len(seen) >= 6:
                return {"samples": seen}
    return {"samples": seen}


@router.get("/samples/{filename}", tags=["demo"])
def get_sample(filename: str) -> FileResponse:
    """Serve a validated local held-out test photo by exact filename."""
    safe_name = Path(filename).name
    if safe_name != filename or Path(safe_name).suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Sample photo not found.")
    for samples_dir in _resolve_samples_dirs():
        if not samples_dir.exists():
            continue
        resolved_dir = samples_dir.resolve()
        target = (resolved_dir / safe_name).resolve()
        if target.parent == resolved_dir and target.is_file():
            return FileResponse(target)
    raise HTTPException(status_code=404, detail="Sample photo not found.")
