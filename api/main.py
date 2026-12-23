"""FastAPI REST application for shelf photo detection, counting, and monitoring."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError

from api.schemas import FeedbackRequest, FeedbackResponse, HealthResponse, PredictionResponse
from api.service import ShelfAnalysisService


def create_app(service: ShelfAnalysisService | None = None) -> FastAPI:
    """Application factory enabling isolated unit tests and production uvicorn serving."""
    app = FastAPI(
        title="Smart Retail Inventory Detection API",
        description=(
            "Detects visible retail shelf products, counts items, flags empty/low-stock "
            "shelf areas against a configurable threshold, and logs MLOps telemetry."
        ),
        version="0.1.0",
    )
    app.state.service = service or ShelfAnalysisService()

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> dict[str, Any]:
        return request.app.state.service.health()

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    async def predict(
        request: Request,
        file: UploadFile = File(..., description="Shelf photo (JPEG/PNG/WEBP)"),
        low_stock_threshold: int = Form(10, ge=0),
        conf_threshold: float = Form(0.25, ge=0.01, le=0.99),
        iou_threshold: float = Form(0.50, ge=0.05, le=0.95),
        zone_count: int = Form(3, ge=1, le=10),
    ) -> dict[str, Any]:
        svc: ShelfAnalysisService = request.app.state.service
        payload = await file.read()
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            return svc.analyze_bytes(
                image_bytes=payload,
                filename=file.filename,
                low_stock_threshold=low_stock_threshold,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                zone_count=zone_count,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Invalid or unreadable image file.") from exc

    @app.post("/feedback", response_model=FeedbackResponse, tags=["mlops"])
    def feedback(request: Request, body: FeedbackRequest) -> dict[str, Any]:
        return request.app.state.service.record_feedback(
            event_id=body.event_id,
            predicted_count=body.predicted_count,
            true_count=body.true_count,
            notes=body.notes,
        )

    @app.get("/monitoring", tags=["mlops"])
    def monitoring(request: Request) -> dict[str, Any]:
        return request.app.state.service.monitoring_report()

    web_dir = Path("web")
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


app = create_app()
