"""Persisted analysis history, alerts, and auditor feedback endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse

from api.schemas import AlertsResponse, FeedbackRequest, FeedbackResponse, HistoryListResponse

router = APIRouter()


@router.get("/history", response_model=HistoryListResponse, tags=["analytics"])
def list_history(request: Request, limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
    return {"items": request.app.state.service.list_history(limit=limit)}


@router.get("/history/{event_id}", tags=["analytics"])
def get_history_item(request: Request, event_id: str) -> dict[str, Any]:
    return request.app.state.service.get_history_detail(event_id)


@router.get("/history/{event_id}/image", tags=["analytics"])
def get_history_image(request: Request, event_id: str) -> FileResponse:
    img_path = request.app.state.service.get_history_image_path(event_id)
    return FileResponse(img_path)


@router.get("/alerts", response_model=AlertsResponse, tags=["analytics"])
def list_alerts(request: Request, limit: int = Query(100, ge=1, le=200)) -> dict[str, Any]:
    return {"alerts": request.app.state.service.list_alerts(limit=limit)}


@router.post("/feedback", response_model=FeedbackResponse, tags=["mlops"])
def feedback(request: Request, body: FeedbackRequest) -> dict[str, Any]:
    return request.app.state.service.record_feedback(
        event_id=body.event_id,
        predicted_count=body.predicted_count,
        true_count=body.true_count,
        notes=body.notes,
    )
