"""System health, readiness, model metadata, and monitoring endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.schemas import HealthResponse, MonitoringResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> dict[str, Any]:
    return request.app.state.service.health()


@router.get("/ready", response_model=HealthResponse, tags=["system"])
def ready(request: Request) -> dict[str, Any]:
    state = request.app.state.service.health()
    if not state["model_loaded"]:
        raise HTTPException(status_code=503, detail=state.get("reason") or "Model is not ready.")
    return state


@router.get("/model-info", tags=["system"])
def model_info(request: Request) -> dict[str, Any]:
    return request.app.state.service.model_info()


@router.get("/monitoring", response_model=MonitoringResponse, tags=["mlops"])
def monitoring(request: Request) -> dict[str, Any]:
    return request.app.state.service.monitoring_report()
