"""Pydantic schemas for the shelf-analysis REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DetectionItem(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int = 0
    label: str = "object"


class ZoneItem(BaseModel):
    zone_index: int
    zone_name: str
    x_start: float
    x_end: float
    count: int
    is_low_stock: bool
    has_empty_gap: bool
    max_gap_ratio: float


class ConfidenceStats(BaseModel):
    mean: float
    min: float
    max: float
    uncertain_count: int
    uncertain_share: float


class PredictionResponse(BaseModel):
    event_id: str | None = None
    timestamp: str | None = None
    filename: str | None = None
    backend: str
    model_version: str
    image_width: int
    image_height: int
    latency_ms: float
    total_count: int
    counts_by_category: dict[str, int]
    low_stock_threshold: int
    is_low_stock: bool
    stock_status: str = Field(description="'empty', 'low', or 'ok'")
    flagged_zones: list[str]
    zones: list[ZoneItem]
    confidence_stats: ConfidenceStats
    detections: list[DetectionItem]
    queued_for_review: bool = False


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    backend: str
    model_path: str
    model_version: str | None = None
    device: str | None = None
    reason: str | None = None


class FeedbackRequest(BaseModel):
    event_id: str = Field(min_length=1)
    predicted_count: int = Field(ge=0)
    true_count: int = Field(ge=0)
    notes: str = ""


class FeedbackResponse(BaseModel):
    event_id: str
    abs_error: int
    recorded: bool = True


class HistorySummaryItem(BaseModel):
    event_id: str
    timestamp: str
    filename: str
    total_count: int
    low_stock_threshold: int
    zone_threshold: int
    stock_status: str
    is_low_stock: bool
    flagged_zones: list[str]
    zones: list[ZoneItem]
    latency_ms: float
    mean_confidence: float
    model_version: str
    has_image: bool


class HistoryListResponse(BaseModel):
    items: list[HistorySummaryItem]


class AlertItem(BaseModel):
    event_id: str
    timestamp: str
    image_reference: str
    zone_name: str
    detected_count: int
    configured_threshold: int
    total_threshold: int
    max_gap_ratio: float
    severity: str
    reason: str


class AlertsResponse(BaseModel):
    alerts: list[AlertItem]


class MonitoringResponse(BaseModel):
    summary: dict[str, Any]
    drift: dict[str, Any]
    review_queue: dict[str, Any]
