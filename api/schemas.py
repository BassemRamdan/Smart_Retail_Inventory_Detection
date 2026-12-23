"""Pydantic schemas for the shelf-analysis REST API."""

from __future__ import annotations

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
    reason: str | None = None


class FeedbackRequest(BaseModel):
    event_id: str
    predicted_count: int = Field(ge=0)
    true_count: int = Field(ge=0)
    notes: str = ""


class FeedbackResponse(BaseModel):
    event_id: str
    abs_error: int
    recorded: bool = True
