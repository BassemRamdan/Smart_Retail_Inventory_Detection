"""FastAPI REST application factory and static web UI mount."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.core.exceptions import register_exception_handlers
from api.routes.analytics import router as analytics_router
from api.routes.inference import router as inference_router
from api.routes.system import router as system_router
from api.service import ShelfAnalysisService


def create_app(service: ShelfAnalysisService | None = None) -> FastAPI:
    """Application factory enabling isolated unit tests and production uvicorn serving."""
    app = FastAPI(
        title="Smart Retail Inventory Detection API",
        description=(
            "Detects visible retail shelf products, counts items across configurable horizontal "
            "zones, flags empty/low-stock shelves, persists audit history, and tracks MLOps telemetry."
        ),
        version="1.0.0",
    )
    svc = service or ShelfAnalysisService()
    app.state.service = svc

    cors_origins = list(svc.cfg.get("cors_origins", ["*"]))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials="*" not in cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(app)

    app.include_router(system_router)
    app.include_router(inference_router)
    app.include_router(analytics_router)

    web_dir = Path("web")
    if web_dir.exists():
        app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")

    return app


app = create_app()
