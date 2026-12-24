"""Domain exception types and unified FastAPI exception handlers."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.core.logging import get_logger

logger = get_logger("retail_vision.exceptions")


class ApiDomainError(Exception):
    """Base error mapped cleanly to an HTTP status and structured error body."""

    def __init__(self, status_code: int, detail: str, error_code: str = "api_error") -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.error_code = error_code


class EmptyUploadError(ApiDomainError):
    def __init__(self, detail: str = "Uploaded file is empty.") -> None:
        super().__init__(400, detail, "empty_upload")


class PayloadTooLargeError(ApiDomainError):
    def __init__(self, max_mb: int) -> None:
        super().__init__(413, f"Uploaded file exceeds the {max_mb} MB size limit.", "payload_too_large")


class UnsupportedMediaError(ApiDomainError):
    def __init__(self, detail: str = "Unsupported image format. Upload JPEG, PNG, or WEBP.") -> None:
        super().__init__(415, detail, "unsupported_media_type")


class InvalidImageError(ApiDomainError):
    def __init__(self, detail: str = "Invalid, corrupted, or unreadable image file.") -> None:
        super().__init__(400, detail, "invalid_image")


class ModelNotReadyError(ApiDomainError):
    def __init__(self, detail: str = "Detector model is not loaded.") -> None:
        super().__init__(503, detail, "model_not_ready")


class RecordNotFoundError(ApiDomainError):
    def __init__(self, detail: str = "Requested record was not found.") -> None:
        super().__init__(404, detail, "not_found")


def register_exception_handlers(app: FastAPI) -> None:
    """Attach consistent JSON exception responses across all API routes."""

    @app.exception_handler(ApiDomainError)
    async def _domain_error_handler(_request: Request, exc: ApiDomainError) -> JSONResponse:
        logger.warning("Domain error [%s %s]: %s", exc.status_code, exc.error_code, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error_code": exc.error_code},
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = " -> ".join(str(p) for p in first.get("loc", []))
        msg = f"Invalid request parameter ({loc}): {first.get('msg', 'validation failed')}".strip()
        logger.warning("Validation error: %s", msg)
        return JSONResponse(
            status_code=422,
            content={"detail": msg, "error_code": "validation_error", "errors": exc.errors()},
        )

    @app.exception_handler(HTTPException)
    async def _http_error_handler(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail, "error_code": "http_error"},
        )

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error during shelf analysis.", "error_code": "internal_error"},
        )
