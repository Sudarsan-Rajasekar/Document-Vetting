"""
app/api/exception_handlers.py
──────────────────────────────
Centralised FastAPI exception handlers.

Maps every BaseAppException subclass to a clean ErrorResponse JSON body.
No stack traces, no raw exception messages, and no PII ever reach the
HTTP response — only the pre-defined safe_message and error_code.
"""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError

from app.core.exceptions import BaseAppException
from app.models.schemas import ErrorResponse
from app.core.logging import get_logger

logger = get_logger(__name__)


def register_exception_handlers(app: FastAPI) -> None:
    """
    Attach all exception handlers to the FastAPI application.
    Call this once during app startup.
    """

    # ── Our domain exceptions ──────────────────────────────────────────────
    @app.exception_handler(BaseAppException)
    async def handle_app_exception(
        request: Request, exc: BaseAppException
    ) -> JSONResponse:
        # Log the internal detail (may contain technical info) but only
        # at WARNING/ERROR — never expose it in the response.
        logger.warning(
            "Pipeline error [%s]: %s",
            exc.error_code,
            exc.internal_detail,   # internal only — not in response
        )
        body = ErrorResponse(error=exc.error_code, message=exc.safe_message)
        return JSONResponse(
            status_code=exc.http_status,
            content=body.model_dump(),
        )

    # ── FastAPI request validation errors (malformed multipart, etc.) ──────
    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning("Request validation error: %d errors", len(exc.errors()))
        body = ErrorResponse(
            error="REQUEST_VALIDATION_ERROR",
            message="The request is malformed. Please check the uploaded file and request format.",
        )
        return JSONResponse(status_code=422, content=body.model_dump())

    # ── Catch-all for unexpected errors ────────────────────────────────────
    @app.exception_handler(Exception)
    async def handle_unexpected_exception(
        request: Request, exc: Exception
    ) -> JSONResponse:
        # Log full exception type for debugging — but never the message
        # (it might contain user data from third-party libraries).
        logger.error(
            "Unexpected error [%s] on %s %s",
            type(exc).__name__,
            request.method,
            request.url.path,
            exc_info=True,
        )
        body = ErrorResponse(
            error="INTERNAL_ERROR",
            message="An unexpected internal error occurred. Please try again later.",
        )
        return JSONResponse(status_code=500, content=body.model_dump())
