"""
app/main.py
------------
FastAPI application entry point.

Exception handling is now fully delegated to
app/api/exception_handlers.py via register_exception_handlers().
The inline _STATUS_MAP handler has been removed -- exception_handlers.py
covers BaseAppException, RequestValidationError, and a catch-all Exception,
and uses safe_message so raw error details never reach the client.

Changes vs previous:
  * setup_logging() is called first inside lifespan so the file handler
    is active before any other startup code runs.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, Depends, Form

from app.auth.database import init_db
from app.auth.dependencies import get_current_active_user
from app.auth.models import User
from app.auth.router import router as auth_router
from app.api.exception_handlers import register_exception_handlers
from app.core.config import get_settings, Settings
from app.core.logging import get_logger, setup_logging   # setup_logging added
from app.services.pipeline import process_document

logger = get_logger(__name__)


# -- Lifespan -----------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialise logging FIRST so every subsequent log line goes to both
    # the console and the daily rotating log file.
    setup_logging()

    logger.info("Starting up -- initialising database...")
    await init_db()
    logger.info("Database ready.")
    yield
    logger.info("Shutting down.")


# -- App factory --------------------------------------------------------------

def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )

    # Routers
    app.include_router(auth_router)

    # Exception handlers (replaces the inline _STATUS_MAP block)
    register_exception_handlers(app)

    # -- Routes ---------------------------------------------------------------

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": settings.app_version}

    @app.post("/extract")
    async def extract_document(
        file: UploadFile = File(...),
        custom_instructions: str | None = Form(default=None),
        special_instructions: str | None = Form(default=None),
        run_validation: bool = Form(default=False),
        settings: Settings = Depends(get_settings),
        current_user: User = Depends(get_current_active_user),
    ):
        """
        Upload an insurance document and receive structured extraction.

        Requires:
            Authorization: Bearer <JWT>

        Form fields:
            file                 -- PDF, XLSX, CSV, DOCX, or TXT
            custom_instructions  -- (optional) per-request free-text LLM hints
            special_instructions -- (optional) persistent instructions appended
                                    to server-side .txt file and included in
                                    every future request automatically
            run_validation       -- (optional, default False) set to True to
                                    run malicious-content + payment-file checks
        """
        return await process_document(
            file,
            settings,
            current_user=current_user,
            custom_instructions=custom_instructions,
            special_instructions=special_instructions,
            run_validation=run_validation,
        )

    return app


app = create_app()