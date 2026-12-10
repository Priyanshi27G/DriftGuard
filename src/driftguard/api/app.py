"""FastAPI application factory with lifecycle bootstrap and static UI serving."""

from __future__ import annotations

import math
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from driftguard.api.routes import build_router
from driftguard.config import Settings
from driftguard.container import ServiceContainer


def _resolve_web_dir() -> Path:
    repo_root_web = Path(__file__).resolve().parents[3] / "web"
    if repo_root_web.exists():
        return repo_root_web
    return Path("web")


def _sanitize_json_value(val: Any) -> Any:
    if isinstance(val, float) and not math.isfinite(val):
        return str(val)
    if isinstance(val, list):
        return [_sanitize_json_value(item) for item in val]
    if isinstance(val, tuple):
        return [_sanitize_json_value(item) for item in val]
    if isinstance(val, dict):
        return {k: _sanitize_json_value(v) for k, v in val.items()}
    return val


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a FastAPI DriftGuard application instance."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        container = ServiceContainer(settings=settings)
        container.bootstrap()
        app_instance.state.container = container
        app_instance.state.started_at = time.monotonic()
        yield

    application = FastAPI(
        title="DriftGuard MLOps Platform",
        description="Self-Healing Real-Time Fraud Detection with Drift Monitoring & Continuous Training",
        version="0.1.0",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_errors = _sanitize_json_value(list(exc.errors()))
        return JSONResponse(
            status_code=422,
            content={"detail": jsonable_encoder(safe_errors)},
        )

    application.include_router(build_router())

    web_dir = _resolve_web_dir()
    if web_dir.exists():
        application.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @application.get("/", include_in_schema=False)
        def serve_dashboard() -> FileResponse:
            return FileResponse(web_dir / "index.html")

    return application


app = create_app()
