"""FastAPI application factory with lifecycle bootstrap and static UI serving."""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from driftguard.api.routes import build_router
from driftguard.config import Settings
from driftguard.container import ServiceContainer


def _resolve_web_dir() -> Path:
    repo_root_web = Path(__file__).resolve().parents[3] / "web"
    if repo_root_web.exists():
        return repo_root_web
    return Path("web")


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
    application.include_router(build_router())

    web_dir = _resolve_web_dir()
    if web_dir.exists():
        application.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @application.get("/", include_in_schema=False)
        def serve_dashboard() -> FileResponse:
            return FileResponse(web_dir / "index.html")

    return application


app = create_app()
