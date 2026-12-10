"""Shared pytest fixtures providing isolated storage and FastAPI TestClient."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest
from fastapi.testclient import TestClient

from driftguard.api.app import create_app
from driftguard.config import Settings
from driftguard.container import ServiceContainer


@pytest.fixture
def isolated_settings(tmp_path: Path) -> Settings:
    return Settings(
        storage_dir=tmp_path / "runtime",
        baseline_samples=400,
        drifted_samples=400,
        drift_window_size=60,
    )


@pytest.fixture
def container(isolated_settings: Settings) -> ServiceContainer:
    svc = ServiceContainer(settings=isolated_settings)
    svc.bootstrap()
    return svc


@pytest.fixture
def client(isolated_settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings=isolated_settings)
    with TestClient(app) as test_client:
        yield test_client
