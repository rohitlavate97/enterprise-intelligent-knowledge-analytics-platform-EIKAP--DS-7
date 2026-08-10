"""Pytest configuration and fixtures for End-to-End integration tests."""

import pytest
from typing import Dict, Generator
from fastapi.testclient import TestClient

from shared.logging import get_logger
from apps.api.main import app, register_all_platform_modules
from module_registry.registry import module_registry
from apps.api.dependencies import create_access_token

logger = get_logger(__name__)


@pytest.fixture(scope="session", autouse=True)
def auto_register_modules() -> None:
    """Setup fixture auto-registering all platform modules into module_registry on startup."""
    logger.info("Auto-registering all platform modules into module_registry for E2E tests.")
    register_all_platform_modules()


@pytest.fixture(scope="session")
def client() -> Generator[TestClient, None, None]:
    """Setup TestClient fixture for FastAPI API testing with lifespan context manager."""
    logger.info("Setting up TestClient for E2E API tests.")
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def auth_headers() -> Dict[str, str]:
    """Setup auth_headers fixture with valid admin JWT token."""
    token = create_access_token(data={"sub": "admin", "role": "admin"})
    return {"Authorization": f"Bearer {token}"}
