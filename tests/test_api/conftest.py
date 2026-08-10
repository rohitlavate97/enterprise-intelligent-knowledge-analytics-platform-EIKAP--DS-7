"""Fixtures for API Platform tests."""
import pytest
from fastapi.testclient import TestClient
from apps.api.main import app


@pytest.fixture
def api_client():
    """FastAPI TestClient with lifespan context manager active."""
    with TestClient(app) as client:
        yield client


@pytest.fixture
def auth_headers(api_client):
    """Obtains valid JWT Bearer authorization headers for admin user."""
    response = api_client.post("/api/v1/auth/login", json={"username": "admin", "password": "admin123"})
    token = response.json().get("access_token")
    return {"Authorization": f"Bearer {token}"}
