"""Fixtures for User Dashboard tests."""
import pytest
import os


@pytest.fixture
def dashboard_app_path():
    return os.path.join("apps", "dashboard", "main.py")


@pytest.fixture
def dashboard_components_dir():
    return os.path.join("apps", "dashboard", "components")
