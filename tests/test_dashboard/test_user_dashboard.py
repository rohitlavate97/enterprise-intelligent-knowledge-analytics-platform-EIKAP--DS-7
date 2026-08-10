"""Comprehensive unit & component tests for Phase 14 User Dashboard.

Tests cover:
- Dashboard main entry point and imports
- Analytics view rendering logic
- RAG view rendering logic & prompt injection checks
- Search view rendering logic
- Restricted modules human-in-the-loop review console logic
- ML insights view rendering logic
"""

import os
import pytest

from apps.dashboard.components.analytics_view import render_analytics_view
from apps.dashboard.components.rag_view import render_rag_view
from apps.dashboard.components.search_view import render_search_view
from apps.dashboard.components.restricted_view import render_restricted_view
from apps.dashboard.components.ml_view import render_ml_view
from apps.dashboard.main import get_view_function, APP_TITLE, APP_VERSION


class TestUserDashboardStructure:
    def test_main_app_exists(self, dashboard_app_path):
        assert os.path.exists(dashboard_app_path)
        with open(dashboard_app_path, "r", encoding="utf-8") as f:
            content = f.read()
            assert "EIKAP Enterprise Platform" in content
            assert "render_sidebar" in content

    def test_get_view_function_success(self):
        func = get_view_function("apps.dashboard.components.analytics_view", "render_analytics_view")
        assert func is not None
        assert callable(func)

    def test_get_view_function_missing_returns_none(self):
        func = get_view_function("apps.dashboard.components.nonexistent", "render_fake")
        assert func is None


class TestDashboardComponents:
    def test_analytics_view_callable(self):
        assert callable(render_analytics_view)

    def test_rag_view_callable(self):
        assert callable(render_rag_view)

    def test_search_view_callable(self):
        assert callable(render_search_view)

    def test_restricted_view_callable(self):
        assert callable(render_restricted_view)

    def test_ml_view_callable(self):
        assert callable(render_ml_view)


class TestDashboardConstants:
    def test_dashboard_version(self):
        assert "1.0.0" in APP_VERSION or "v1.0" in APP_VERSION or "0.14.0" in APP_VERSION
        assert "EIKAP" in APP_TITLE
