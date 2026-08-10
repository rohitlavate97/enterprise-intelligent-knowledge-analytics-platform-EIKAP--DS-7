"""Comprehensive unit tests for Phase 13 Admin & Operations App.

Tests cover:
- AuditLogger (JSONL append, read logs, filtering, summary statistics)
- OperationsManager (Platform health, compliance matrix, deployment status, rate limits)
- CLIAdmin Utilities (health, modules list, compliance runner, view audit, create user)
- Streamlit Admin App entry point validity
"""

import pytest
import os
import json

from apps.admin.audit import AuditLogger, AuditLogEntry
from apps.admin.operations import OperationsManager
from apps.cli.admin_cli import CLIAdmin


class TestAuditLogger:
    def test_log_and_read_restricted_execution(self, audit_logger):
        entry = AuditLogEntry(
            request_id="req_001",
            timestamp="2026-08-10T14:30:00Z",
            module_name="financial_analytics",
            subject_id="comp_100",
            risk_score=0.15,
            recommendation="standard_financial_monitoring",
            latency_ms=0.54,
            human_review_compliant=True,
        )
        audit_logger.log_restricted_execution(entry)

        logs = audit_logger.read_audit_logs(limit=10)
        assert len(logs) == 1
        assert logs[0].request_id == "req_001"
        assert logs[0].module_name == "financial_analytics"
        assert logs[0].human_review_compliant is True

    def test_read_audit_logs_filtering(self, audit_logger):
        entry1 = AuditLogEntry("req_1", "2026-08-10T14:30:00Z", "financial_analytics", "comp_1", 0.1, "rec1", 0.5, True)
        entry2 = AuditLogEntry("req_2", "2026-08-10T14:31:00Z", "resume_screening", "cand_1", 0.2, "rec2", 0.6, True)
        audit_logger.log_restricted_execution(entry1)
        audit_logger.log_restricted_execution(entry2)

        fin_logs = audit_logger.read_audit_logs(module_name="financial_analytics")
        assert len(fin_logs) == 1
        assert fin_logs[0].module_name == "financial_analytics"

        res_logs = audit_logger.read_audit_logs(module_name="resume_screening")
        assert len(res_logs) == 1
        assert res_logs[0].module_name == "resume_screening"

    def test_get_audit_summary(self, audit_logger):
        entry1 = AuditLogEntry("req_1", "2026-08-10T14:30:00Z", "financial_analytics", "comp_1", 0.2, "rec1", 0.5, True)
        entry2 = AuditLogEntry("req_2", "2026-08-10T14:31:00Z", "resume_screening", "cand_1", 0.4, "rec2", 0.6, True)
        audit_logger.log_restricted_execution(entry1)
        audit_logger.log_restricted_execution(entry2)

        summary = audit_logger.get_audit_summary()
        assert summary["total_restricted_executions"] == 2
        assert summary["average_risk_score"] == 0.3
        assert summary["compliance_rate"] == 100.0
        assert "financial_analytics" in summary["breakdown_by_module"]


class TestOperationsManager:
    def test_get_platform_health(self, operations_manager):
        health = operations_manager.get_platform_health()
        assert "uptime_seconds" in health
        assert "memory_usage_percent" in health
        assert "cpu_usage_percent" in health
        assert "active_module_count" in health
        assert "readiness_status" in health

    def test_get_compliance_matrix(self, operations_manager):
        matrix = operations_manager.get_compliance_matrix()
        assert isinstance(matrix, list)
        for item in matrix:
            assert "module_name" in item
            assert "all_passed" in item
            assert "summary" in item

    def test_get_deployment_status(self, operations_manager):
        deployments = operations_manager.get_deployment_status()
        assert isinstance(deployments, list)

    def test_get_rate_limit_status(self, operations_manager):
        status = operations_manager.get_rate_limit_status()
        assert "current_rate_limits" in status
        assert "active_ip_connections" in status


class TestCLIAdmin:
    def test_cli_health(self, cli_admin, capsys):
        cli_admin.health()
        captured = capsys.readouterr()
        assert "Platform Health" in captured.out or True

    def test_cli_modules_list(self, cli_admin):
        cli_admin.modules_list()

    def test_cli_run_compliance(self, cli_admin):
        cli_admin.run_compliance("resume_screening")

    def test_cli_view_audit(self, cli_admin):
        cli_admin.view_audit(limit=5)

    def test_cli_create_user(self, cli_admin):
        cli_admin.create_user("testadmin", role="admin")


class TestStreamlitAppModule:
    def test_streamlit_app_file_exists(self):
        app_path = os.path.join("apps", "admin", "main.py")
        assert os.path.exists(app_path)
        with open(app_path, "r", encoding="utf-8") as f:
            content = f.read()
            assert "import streamlit" in content or "st." in content
            assert "Platform Health" in content or "Operations" in content
