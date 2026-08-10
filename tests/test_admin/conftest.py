"""Fixtures for Admin & Operations App tests."""

import pytest
import tempfile
import os

from apps.admin.audit import AuditLogger, AuditLogEntry
from apps.admin.operations import OperationsManager
from apps.cli.admin_cli import CLIAdmin


@pytest.fixture
def temp_audit_file(tmp_path):
    log_file = tmp_path / "test_restricted_audit.jsonl"
    return str(log_file)


@pytest.fixture
def audit_logger(temp_audit_file):
    return AuditLogger(log_path=temp_audit_file)


@pytest.fixture
def operations_manager():
    return OperationsManager()


@pytest.fixture
def cli_admin():
    return CLIAdmin()
