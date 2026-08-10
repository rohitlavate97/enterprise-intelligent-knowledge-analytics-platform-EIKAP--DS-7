"""Fixtures for Phase 11 Restricted Modules & Fairness tests."""
import pytest

from fairness import (
    disparate_impact_ratio,
    demographic_parity_difference,
    equalized_odds_difference,
    average_odds_difference,
    ProxyBiasDetector,
    FairnessAuditHarness,
)
from nlp.resume_screening_module import ResumeScreeningModule, ResumeScreeningInput
from analytics.financial_analytics_module import FinancialAnalyticsModule, FinancialAnalyticsInput


@pytest.fixture
def proxy_bias_detector():
    return ProxyBiasDetector()


@pytest.fixture
def fairness_audit_harness():
    return FairnessAuditHarness()


@pytest.fixture
def resume_module():
    return ResumeScreeningModule()


@pytest.fixture
def financial_module():
    return FinancialAnalyticsModule()


@pytest.fixture
def sample_resume_input():
    return {
        "resume_text": "Experienced Python engineer with 5 years experience in machine learning, SQL, AWS, and Docker. Graduated in 2018.",
        "job_description": "Looking for a Senior Python developer with machine learning and cloud experience.",
        "required_skills": ["python", "sql", "machine learning", "aws", "docker"],
        "candidate_id": "cand_101",
    }


@pytest.fixture
def sample_financial_input():
    return {
        "company_id": "comp_tech_corp",
        "revenue_history": [500000.0, 520000.0, 540000.0, 535000.0],
        "cash_flow_history": [100000.0, 110000.0, 105000.0],
        "current_assets": 1200000.0,
        "current_liabilities": 600000.0,
        "total_debt": 300000.0,
        "total_equity": 900000.0,
        "operating_expenses": 180000.0,
    }
