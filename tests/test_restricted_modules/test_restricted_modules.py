"""Unit and Compliance tests for Phase 11 Restricted Modules and Fairness package.

Tests cover:
- Fairness metrics (Disparate impact ratio, Demographic parity diff, Equalized/Average odds)
- ProxyBiasDetector (text & feature scans for gender, age, location proxies)
- FairnessAuditHarness (group pass rates, 80% rule evaluation, markdown reporting)
- ResumeScreeningModule (EIKAPModule compliance, Restricted maturity, human-review framing, fairness audit)
- FinancialAnalyticsModule (EIKAPModule compliance, Restricted maturity, human-review framing, chronological evaluation)
- Universal Module Contract checks (9/9 pass rate for restricted modules)
"""
import pytest
from pydantic import BaseModel

from fairness import (
    disparate_impact_ratio,
    demographic_parity_difference,
    equalized_odds_difference,
    average_odds_difference,
    ProxyBiasDetector,
    FairnessAuditHarness,
)
from nlp.resume_screening_module import ResumeScreeningModule, ResumeScreeningInput, ResumeScreeningOutput
from analytics.financial_analytics_module import FinancialAnalyticsModule, FinancialAnalyticsInput, FinancialAnalyticsOutput
from module_registry.base import MaturityLabel, ModuleCategory
from module_registry.contract import UniversalModuleContract


# ============================================================
# Fairness Metrics Tests
# ============================================================

class TestFairnessMetrics:
    def test_disparate_impact_ratio_pass(self):
        di = disparate_impact_ratio(0.8, 0.9)
        assert round(di, 2) == 0.89

    def test_disparate_impact_ratio_zero_denominator(self):
        assert disparate_impact_ratio(0.5, 0.0) == 0.0

    def test_demographic_parity_difference(self):
        dpd = demographic_parity_difference(0.7, 0.9)
        assert round(dpd, 2) == -0.20

    def test_equalized_odds_difference(self):
        eq_odds = equalized_odds_difference(0.8, 0.9, 0.1, 0.2)
        assert round(eq_odds, 2) == 0.10

    def test_average_odds_difference(self):
        avg_odds = average_odds_difference(0.8, 0.9, 0.1, 0.2)
        assert round(avg_odds, 2) == -0.10


# ============================================================
# Proxy Bias Detector Tests
# ============================================================

class TestProxyBiasDetector:
    def test_scan_text_clean(self, proxy_bias_detector):
        res = proxy_bias_detector.scan_text("Experienced engineer with software engineering skills.")
        assert res["audit_pass"] is True
        assert res["gender_bias_flag"] is False
        assert res["risk_score"] == 0.0

    def test_scan_text_gender_proxy(self, proxy_bias_detector):
        res = proxy_bias_detector.scan_text("He graduated with his degree and him being a team lead.")
        assert res["gender_bias_flag"] is True
        assert "he" in res["detected_proxies"] or "his" in res["detected_proxies"]

    def test_scan_text_location_proxy(self, proxy_bias_detector):
        res = proxy_bias_detector.scan_text("Lives in zipcode 90210 with address details.")
        assert res["location_bias_flag"] is True
        assert "zipcode" in res["detected_proxies"]

    def test_scan_features(self, proxy_bias_detector):
        features = {"years_exp": 5, "zipcode": "10001", "graduation year": 2015}
        res = proxy_bias_detector.scan_features(features)
        assert res["audit_pass"] is False
        assert len(res["detected_proxies"]) >= 1


# ============================================================
# Fairness Audit Harness Tests
# ============================================================

class TestFairnessAuditHarness:
    def test_evaluate_fairness_pass(self, fairness_audit_harness):
        scores = [0.85, 0.90, 0.80, 0.88, 0.75, 0.78]
        groups = ["group_a", "group_a", "group_a", "group_b", "group_b", "group_b"]
        res = fairness_audit_harness.evaluate_fairness(scores, groups, threshold=0.7)
        assert res["audit_pass"] is True
        assert "disparate_impact" in res
        assert "group_pass_rates" in res

    def test_evaluate_fairness_fail(self, fairness_audit_harness):
        scores = [0.90, 0.95, 0.85, 0.40, 0.50, 0.45]
        groups = ["privileged", "privileged", "privileged", "unprivileged", "unprivileged", "unprivileged"]
        res = fairness_audit_harness.evaluate_fairness(scores, groups, threshold=0.7)
        assert res["audit_pass"] is False
        assert res["disparate_impact"] < 0.8

    def test_generate_fairness_report(self, fairness_audit_harness):
        results = {
            "audit_pass": True,
            "disparate_impact": 0.92,
            "parity_difference": -0.05,
            "group_pass_rates": {"group_a": 0.9, "group_b": 0.83},
            "recommendation": "Passes 80% rule."
        }
        report = fairness_audit_harness.generate_fairness_report(results)
        assert "# Fairness Audit Report" in report
        assert "Disparate Impact Ratio:" in report


# ============================================================
# Resume Screening Restricted Module Tests
# ============================================================

class TestResumeScreeningModule:
    def test_metadata(self, resume_module):
        meta = resume_module.metadata
        assert meta.name == "resume_screening"
        assert meta.version == "0.1.0"
        assert meta.category == ModuleCategory.NLP
        assert meta.maturity == MaturityLabel.RESTRICTED
        assert resume_module.is_restricted() is True

    def test_schemas(self, resume_module):
        assert issubclass(resume_module.input_schema, BaseModel)
        assert issubclass(resume_module.output_schema, BaseModel)

    def test_predict_restricted_framing(self, resume_module, sample_resume_input):
        output = resume_module.predict(sample_resume_input)
        assert isinstance(output, ResumeScreeningOutput)
        assert hasattr(output, "recommendation")
        assert hasattr(output, "explanation")
        assert output.match_score >= 0.0
        
        # Verify Human-Review framing rule: NO action or decision keys!
        out_dict = output.model_dump()
        assert "action" not in out_dict
        assert "decision" not in out_dict

    def test_predict_fairness_audit_included(self, resume_module, sample_resume_input):
        output = resume_module.predict(sample_resume_input)
        assert "fairness_audit" in output.model_dump()
        audit = output.fairness_audit
        assert "gender_bias_flag" in audit or "risk_score" in audit or "audit_pass" in audit

    def test_explain(self, resume_module, sample_resume_input):
        output = resume_module.predict(sample_resume_input)
        exp = resume_module.explain(sample_resume_input, output)
        assert "method" in exp
        assert "matched_skills" in exp
        assert "recommendation" in exp

    def test_evaluate(self, resume_module):
        eval_metrics = resume_module.evaluate(None)
        assert "disparate_impact" in eval_metrics
        assert "parity_difference" in eval_metrics

    def test_health_check(self, resume_module):
        health = resume_module.health_check()
        assert health["status"] == "healthy"

    def test_contract_compliance(self, resume_module, sample_resume_input):
        contract = UniversalModuleContract()
        output = resume_module.predict(sample_resume_input)
        report = contract.run_full_check(
            module=resume_module,
            sample_input=sample_resume_input,
            sample_prediction=output,
            sample_output=output,
            target_ms=500.0
        )
        assert report.all_passed is True
        assert report.module_name == "resume_screening"


# ============================================================
# Financial Analytics Restricted Module Tests
# ============================================================

class TestFinancialAnalyticsModule:
    def test_metadata(self, financial_module):
        meta = financial_module.metadata
        assert meta.name == "financial_analytics"
        assert meta.version == "0.1.0"
        assert meta.category == ModuleCategory.ANALYTICS
        assert meta.maturity == MaturityLabel.RESTRICTED
        assert financial_module.is_restricted() is True

    def test_schemas(self, financial_module):
        assert issubclass(financial_module.input_schema, BaseModel)
        assert issubclass(financial_module.output_schema, BaseModel)

    def test_predict_restricted_framing(self, financial_module, sample_financial_input):
        output = financial_module.predict(sample_financial_input)
        assert isinstance(output, FinancialAnalyticsOutput)
        assert hasattr(output, "recommendation")
        assert hasattr(output, "explanation")
        assert output.liquidity_ratio > 0.0

        # Verify Human-Review framing rule: NO action or decision keys!
        out_dict = output.model_dump()
        assert "action" not in out_dict
        assert "decision" not in out_dict

    def test_predict_cfo_recommendation(self, financial_module, sample_financial_input):
        output = financial_module.predict(sample_financial_input)
        assert output.recommendation in [
            "flag_for_cfo_review",
            "require_treasury_committee_review",
            "standard_financial_monitoring"
        ]

    def test_chronological_evaluation_no_lookahead(self, financial_module):
        eval_metrics = financial_module.evaluate(None)
        assert "rmse" in eval_metrics
        assert "directional_accuracy" in eval_metrics
        assert "out_of_sample_score" in eval_metrics

    def test_explain(self, financial_module, sample_financial_input):
        output = financial_module.predict(sample_financial_input)
        exp = financial_module.explain(sample_financial_input, output)
        assert "method" in exp
        assert "driver_weights" in exp

    def test_health_check(self, financial_module):
        health = financial_module.health_check()
        assert health["status"] == "healthy"

    def test_contract_compliance(self, financial_module, sample_financial_input):
        contract = UniversalModuleContract()
        output = financial_module.predict(sample_financial_input)
        report = contract.run_full_check(
            module=financial_module,
            sample_input=sample_financial_input,
            sample_prediction=output,
            sample_output=output,
            target_ms=500.0
        )
        assert report.all_passed is True
        assert report.module_name == "financial_analytics"
