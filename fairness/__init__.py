"""Fairness package exports for bias detection, demographic metrics, and audit harness."""

from fairness.metrics import (
    disparate_impact_ratio,
    demographic_parity_difference,
    equalized_odds_difference,
    average_odds_difference,
)
from fairness.bias_detector import ProxyBiasDetector
from fairness.audit_harness import FairnessAuditHarness

__all__ = [
    "disparate_impact_ratio",
    "demographic_parity_difference",
    "equalized_odds_difference",
    "average_odds_difference",
    "ProxyBiasDetector",
    "FairnessAuditHarness",
]
