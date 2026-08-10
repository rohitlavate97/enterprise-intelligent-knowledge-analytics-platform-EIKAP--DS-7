"""Fairness audit harness module."""
from typing import Any, Dict, List, Optional
from shared.logging import get_logger
from fairness.metrics import disparate_impact_ratio, demographic_parity_difference

logger = get_logger(__name__)

class FairnessAuditHarness:
    """Harness for conducting fairness audits."""

    def evaluate_fairness(self, scores: List[float], proxy_groups: List[str], threshold: float = 0.7, privileged_group: Optional[str] = None) -> Dict[str, Any]:
        """Evaluates fairness metrics on scores and proxy groups.
        
        Args:
            scores: List of scores to evaluate.
            proxy_groups: List of group labels corresponding to scores.
            threshold: The threshold above which a score is considered a pass.
            privileged_group: Optional name of the privileged baseline group.
            
        Returns:
            A dictionary containing audit results.
        """
        logger.info("Evaluating fairness")
        if not scores or len(scores) != len(proxy_groups):
            raise ValueError("Scores and proxy_groups must be non-empty and of same length.")
            
        group_totals: Dict[str, int] = {}
        group_passes: Dict[str, int] = {}
        
        for score, group in zip(scores, proxy_groups):
            group_totals[group] = group_totals.get(group, 0) + 1
            if score >= threshold:
                group_passes[group] = group_passes.get(group, 0) + 1
                
        group_pass_rates = {g: group_passes.get(g, 0) / group_totals[g] for g in group_totals}
        
        groups = list(group_pass_rates.keys())
        if len(groups) < 2:
            return {
                "audit_pass": True,
                "disparate_impact": 1.0,
                "parity_difference": 0.0,
                "group_pass_rates": group_pass_rates,
                "recommendation": "Only one group present. No fairness issues detected."
            }
            
        if privileged_group and privileged_group in group_pass_rates:
            privileged = privileged_group
        else:
            privileged = max(group_pass_rates, key=group_pass_rates.get)
            
        unprivileged = [g for g in groups if g != privileged][0]
        
        di = disparate_impact_ratio(group_pass_rates[unprivileged], group_pass_rates[privileged])
        dpd = demographic_parity_difference(group_pass_rates[unprivileged], group_pass_rates[privileged])
        
        audit_pass = di >= 0.8
        
        return {
            "audit_pass": audit_pass,
            "disparate_impact": di,
            "parity_difference": dpd,
            "group_pass_rates": group_pass_rates,
            "recommendation": "Passes 80% rule." if audit_pass else "Fails 80% rule, investigate disparate impact."
        }

    def generate_fairness_report(self, audit_results: Dict[str, Any]) -> str:
        """Generates a markdown summary report.
        
        Args:
            audit_results: The results from evaluate_fairness.
            
        Returns:
            A markdown formatted report.
        """
        logger.info("Generating fairness report")
        report = [
            "# Fairness Audit Report",
            f"**Audit Pass:** {'Yes' if audit_results['audit_pass'] else 'No'}",
            f"**Disparate Impact Ratio:** {audit_results.get('disparate_impact', 1.0):.3f}",
            f"**Demographic Parity Difference:** {audit_results.get('parity_difference', 0.0):.3f}",
            "",
            "## Group Pass Rates"
        ]
        
        for g, rate in audit_results.get('group_pass_rates', {}).items():
            report.append(f"- {g}: {rate:.3f}")
            
        report.extend([
            "",
            "## Recommendation",
            audit_results.get('recommendation', '')
        ])
        
        return "\n".join(report)
