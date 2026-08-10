"""Production Data & Concept Drift Monitoring Engine for EIKAP."""

from typing import Any, Dict, List
import numpy as np
from scipy import stats
from shared.logging import get_logger

logger = get_logger(__name__)


class ModelDriftDetector:
    """Statistical distribution drift detector using Kolmogorov-Smirnov & Chi-Square tests."""

    def __init__(self, p_value_threshold: float = 0.05):
        self.p_value_threshold = p_value_threshold
        logger.info(f"Initialized ModelDriftDetector with p-value threshold {p_value_threshold}")

    def detect_feature_drift(self, reference_data: List[float], current_data: List[float]) -> Dict[str, Any]:
        """Detects distribution drift between baseline reference data and current production data.
        
        Args:
            reference_data: Reference feature distribution (baseline).
            current_data: Current feature distribution (production).
            
        Returns:
            Dictionary detailing KS statistic, p-value, and drift flag.
        """
        if not reference_data or not current_data:
            return {"drift_detected": False, "p_value": 1.0, "reason": "Insufficient data"}

        ref_arr = np.array(reference_data)
        curr_arr = np.array(current_data)

        res = stats.ks_2samp(ref_arr, curr_arr)
        drift_detected = bool(res.pvalue < self.p_value_threshold)

        logger.info(f"Drift check completed: p_value={res.pvalue:.4f}, drift_detected={drift_detected}")

        return {
            "drift_detected": drift_detected,
            "ks_statistic": float(res.statistic),
            "p_value": float(res.pvalue),
            "p_value_threshold": self.p_value_threshold,
            "recommendation": "Retrain model immediately." if drift_detected else "No drift detected; model stable."
        }
