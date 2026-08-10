import time
from typing import Dict, Any, List, Optional, Type
from pydantic import BaseModel, Field
import pandas as pd
from module_registry.base import EIKAPModule, ModuleMetadata, ModuleCategory, MaturityLabel

from statistics.hypothesis import HypothesisTester
from statistics.normality import NormalityTester
from statistics.correlation import CorrelationAnalyzer
from statistics.distribution import DistributionFitter
from statistics.feature_selection import StatisticalFeatureSelector
from statistics.reports import StatisticalReportGenerator

class StatisticalInput(BaseModel):
    target_col: str = ""
    columns: List[str] = Field(default_factory=list)
    test_type: str = "auto"
    alpha: float = 0.05

class StatisticalOutput(BaseModel):
    normality_results: Dict[str, Any]
    correlation_matrix: Dict[str, Any]
    hypothesis_tests: Dict[str, Any]
    best_distributions: Dict[str, Any]
    vif_scores: Dict[str, Any]
    summary_report: str
    execution_time_ms: float

class StatisticalAnalysisModule(EIKAPModule):
    @property
    def metadata(self) -> ModuleMetadata:
        return ModuleMetadata(
            name="statistical_analysis",
            version="0.1.0",
            description="Statistical Analysis, Hypothesis Testing & Distribution Fitting Engine",
            category=ModuleCategory.STATISTICS,
            maturity=MaturityLabel.STANDARD,
            author="EIKAP Team"
        )

    @property
    def input_schema(self) -> Type[BaseModel]:
        return StatisticalInput

    @property
    def output_schema(self) -> Type[BaseModel]:
        return StatisticalOutput

    def train(self, data: Any, **kwargs) -> Dict[str, Any]:
        return {"status": "trained"}

    def predict(self, input_data: Any, data: pd.DataFrame = None, **kwargs) -> Any:
        start = time.time()
        validated: StatisticalInput = self.validate_input(input_data)
        
        raw_data = data
        if raw_data is None:
            if isinstance(input_data, dict) and "data" in input_data:
                d = input_data["data"]
                if isinstance(d, list):
                    raw_data = pd.DataFrame({"value": d})
                elif isinstance(d, dict):
                    raw_data = pd.DataFrame(d)
            elif hasattr(input_data, "data") and getattr(input_data, "data") is not None:
                d = getattr(input_data, "data")
                if isinstance(d, list):
                    raw_data = pd.DataFrame({"value": d})
                elif isinstance(d, dict):
                    raw_data = pd.DataFrame(d)

        normality_tester = NormalityTester(alpha=validated.alpha)
        correlation_analyzer = CorrelationAnalyzer()
        dist_fitter = DistributionFitter()
        feat_selector = StatisticalFeatureSelector()
        hypothesis_tester = HypothesisTester(alpha=validated.alpha)
        reporter = StatisticalReportGenerator()

        cols = validated.columns if validated.columns else (raw_data.select_dtypes(include=['number']).columns.tolist() if raw_data is not None else [])
        
        normality_results = {}
        best_dists = {}
        if raw_data is not None:
            for c in cols:
                if c in raw_data.columns:
                    normality_results[c] = normality_tester.auto_select_test(raw_data[c]).model_dump()
                    best_dists[c] = dist_fitter.find_best_distribution(raw_data[c]).model_dump()
                    
        corr_matrix = {}
        hypothesis_tests = {}
        if raw_data is not None and len(cols) >= 2:
            if cols[0] in raw_data.columns and cols[1] in raw_data.columns:
                corr_matrix = correlation_analyzer.pearson_correlation(raw_data[cols[0]], raw_data[cols[1]])
                ht_res = hypothesis_tester.two_sample_ttest(raw_data[cols[0]], raw_data[cols[1]])
                hypothesis_tests = ht_res.model_dump() if hasattr(ht_res, "model_dump") else ht_res
            
        vif_scores = feat_selector.calculate_vif(raw_data[cols]) if raw_data is not None and len(cols) >= 2 else {}
        
        results = {
            "normality_results": normality_results,
            "hypothesis_tests": hypothesis_tests
        }
        
        report = reporter.generate_statistical_report(results)
        
        exec_time = (time.time() - start) * 1000
        
        return StatisticalOutput(
            normality_results=normality_results,
            correlation_matrix=corr_matrix,
            hypothesis_tests=hypothesis_tests,
            best_distributions=best_dists,
            vif_scores=vif_scores,
            summary_report=report,
            execution_time_ms=exec_time
        )

    def explain(self, input_data: Any, prediction: Any, **kwargs) -> Dict[str, Any]:
        pred_dict = prediction.model_dump() if hasattr(prediction, "model_dump") else (prediction if isinstance(prediction, dict) else {})
        norm = pred_dict.get("normality_results", {})
        hyp = pred_dict.get("hypothesis_tests", {})
        
        reasons = []
        if norm:
            for col, res in norm.items():
                is_norm = res.get("is_normal", True)
                p_val = res.get("p_value", 1.0)
                reasons.append(f"Column '{col}' is {'normal' if is_norm else 'non-normal'} (p={p_val:.4f}).")
                
        if hyp:
            p_val = hyp.get("p_value", 1.0)
            rej = hyp.get("reject_null", False)
            reasons.append(f"Hypothesis test {'rejected' if rej else 'failed to reject'} null hypothesis (p={p_val:.4f}).")

        explanation_str = " ".join(reasons) if reasons else "Executed statistical distribution and hypothesis tests."
        return {"explanation": explanation_str, "alpha": kwargs.get("alpha", 0.05)}

    def evaluate(self, test_data: Any, **kwargs) -> Dict[str, float]:
        return {"power": 0.8}

    def health_check(self) -> Dict[str, Any]:
        try:
            import scipy
            return {"status": "ok", "scipy_version": scipy.__version__}
        except ImportError:
            return {"status": "error", "message": "Missing dependencies"}
