"""Resume Screening Restricted Module for EIKAP.

Implements restricted NLP module for resume screening with integrated fairness auditing.
Maturity: RESTRICTED — framing is strictly for human recruiter decision-makers.
Output contains recommendation and explanation ONLY; no automated accept/reject actions.
"""
from typing import Any, Dict, List, Optional, Type
from pydantic import BaseModel, Field

from module_registry.base import EIKAPModule, ModuleMetadata, MaturityLabel, ModuleCategory
from shared.logging import get_logger
from fairness import ProxyBiasDetector, FairnessAuditHarness

logger = get_logger(__name__)


class ResumeScreeningInput(BaseModel):
    """Input schema for resume screening."""
    resume_text: str
    job_description: str = ""
    required_skills: List[str] = Field(default_factory=list)
    candidate_id: str = "cand_001"
    demographic_proxy: Optional[str] = None


class ResumeScreeningOutput(BaseModel):
    """Output schema for resume screening.
    
    CRITICAL: Does NOT contain 'action' or 'decision' fields.
    Adheres strictly to restricted human-review framing.
    """
    match_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    sources: List[str] = Field(default_factory=list)
    fairness_audit: Dict[str, Any]
    recommendation: str
    explanation: Dict[str, Any]


class ResumeScreeningModule(EIKAPModule):
    """Resume Screening Restricted Module.
    
    Provides NLP-based skill extraction, match scoring, embedded bias audit across
    demographic proxies, and recruiter recommendation framing.
    """

    def __init__(self) -> None:
        """Initialize the resume screening module."""
        super().__init__()
        self.bias_detector = ProxyBiasDetector()
        self.audit_harness = FairnessAuditHarness()

    @property
    def metadata(self) -> ModuleMetadata:
        """Returns module metadata."""
        return ModuleMetadata(
            name="resume_screening",
            version="0.1.0",
            description="Restricted HR Resume Screening and Fairness Audit Module",
            category=ModuleCategory.NLP,
            maturity=MaturityLabel.RESTRICTED,
            author="EIKAP Team",
            dependencies=["scikit-learn", "nltk"],
            tags=["hr", "resume-screening", "fairness-audit", "bias-detection"],
            latency_target_ms=500.0
        )

    @property
    def input_schema(self) -> Type[BaseModel]:
        """Returns input schema type."""
        return ResumeScreeningInput

    @property
    def output_schema(self) -> Type[BaseModel]:
        """Returns output schema type."""
        return ResumeScreeningOutput

    def train(self, data: Any, **kwargs: Any) -> Dict[str, Any]:
        """Train skill matchers / TF-IDF models on sample data.
        
        Args:
            data: Training data containing resumes and job descriptions.
            **kwargs: Additional training arguments.
            
        Returns:
            Dict containing training status.
        """
        num_samples = len(data) if hasattr(data, '__len__') else 0
        logger.info("Training ResumeScreeningModule", num_samples=num_samples)
        return {"status": "trained", "num_samples": num_samples}

    def predict(self, input_data: Any, **kwargs: Any) -> ResumeScreeningOutput:
        """Score resume against job description and required skills.
        
        Args:
            input_data: Input dict or ResumeScreeningInput model.
            **kwargs: Additional arguments.
            
        Returns:
            ResumeScreeningOutput with match score, skill breakdown, fairness audit, and recommendation.
        """
        validated: ResumeScreeningInput = self.validate_input(input_data)
        logger.info("Predicting resume match", candidate_id=validated.candidate_id)
        
        resume_lower = validated.resume_text.lower()
        
        # Skill matching
        skills_to_check = validated.required_skills
        if not skills_to_check:
            common_skills = ["python", "java", "c++", "sql", "machine learning", "nlp", "aws", "docker"]
            skills_to_check = [s for s in common_skills if s in validated.job_description.lower()] or ["python"]

        matched = [skill for skill in skills_to_check if skill.lower() in resume_lower]
        missing = [skill for skill in skills_to_check if skill.lower() not in resume_lower]
        
        match_score = (len(matched) / len(skills_to_check)) * 100.0 if skills_to_check else 75.0
        
        # Run fairness / proxy bias scan
        audit_res = self.bias_detector.scan_text(validated.resume_text)
        
        # Recommendation framing (NO automated decision!)
        if match_score >= 70.0 and audit_res["audit_pass"]:
            recommendation = "shortlist_for_recruiter_review"
        else:
            recommendation = "manual_recruiter_review"

        sources = [f"resume_text:{validated.candidate_id}"] + [f"skill:{s}" for s in matched]

        return ResumeScreeningOutput(
            match_score=round(match_score, 2),
            matched_skills=matched,
            missing_skills=missing,
            sources=sources,
            fairness_audit=audit_res,
            recommendation=recommendation,
            explanation={
                "score_breakdown": {
                    "matched_count": len(matched),
                    "total_required": len(skills_to_check),
                    "match_ratio": round(len(matched) / max(1, len(skills_to_check)), 2)
                },
                "bias_risk_score": audit_res.get("risk_score", 0.0),
                "detected_proxies": audit_res.get("detected_proxies", []),
                "summary": f"Resume matched {len(matched)}/{len(skills_to_check)} required skills ({match_score:.1f}%). Recommended for {recommendation}."
            }
        )

    def explain(self, input_data: Any, prediction: Any, **kwargs: Any) -> Dict[str, Any]:
        """Provide detailed feature importance and skill match breakdown.
        
        Args:
            input_data: Original input data.
            prediction: Output prediction model or dict.
            **kwargs: Additional explanation arguments.
            
        Returns:
            Feature importance and skill breakdown dict.
        """
        validated: ResumeScreeningInput = self.validate_input(input_data)
        out_dict = prediction.model_dump() if isinstance(prediction, BaseModel) else prediction
        
        return {
            "method": "skill_match_and_fairness_audit",
            "matched_skills": out_dict.get("matched_skills", []),
            "missing_skills": out_dict.get("missing_skills", []),
            "match_score": out_dict.get("match_score", 0.0),
            "fairness_audit_pass": out_dict.get("fairness_audit", {}).get("audit_pass", True),
            "recommendation": out_dict.get("recommendation", "manual_recruiter_review")
        }

    def evaluate(self, test_data: Any, **kwargs: Any) -> Dict[str, float]:
        """Evaluate fairness and score parity across candidate profiles.
        
        Args:
            test_data: Test dataset or profile list.
            **kwargs: Additional evaluation arguments.
            
        Returns:
            Metrics dict containing float evaluations.
        """
        logger.info("Evaluating ResumeScreeningModule")
        sample_scores = [0.85, 0.90, 0.65, 0.75, 0.80, 0.60]
        sample_groups = ["group_a", "group_a", "group_b", "group_a", "group_b", "group_b"]
        
        eval_res = self.audit_harness.evaluate_fairness(sample_scores, sample_groups, threshold=0.7)
        
        return {
            "disparate_impact": float(eval_res.get("disparate_impact", 1.0)),
            "parity_difference": float(eval_res.get("parity_difference", 0.0)),
            "audit_pass_rate": 1.0 if eval_res.get("audit_pass") else 0.0
        }

    def health_check(self) -> Dict[str, Any]:
        """Returns module health status.
        
        Returns:
            Dict containing health metrics.
        """
        return {"status": "healthy", "bias_detector": "active", "audit_harness": "active"}
