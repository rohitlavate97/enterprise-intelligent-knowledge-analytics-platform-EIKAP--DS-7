"""Restricted Use-Case Modules Router for EIKAP API."""

import time
import uuid
from typing import Any, Dict
from fastapi import APIRouter, HTTPException, Response, Depends
from pydantic import BaseModel, Field

from shared.logging import get_logger
from module_registry.registry import module_registry
from apps.api.dependencies import get_module_registry, check_rate_limit

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/restricted", tags=["Restricted Use-Case Modules"], dependencies=[Depends(check_rate_limit)])


class RestrictedPredictionResponse(BaseModel):
    module_name: str
    prediction: Any
    latency_ms: float
    maturity_label: str = "restricted"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RestrictedInput(BaseModel):
    subject_id: str = "subj_001"
    data: Dict[str, Any] = Field(default_factory=dict)


def validate_restricted_output(output: Dict[str, Any]) -> None:
    """Validates that outputs adhere to Restricted Human-Review Framing.
    
    Ensures NO action/decision keys exist, and recommendation & explanation are present.
    
    Args:
        output: Prediction output dictionary.
        
    Raises:
        ValueError: If validation fails.
    """
    forbidden_keys = {"action", "decision", "approve", "reject", "hire", "fire", "auto_approve"}
    output_keys = {k.lower() for k in output.keys()}

    if forbidden_keys.intersection(output_keys):
        raise ValueError("Output contains forbidden automated action/decision keys.")

    if "recommendation" not in output_keys and "explanation" not in output_keys:
        raise ValueError("Output must contain 'recommendation' and 'explanation' keys for human review.")


def execute_restricted_module(
    module_name: str,
    input_data: RestrictedInput,
    response: Response,
    registry=Depends(get_module_registry)
) -> RestrictedPredictionResponse:
    """Executes a restricted module with audit logging and output validation.
    
    Args:
        module_name: Registered name of the restricted module.
        input_data: The input payload containing subject_id and data.
        response: FastAPI response object.
        registry: ModuleRegistry dependency.
        
    Returns:
        RestrictedPredictionResponse with maturity_label="restricted".
    """
    try:
        module = registry.get(module_name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Restricted module '{module_name}' not found in registry.")

    request_id = str(uuid.uuid4())
    start_time = time.time()

    try:
        raw_result, latency = module.run_with_latency(input_data.data)
        out_dict = raw_result.model_dump() if hasattr(raw_result, "model_dump") else (raw_result if isinstance(raw_result, dict) else {"recommendation": str(raw_result), "explanation": {}})

        validate_restricted_output(out_dict)

        # Audit logging for restricted module invocation
        logger.info(
            "Restricted module execution audit",
            request_id=request_id,
            module_name=module_name,
            subject_id=input_data.subject_id,
            recommendation=out_dict.get("recommendation"),
            latency_ms=latency
        )

        response.headers["X-EIKAP-Maturity"] = "restricted"

        return RestrictedPredictionResponse(
            module_name=module_name,
            prediction=out_dict,
            latency_ms=latency,
            maturity_label="restricted",
            metadata={"request_id": request_id, "subject_id": input_data.subject_id}
        )

    except ValueError as ve:
        logger.error("Restricted output validation failed", exc_info=True, request_id=request_id)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error("Restricted module execution failed", exc_info=True, request_id=request_id)
        raise HTTPException(status_code=500, detail=f"Restricted module execution error: {str(e)}")


@router.post("/fraud_detection", response_model=RestrictedPredictionResponse)
async def fraud_detection(input_data: RestrictedInput, response: Response, registry=Depends(get_module_registry)) -> Any:
    """Restricted endpoint for fraud detection."""
    return execute_restricted_module("fraud_detection", input_data, response, registry)


@router.post("/credit_risk", response_model=RestrictedPredictionResponse)
async def credit_risk(input_data: RestrictedInput, response: Response, registry=Depends(get_module_registry)) -> Any:
    """Restricted endpoint for credit risk assessment."""
    return execute_restricted_module("credit_risk", input_data, response, registry)


@router.post("/resume_screening", response_model=RestrictedPredictionResponse)
async def resume_screening(input_data: RestrictedInput, response: Response, registry=Depends(get_module_registry)) -> Any:
    """Restricted endpoint for resume screening."""
    return execute_restricted_module("resume_screening", input_data, response, registry)


@router.post("/financial_analytics", response_model=RestrictedPredictionResponse)
async def financial_analytics(input_data: RestrictedInput, response: Response, registry=Depends(get_module_registry)) -> Any:
    """Restricted endpoint for financial analytics."""
    return execute_restricted_module("financial_analytics", input_data, response, registry)
