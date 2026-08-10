"""Predictions & Inference Router for EIKAP API."""

import time
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from shared.logging import get_logger
from module_registry.registry import module_registry
from apps.api.dependencies import get_module_registry, check_rate_limit

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/predict", tags=["Predictions & Inference"], dependencies=[Depends(check_rate_limit)])


class PredictionResponse(BaseModel):
    module_name: str
    prediction: Any
    latency_ms: float
    maturity_label: str
    metadata: Dict[str, Any] = {}


class BatchPredictionResponse(BaseModel):
    results: List[PredictionResponse]


@router.post("/{module_name}", response_model=PredictionResponse)
async def predict(module_name: str, input_data: Dict[str, Any], response: Response, registry=Depends(get_module_registry)) -> Any:
    """Unified prediction endpoint.
    
    Retrieves module from module_registry, runs input validation, calls
    module.run_with_latency(input_data), and returns PredictionResponse JSON.
    Includes X-EIKAP-Maturity header.
    
    Args:
        module_name: Name of the registered module.
        input_data: The input data for prediction.
        response: FastAPI response object.
        registry: ModuleRegistry instance dependency.
        
    Returns:
        PredictionResponse with the result.
    """
    try:
        module = registry.get(module_name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Module '{module_name}' not found in registry.")

    try:
        result, latency = module.run_with_latency(input_data)
        if hasattr(result, "model_dump"):
            pred_data = result.model_dump()
        else:
            pred_data = result
    except Exception as e:
        logger.error("Prediction failed", exc_info=True, module_name=module_name)
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

    maturity = module.metadata.maturity.value
    response.headers["X-EIKAP-Maturity"] = maturity
    logger.info("Executed prediction", module_name=module_name, latency_ms=latency)

    return PredictionResponse(
        module_name=module_name,
        prediction=pred_data,
        latency_ms=latency,
        maturity_label=maturity
    )


@router.post("/{module_name}/explain")
async def explain_prediction(module_name: str, payload: Dict[str, Any], registry=Depends(get_module_registry)) -> Any:
    """Returns module explanation for a given prediction.
    
    Args:
        module_name: Name of the registered module.
        payload: Dict containing 'input_data' and 'prediction'.
        registry: ModuleRegistry instance dependency.
        
    Returns:
        Explanation dictionary.
    """
    try:
        module = registry.get(module_name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Module '{module_name}' not found in registry.")

    input_data = payload.get("input_data", {})
    prediction = payload.get("prediction", {})

    try:
        explanation = module.explain(input_data, prediction)
        return {"success": True, "module_name": module_name, "explanation": explanation}
    except Exception as e:
        logger.error("Explanation failed", exc_info=True, module_name=module_name)
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


@router.post("/{module_name}/evaluate")
async def evaluate_module(module_name: str, test_data: Optional[Any] = None, registry=Depends(get_module_registry)) -> Any:
    """Runs module evaluation and returns metrics.
    
    Args:
        module_name: Name of the registered module.
        test_data: Test dataset or parameters.
        registry: ModuleRegistry instance dependency.
        
    Returns:
        Evaluation metrics dictionary.
    """
    try:
        module = registry.get(module_name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Module '{module_name}' not found in registry.")

    try:
        metrics = module.evaluate(test_data)
        return {"success": True, "module_name": module_name, "metrics": metrics}
    except Exception as e:
        logger.error("Evaluation failed", exc_info=True, module_name=module_name)
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


@router.post("/batch/{module_name}", response_model=BatchPredictionResponse)
async def batch_predict(module_name: str, input_items: List[Dict[str, Any]], response: Response, registry=Depends(get_module_registry)) -> Any:
    """Accepts list of items, executes module predict for each item.
    
    Args:
        module_name: Name of the registered module.
        input_items: List of input dictionaries.
        response: FastAPI response object.
        registry: ModuleRegistry instance dependency.
        
    Returns:
        BatchPredictionResponse with list of results.
    """
    try:
        module = registry.get(module_name)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Module '{module_name}' not found in registry.")

    maturity = module.metadata.maturity.value
    response.headers["X-EIKAP-Maturity"] = maturity
    results = []

    try:
        for item in input_items:
            res, latency = module.run_with_latency(item)
            pred_data = res.model_dump() if hasattr(res, "model_dump") else res
            results.append(PredictionResponse(
                module_name=module_name,
                prediction=pred_data,
                latency_ms=latency,
                maturity_label=maturity
            ))
    except Exception as e:
        logger.error("Batch prediction failed", exc_info=True, module_name=module_name)
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

    return BatchPredictionResponse(results=results)
