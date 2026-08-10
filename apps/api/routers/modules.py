from fastapi import APIRouter, Depends, HTTPException
from typing import Any, Dict, List
from pydantic import BaseModel
import dataclasses

from apps.api.dependencies import get_module_registry
from module_registry.base import ModuleCategory
from module_registry.contract import UniversalModuleContract, ContractReport
from shared.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/modules", tags=["Module Registry & Compliance"])

class ModuleDetailResponse(BaseModel):
    """Schema for detailed module response."""
    metadata: Dict[str, Any]
    schemas: Dict[str, Any]
    maturity_label: str
    health_status: Dict[str, Any]

@router.get("/")
async def list_modules(registry = Depends(get_module_registry)):
    """
    Lists metadata for all registered EIKAP modules.
    """
    logger.debug("Listing all registered modules")
    modules = registry.list_modules()
    return {"modules": modules}

@router.get("/{module_name}", response_model=ModuleDetailResponse)
async def get_module_detail(module_name: str, registry = Depends(get_module_registry)):
    """
    Returns detailed module metadata, schemas, maturity label (standard/restricted), and health status.
    """
    logger.debug(f"Retrieving details for module: {module_name}")
    try:
        module = registry.get(module_name)
    except KeyError:
        raise HTTPException(status_code=404, detail="Module not found")
    
    return ModuleDetailResponse(
        metadata=dataclasses.asdict(module.metadata),
        schemas={
            "input": module.input_schema.model_json_schema() if hasattr(module.input_schema, "model_json_schema") else module.input_schema.schema(),
            "output": module.output_schema.model_json_schema() if hasattr(module.output_schema, "model_json_schema") else module.output_schema.schema()
        },
        maturity_label=module.metadata.maturity.value,
        health_status=module.health_check()
    )

@router.get("/{module_name}/compliance")
async def run_compliance_check(module_name: str, registry = Depends(get_module_registry)):
    """
    Runs UniversalModuleContract.run_full_check() against target module and returns structured ContractReport JSON response.
    """
    logger.info(f"Running compliance check for module: {module_name}")
    try:
        module = registry.get(module_name)
    except KeyError:
        raise HTTPException(status_code=404, detail="Module not found")
        
    contract = UniversalModuleContract()
    report = contract.run_full_check(module)
    return report

@router.get("/category/{category_name}")
async def list_modules_by_category(category_name: str, registry = Depends(get_module_registry)):
    """
    Returns list of modules matching given ModuleCategory.
    """
    logger.debug(f"Listing modules by category: {category_name}")
    try:
        category = ModuleCategory(category_name)
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid category: {category_name}")
        
    modules = registry.list_by_category(category)
    return {"modules": modules}
