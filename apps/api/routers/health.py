from fastapi import APIRouter, Depends
import time
from apps.api.dependencies import get_module_registry
from shared.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(tags=["System Health & Status"])

@router.get("/health")
async def health_check():
    """
    Basic system health check.
    """
    logger.debug("Health check requested")
    return {
        "status": "healthy",
        "version": "1.0.0",
        "timestamp": time.time(),
        "environment": "production"  # Assuming production or can be derived from env
    }

@router.get("/ready")
async def readiness_check(registry = Depends(get_module_registry)):
    """
    Readiness check verifying module registry and platform initialization.
    """
    logger.debug("Readiness check requested")
    is_ready = registry is not None
    return {
        "ready": is_ready
    }
