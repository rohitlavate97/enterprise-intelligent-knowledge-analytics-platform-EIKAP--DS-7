import time
from typing import Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from shared.exceptions import (
    EIKAPBaseError,
    GroundingViolationError,
    PromptInjectionError,
    RateLimitError,
)
from shared.logging import get_logger

logger = get_logger(__name__)


class EIKAPMiddleware(BaseHTTPMiddleware):
    """Middleware for EIKAP API to measure process time and surface maturity labels."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process the request and response.

        Args:
            request (Request): The incoming request.
            call_next (Callable): The next middleware or route handler.

        Returns:
            Response: The outgoing response.
        """
        start_time = time.time()
        
        response = await call_next(request)
        
        process_time_ms = (time.time() - start_time) * 1000
        response.headers["X-Process-Time"] = f"{process_time_ms:.2f}"
        
        # Surface maturity label if set in request state by route handlers
        maturity = getattr(request.state, "maturity", None)
        if maturity:
            response.headers["X-EIKAP-Maturity"] = str(maturity)
            
        return response


def register_exception_handlers(app: FastAPI) -> None:
    """Register global exception handlers for the FastAPI app.

    Args:
        app (FastAPI): The FastAPI application instance.
    """
    
    @app.exception_handler(PromptInjectionError)
    async def prompt_injection_exception_handler(request: Request, exc: PromptInjectionError):
        logger.warning(f"Prompt injection detected: {exc.message}")
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": "Prompt injection detected.",
                "error_code": "PROMPT_INJECTION_ERROR",
                "details": exc.details
            },
        )

    @app.exception_handler(GroundingViolationError)
    async def grounding_violation_exception_handler(request: Request, exc: GroundingViolationError):
        logger.warning(f"Grounding violation: {exc.message}")
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": "Grounding violation.",
                "error_code": "GROUNDING_VIOLATION",
                "details": exc.details
            },
        )

    @app.exception_handler(RateLimitError)
    async def rate_limit_exception_handler(request: Request, exc: RateLimitError):
        logger.warning(f"Rate limit exceeded: {exc.message}")
        return JSONResponse(
            status_code=429,
            content={
                "success": False,
                "error": exc.message,
                "error_code": "RATE_LIMIT_ERROR",
                "details": exc.details
            },
        )

    @app.exception_handler(EIKAPBaseError)
    async def eikap_base_exception_handler(request: Request, exc: EIKAPBaseError):
        logger.error(f"EIKAP Error ({exc.error_code}): {exc.message}")
        return JSONResponse(
            status_code=exc.http_status_code,
            content={
                "success": False,
                "error": exc.message,
                "error_code": exc.error_code,
                "details": exc.details
            },
        )

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled exception occurred")
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": "An internal server error occurred.",
                "error_code": "INTERNAL_SERVER_ERROR",
                "details": {}
            },
        )
