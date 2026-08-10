"""EIKAP FastAPI Application Entry Point.

Assembles API platform routers, CORS middleware, process time & maturity headers middleware,
global exception handlers, and registers all core platform modules into `module_registry` on startup.
"""
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from shared.logging import get_logger
from module_registry.registry import module_registry
from apps.api.middleware import EIKAPMiddleware, register_exception_handlers
from apps.api.routers.auth import router as auth_router
from apps.api.routers.health import router as health_router
from apps.api.routers.modules import router as modules_router
from apps.api.routers.predict import router as predict_router
from apps.api.routers.rag_stream import router as rag_stream_router
from apps.api.routers.restricted import router as restricted_router

logger = get_logger(__name__)


def register_all_platform_modules() -> None:
    """Instantiate and register all platform business use case modules into module_registry."""
    module_factories = []

    # 1. Data Pipeline
    try:
        from data_pipeline.module import DataPipelineModule
        module_factories.append(DataPipelineModule)
    except Exception as e:
        logger.warning(f"Could not import DataPipelineModule: {e}")

    # 2. Business Analytics
    try:
        from analytics.module import BusinessAnalyticsModule
        module_factories.append(BusinessAnalyticsModule)
    except Exception as e:
        logger.warning(f"Could not import BusinessAnalyticsModule: {e}")

    # 3. Statistical Analysis
    try:
        from statistics.module import StatisticalAnalysisModule
        module_factories.append(StatisticalAnalysisModule)
    except Exception as e:
        logger.warning(f"Could not import StatisticalAnalysisModule: {e}")

    # 4. Machine Learning Modules
    try:
        from machine_learning.module import MachineLearningModule
        module_factories.append(MachineLearningModule)
    except Exception as e:
        logger.warning(f"Could not import MachineLearningModule: {e}")

    try:
        from machine_learning.churn import CustomerChurnModel
        module_factories.append(CustomerChurnModel)
    except Exception as e:
        logger.warning(f"Could not import CustomerChurnModel: {e}")

    try:
        from machine_learning.fraud import FraudDetectionModel
        module_factories.append(FraudDetectionModel)
    except Exception as e:
        logger.warning(f"Could not import FraudDetectionModel: {e}")

    try:
        from machine_learning.credit_risk import CreditRiskModel
        module_factories.append(CreditRiskModel)
    except Exception as e:
        logger.warning(f"Could not import CreditRiskModel: {e}")

    # 5. Deep Learning
    try:
        from deep_learning.module import DeepLearningModule
        module_factories.append(DeepLearningModule)
    except Exception as e:
        logger.warning(f"Could not import DeepLearningModule: {e}")

    # 6. Computer Vision
    try:
        from vision.module import ComputerVisionModule
        module_factories.append(ComputerVisionModule)
    except Exception as e:
        logger.warning(f"Could not import ComputerVisionModule: {e}")

    # 7. NLP Platform
    try:
        from nlp.module import NLPModule
        module_factories.append(NLPModule)
    except Exception as e:
        logger.warning(f"Could not import NLPModule: {e}")

    # 8. Recommendation Engine
    try:
        from recommendations.module import RecommendationModule
        module_factories.append(RecommendationModule)
    except Exception as e:
        logger.warning(f"Could not import RecommendationModule: {e}")

    # 9. RAG Platform
    try:
        from rag.module import RAGModule
        module_factories.append(RAGModule)
    except Exception as e:
        logger.warning(f"Could not import RAGModule: {e}")

    # 10. Resume Screening (Restricted)
    try:
        from nlp.resume_screening_module import ResumeScreeningModule
        module_factories.append(ResumeScreeningModule)
    except Exception as e:
        logger.warning(f"Could not import ResumeScreeningModule: {e}")

    # 11. Financial Analytics (Restricted)
    try:
        from analytics.financial_analytics_module import FinancialAnalyticsModule
        module_factories.append(FinancialAnalyticsModule)
    except Exception as e:
        logger.warning(f"Could not import FinancialAnalyticsModule: {e}")

    registered_count = 0
    for factory in module_factories:
        try:
            instance = factory()
            name = instance.metadata.name
            if name not in module_registry._modules:
                module_registry.register(instance)
                registered_count += 1
                logger.info(f"Registered EIKAP module: {name} (Maturity: {instance.metadata.maturity.value})")
        except Exception as e:
            logger.error(f"Error registering module factory {factory}: {e}")

    logger.info(f"Platform startup: {registered_count} modules registered in module_registry.")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Lifespan context manager for startup and shutdown events.
    
    Auto-registers all platform business use case modules into module_registry on startup.
    
    Args:
        app: The FastAPI application instance.
        
    Yields:
        None
    """
    logger.info("Starting up EIKAP API Platform...")
    register_all_platform_modules()
    logger.info("EIKAP API Platform startup complete.")
    yield
    logger.info("Shutting down EIKAP API Platform...")


# Assembly of FastAPI application
app = FastAPI(
    title="EIKAP API Platform",
    version="0.1.0",
    description="Enterprise Intelligent Knowledge & Analytics Platform API",
    openapi_url="/api/v1/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Register CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register EIKAPMiddleware
app.add_middleware(EIKAPMiddleware)

# Register global exception handlers
register_exception_handlers(app)

# Include all APIRouters
app.include_router(health_router)
app.include_router(auth_router)
app.include_router(modules_router)
app.include_router(predict_router)
app.include_router(rag_stream_router)
app.include_router(restricted_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("apps.api.main:app", host="0.0.0.0", port=8000, reload=True)
