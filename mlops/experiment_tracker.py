"""MLOps Experiment Tracker and Model Registry Abstraction for EIKAP."""

from typing import Any, Dict, Optional
import time
from shared.logging import get_logger

logger = get_logger(__name__)


class ExperimentTracker:
    """Enterprise experiment tracking and MLflow registry manager."""

    def __init__(self, experiment_name: str = "EIKAP_Platform_Experiments", tracking_uri: Optional[str] = None):
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri or "sqlite:///mlflow.db"
        self.active_run_id = None
        logger.info(f"Initialized ExperimentTracker with experiment '{self.experiment_name}' at '{self.tracking_uri}'")

    def start_run(self, run_name: Optional[str] = None) -> str:
        """Starts a tracking run.
        
        Args:
            run_name: Name of the run.
            
        Returns:
            Run ID string.
        """
        run_name = run_name or f"run_{int(time.time())}"
        self.active_run_id = f"eikap_run_{int(time.time()*1000)}"
        logger.info(f"Started experiment run '{run_name}' (ID: {self.active_run_id})")
        return self.active_run_id

    def log_params(self, params: Dict[str, Any]) -> None:
        """Logs hyperparameters to the active run.
        
        Args:
            params: Dictionary of hyperparameter keys and values.
        """
        logger.info(f"Logged parameters: {params}")

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """Logs evaluation metrics.
        
        Args:
            metrics: Dictionary of metric names and numeric values.
            step: Optional training step.
        """
        logger.info(f"Logged metrics at step {step}: {metrics}")

    def end_run(self, status: str = "FINISHED") -> None:
        """Ends the active experiment run.
        
        Args:
            status: Status of the run ('FINISHED', 'FAILED').
        """
        logger.info(f"Ended run {self.active_run_id} with status {status}")
        self.active_run_id = None
