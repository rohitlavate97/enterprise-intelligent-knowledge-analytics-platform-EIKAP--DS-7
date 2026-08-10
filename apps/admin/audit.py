import json
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any
from pathlib import Path

from shared.logging import get_logger

logger = get_logger(__name__)

@dataclass
class AuditLogEntry:
    """Represents a single entry in the restricted execution audit log.

    Attributes:
        request_id (str): Unique identifier for the request.
        timestamp (str): ISO 8601 formatted timestamp.
        module_name (str): Name of the module executing.
        subject_id (str): Identifier of the subject (e.g., user or agent).
        risk_score (Optional[float]): Computed risk score of the execution, if applicable.
        recommendation (str): Recommendation or action taken (e.g., ALLOW, DENY).
        latency_ms (float): Execution latency in milliseconds.
        human_review_compliant (bool): Whether human review compliance was met.
    """
    request_id: str
    timestamp: str
    module_name: str
    subject_id: str
    risk_score: Optional[float]
    recommendation: str
    latency_ms: float
    human_review_compliant: bool

class AuditLogger:
    """Manages reading and writing of restricted execution audit logs."""

    def __init__(self, log_path: str = "logs/restricted_audit.jsonl") -> None:
        """Initializes the AuditLogger.

        Args:
            log_path (str): Path to the JSONL log file. Defaults to "logs/restricted_audit.jsonl".
        """
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"AuditLogger initialized with path {self.log_path}")

    def log_restricted_execution(self, entry: AuditLogEntry) -> None:
        """Writes a structured JSON line to the audit file.

        Args:
            entry (AuditLogEntry): The log entry to write.
        """
        try:
            with open(self.log_path, 'a', encoding='utf-8') as f:
                json.dump(asdict(entry), f)
                f.write('\n')
        except Exception as e:
            logger.error(f"Failed to write audit log entry: {e}")

    def read_audit_logs(self, limit: int = 100, module_name: Optional[str] = None) -> List[AuditLogEntry]:
        """Reads and parses audit entries sorted by timestamp descending.

        Args:
            limit (int): Maximum number of entries to return. Defaults to 100.
            module_name (Optional[str]): Filter by module name. Defaults to None.

        Returns:
            List[AuditLogEntry]: List of parsed audit log entries.
        """
        if not self.log_path.exists():
            return []

        entries = []
        try:
            with open(self.log_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                        entry = AuditLogEntry(**data)
                        if module_name is None or entry.module_name == module_name:
                            entries.append(entry)
                    except (json.JSONDecodeError, TypeError) as e:
                        logger.warning(f"Failed to parse log line: {e}")
                        
        except Exception as e:
            logger.error(f"Failed to read audit logs: {e}")
            return []

        # Sort by timestamp descending
        entries.sort(key=lambda x: x.timestamp, reverse=True)
        return entries[:limit]

    def get_audit_summary(self) -> Dict[str, Any]:
        """Calculates a summary of the audit logs.

        Returns:
            Dict[str, Any]: Summary containing total restricted executions, breakdown by module, 
                            average risk score, and compliance rate.
        """
        entries = self.read_audit_logs(limit=10000) 
        
        total_executions = len(entries)
        if total_executions == 0:
            return {
                "total_restricted_executions": 0,
                "breakdown_by_module": {},
                "average_risk_score": 0.0,
                "compliance_rate": 100.0
            }

        breakdown_by_module: Dict[str, int] = {}
        total_risk_score = 0.0
        risk_score_count = 0
        compliant_count = 0

        for entry in entries:
            breakdown_by_module[entry.module_name] = breakdown_by_module.get(entry.module_name, 0) + 1
            
            if entry.risk_score is not None:
                total_risk_score += entry.risk_score
                risk_score_count += 1
                
            if entry.human_review_compliant:
                compliant_count += 1

        avg_risk_score = round(total_risk_score / risk_score_count, 4) if risk_score_count > 0 else 0.0
        compliance_rate = round((compliant_count / total_executions) * 100, 2)

        return {
            "total_restricted_executions": total_executions,
            "breakdown_by_module": breakdown_by_module,
            "average_risk_score": avg_risk_score,
            "compliance_rate": compliance_rate
        }
