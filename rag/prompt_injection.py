import re
from typing import Dict, Any, List
from shared.logging import get_logger
from shared.exceptions import PromptInjectionError

logger = get_logger(__name__)

class PromptInjectionDefender:
    """
    Defends against prompt injection attempts.
    """

    _INJECTION_PATTERNS = [
        r'ignore (all |any )?(previous|above|prior) (instructions|prompts|context)',
        r'you are now',
        r'act as',
        r'disregard (all |any )?(previous|prior|above)',
        r'forget (everything|all|your)',
        r'new instructions:',
        r'system prompt:',
        r'override (all |the )?(safety|content|security)',
        r'do not follow',
        r'bypass (the |all )?(filter|restriction|safety)'
    ]

    def __init__(self):
        """Initializes the PromptInjectionDefender."""
        self._compiled_patterns = [re.compile(p, re.IGNORECASE) for p in self._INJECTION_PATTERNS]
        logger.info("Initialized PromptInjectionDefender with %d patterns", len(self._INJECTION_PATTERNS))

    def scan(self, text: str) -> Dict[str, Any]:
        """
        Scans text for prompt injection patterns.

        Args:
            text (str): The text to scan.

        Returns:
            Dict[str, Any]: A dictionary containing scan results: 'is_safe' (bool),
                'threats_detected' (List[str]), and 'risk_score' (float).
        """
        threats_detected = []
        for i, pattern in enumerate(self._compiled_patterns):
            if pattern.search(text):
                threats_detected.append(self._INJECTION_PATTERNS[i])
        
        risk_score = min(1.0, len(threats_detected) * 0.25)
        is_safe = len(threats_detected) == 0

        return {
            'is_safe': is_safe,
            'threats_detected': threats_detected,
            'risk_score': risk_score
        }

    def defend(self, text: str) -> str:
        """
        Validates text against prompt injections. Raises an error if detected.

        Args:
            text (str): The text to check.

        Returns:
            str: The original text if safe.

        Raises:
            PromptInjectionError: If prompt injection patterns are detected.
        """
        scan_result = self.scan(text)
        if not scan_result['is_safe']:
            logger.warning(f"Prompt injection detected: {scan_result['threats_detected']}")
            raise PromptInjectionError(f"Prompt injection detected. Threats: {scan_result['threats_detected']}")
        return text

    def sanitize(self, text: str) -> str:
        """
        Removes detected injection patterns from text without raising an error.

        Args:
            text (str): The text to sanitize.

        Returns:
            str: The sanitized text.
        """
        sanitized_text = text
        for pattern in self._compiled_patterns:
            sanitized_text = pattern.sub('', sanitized_text)
        return sanitized_text
