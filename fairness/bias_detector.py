"""Bias detector module."""
import re
from typing import Any, Dict, List
from shared.logging import get_logger

logger = get_logger(__name__)

class ProxyBiasDetector:
    """Detects proxies for protected attributes in text and features."""
    
    def __init__(self) -> None:
        """Initializes the ProxyBiasDetector with default proxies."""
        self.gender_pronouns = ["he", "him", "his", "she", "her", "hers"]
        self.age_proxies = ["graduation year", "birth year", "dob", "date of birth"]
        self.location_proxies = ["zip code", "zipcode", "address", "neighborhood"]

    def scan_text(self, text: str) -> Dict[str, Any]:
        """Scans text for bias proxies.
        
        Args:
            text: The text to scan.
            
        Returns:
            A dictionary containing scan results.
        """
        logger.info("Scanning text for bias proxies")
        text_lower = text.lower()
        
        words = re.findall(r'\b\w+\b', text_lower)
        detected_proxies = []
        
        gender_bias_flag = False
        for pronoun in self.gender_pronouns:
            if pronoun in words:
                gender_bias_flag = True
                detected_proxies.append(pronoun)
                
        age_proxy_flag = False
        for proxy in self.age_proxies:
            if proxy in text_lower:
                age_proxy_flag = True
                detected_proxies.append(proxy)
                
        location_bias_flag = False
        for proxy in self.location_proxies:
            if proxy in text_lower:
                location_bias_flag = True
                detected_proxies.append(proxy)
                
        risk_score = sum([gender_bias_flag, age_proxy_flag, location_bias_flag]) / 3.0
        audit_pass = risk_score < 0.5
        
        return {
            "gender_bias_flag": gender_bias_flag,
            "age_proxy_flag": age_proxy_flag,
            "location_bias_flag": location_bias_flag,
            "risk_score": risk_score,
            "detected_proxies": list(set(detected_proxies)),
            "audit_pass": audit_pass
        }

    def scan_features(self, feature_dict: Dict[str, Any]) -> Dict[str, Any]:
        """Scans dictionary keys/values for bias proxies.
        
        Args:
            feature_dict: The dictionary of features to scan.
            
        Returns:
            A dictionary containing scan results.
        """
        logger.info("Scanning features for bias proxies")
        detected_proxies = []
        
        for key in feature_dict.keys():
            key_lower = key.lower()
            for proxy in self.age_proxies + self.location_proxies:
                if proxy in key_lower:
                    detected_proxies.append(key)
                    
        risk_score = 1.0 if detected_proxies else 0.0
        return {
            "risk_score": risk_score,
            "detected_proxies": list(set(detected_proxies)),
            "audit_pass": risk_score == 0.0
        }
