import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

from jose import jwt, JWTError
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from apps.api.config import APISettings, get_api_settings
from module_registry.registry import ModuleRegistry, module_registry
from shared.exceptions import RateLimitError
from shared.logging import get_logger

logger = get_logger(__name__)

# FastAPI Security instance
security = HTTPBearer()

# In-memory storage for rate limits: IP -> (timestamp, count)
RATE_LIMIT_STORE: Dict[str, Tuple[float, int]] = {}


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a new JWT access token.

    Args:
        data (dict): Data payload to encode.
        expires_delta (Optional[timedelta], optional): Custom expiration time. Defaults to None.

    Returns:
        str: The encoded JWT string.
    """
    settings = get_api_settings()
    to_encode = data.copy()
    
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=settings.access_token_expire_minutes)
        
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)
    return encoded_jwt


def decode_access_token(token: str) -> dict:
    """Decode and validate a JWT access token.

    Args:
        token (str): The JWT string.

    Returns:
        dict: The decoded payload.
        
    Raises:
        HTTPException: If token is invalid or expired.
    """
    settings = get_api_settings()
    try:
        payload = jwt.decode(token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm])
        return payload
    except JWTError as e:
        logger.error(f"JWT decode error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )


def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, Any]:
    """Dependency to get the current user from the token.
    
    In development mode (demo_mode=True), accepts the demo bearer token "demo-token-eikap-2026".

    Args:
        credentials (HTTPAuthorizationCredentials): Bearer token injected by FastAPI.

    Returns:
        Dict[str, Any]: The user payload dictionary.
        
    Raises:
        HTTPException: If authentication fails.
    """
    settings = get_api_settings()
    token = credentials.credentials
    
    if settings.demo_mode and token == "demo-token-eikap-2026":
        return {"sub": "demo-user", "roles": ["admin"]}
        
    return decode_access_token(token)


def get_module_registry() -> ModuleRegistry:
    """Dependency to get the global module registry instance.

    Returns:
        ModuleRegistry: The module registry singleton.
    """
    return module_registry


def check_rate_limit(request: Request) -> None:
    """Dependency to check if the current request exceeds the rate limit.

    Args:
        request (Request): The incoming request object.

    Raises:
        RateLimitError: If the rate limit is exceeded.
    """
    client_ip = request.client.host if request.client else "unknown"
    settings = get_api_settings()
    current_time = time.time()
    
    if client_ip in RATE_LIMIT_STORE:
        start_time, count = RATE_LIMIT_STORE[client_ip]
        if current_time - start_time > 60:
            RATE_LIMIT_STORE[client_ip] = (current_time, 1)
        else:
            if count >= settings.rate_limit_per_minute:
                raise RateLimitError(
                    "Rate limit exceeded",
                    details={"ip": client_ip, "limit": settings.rate_limit_per_minute}
                )
            RATE_LIMIT_STORE[client_ip] = (start_time, count + 1)
    else:
        RATE_LIMIT_STORE[client_ip] = (current_time, 1)
