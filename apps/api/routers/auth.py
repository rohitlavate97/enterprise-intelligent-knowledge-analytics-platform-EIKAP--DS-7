"""Authentication router for EIKAP API."""

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from typing import List

from apps.api.dependencies import get_current_user, create_access_token
from shared.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication"])


class LoginRequest(BaseModel):
    """Schema for user login request."""
    username: str
    password: str


class TokenResponse(BaseModel):
    """Schema for access token response."""
    access_token: str
    token_type: str = "bearer"
    expires_in: int = 1800
    user_id: str
    role: str


class UserResponse(BaseModel):
    """Schema for user details response."""
    user_id: str
    username: str
    role: str
    permissions: List[str]


@router.post("/login", response_model=TokenResponse)
async def login(request: LoginRequest):
    """Authenticate user and return a JWT access token.
    
    Accepts demo credentials (admin / admin123 or user / user123).
    """
    logger.info("Login attempt for user", username=request.username)

    if request.username == "admin" and request.password == "admin123":
        token = create_access_token({"sub": "admin", "user_id": "admin-123", "role": "admin"})
        return TokenResponse(
            access_token=token,
            user_id="admin-123",
            role="admin"
        )
    elif request.username == "user" and request.password == "user123":
        token = create_access_token({"sub": "user", "user_id": "user-456", "role": "user"})
        return TokenResponse(
            access_token=token,
            user_id="user-456",
            role="user"
        )

    logger.warning("Failed login attempt", username=request.username)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid username or password",
        headers={"WWW-Authenticate": "Bearer"},
    )


@router.get("/me", response_model=UserResponse)
async def get_me(current_user: dict = Depends(get_current_user)):
    """Retrieve current authenticated user details."""
    username = current_user.get("sub", current_user.get("username", "unknown"))
    logger.info("Retrieving user details", username=username)
    return UserResponse(
        user_id=current_user.get("user_id", "user_001"),
        username=username,
        role=current_user.get("role", "admin"),
        permissions=current_user.get("permissions", ["read", "write", "predict"])
    )
