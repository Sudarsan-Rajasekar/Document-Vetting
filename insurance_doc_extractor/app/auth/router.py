"""
app/auth/router.py
───────────────────
FastAPI router for authentication endpoints.

Routes:
  POST /auth/register  — create a new account
  POST /auth/login     — get a JWT
  GET  /auth/me        — inspect current token (protected)
"""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.database import get_db
from app.auth.schemas import RegisterRequest, LoginRequest, TokenResponse, RegisterResponse, UserInfo
from app.auth.service import register_user, authenticate_user, get_current_user
from app.auth.dependencies import get_current_active_user
from app.auth.models import User

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=RegisterResponse, status_code=201)
async def register(
    data: RegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> RegisterResponse:
    """Register a new user account."""
    user = await register_user(data, db)
    return RegisterResponse(
        message="Account created successfully.",
        username=user.username,
        email=user.email,
    )


@router.post("/login", response_model=TokenResponse)
async def login(
    data: LoginRequest,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """Authenticate and receive a JWT access token."""
    token, expires = await authenticate_user(data.username, data.password, db)
    return TokenResponse(
        access_token=token,
        expires_in_seconds=expires,
    )


@router.get("/me", response_model=UserInfo)
async def get_me(
    current_user: User = Depends(get_current_active_user),
) -> UserInfo:
    """Return info about the currently authenticated user."""
    return UserInfo.model_validate(current_user)