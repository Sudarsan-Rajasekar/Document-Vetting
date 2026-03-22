"""
app/auth/schemas.py
────────────────────
Pydantic schemas for auth endpoints.
"""

from pydantic import BaseModel, EmailStr, Field


# ── Request schemas ────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_\-]+$")
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    username: str
    password: str


# ── Response schemas ───────────────────────────────────────────────────────

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_seconds: int


class RegisterResponse(BaseModel):
    message: str
    username: str
    email: str


class UserInfo(BaseModel):
    id: int
    username: str
    email: str
    is_active: bool

    model_config = {"from_attributes": True}