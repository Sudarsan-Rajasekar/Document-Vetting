"""
app/auth/security.py
─────────────────────
Password hashing (bcrypt) and JWT token creation / verification.

JWT settings are loaded from app.core.config (SECRET_KEY, ALGORITHM,
ACCESS_TOKEN_EXPIRE_MINUTES).  Never hard-code secrets here.
"""

from datetime import datetime, timedelta, timezone
from typing import Any

import bcrypt
from jose import JWTError, jwt

from app.core.config import get_settings
from app.core.exceptions import UnauthorizedError


# ── Password helpers ───────────────────────────────────────────────────────

def hash_password(plain: str) -> str:
    """Hash a plaintext password with bcrypt (work factor 12)."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain.encode(), salt).decode()


def verify_password(plain: str, hashed: str) -> bool:
    """Return True if *plain* matches the stored bcrypt hash."""
    return bcrypt.checkpw(plain.encode(), hashed.encode())


# ── JWT helpers ────────────────────────────────────────────────────────────

def create_access_token(
    subject: str | int,
    extra_claims: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """
    Create a signed JWT.

    Returns:
        (encoded_token, expires_in_seconds)
    """
    settings = get_settings()
    expire_seconds = settings.access_token_expire_minutes * 60
    expire = datetime.now(timezone.utc) + timedelta(seconds=expire_seconds)

    payload: dict[str, Any] = {
        "sub": str(subject),
        "exp": expire,
        "iat": datetime.now(timezone.utc),
    }
    if extra_claims:
        payload.update(extra_claims)

    token = jwt.encode(payload, settings.secret_key, algorithm=settings.jwt_algorithm)
    return token, expire_seconds


def decode_access_token(token: str) -> dict[str, Any]:
    """
    Decode and verify a JWT.

    Raises:
        UnauthorizedError on any verification failure.
    """
    settings = get_settings()
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[settings.jwt_algorithm])
        return payload
    except JWTError as exc:
        raise UnauthorizedError(f"Invalid or expired token: {exc}") from exc