"""
app/auth/service.py
────────────────────
Auth business logic: register, login, current-user lookup.
"""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.models import User
from app.auth.schemas import RegisterRequest
from app.auth.security import hash_password, verify_password, create_access_token, decode_access_token
from app.core.exceptions import (
    ConflictError,
    UnauthorizedError,
    NotFoundError,
)
from app.core.logging import get_logger

logger = get_logger(__name__)


async def register_user(data: RegisterRequest, db: AsyncSession) -> User:
    """
    Create a new user record.

    Raises:
        ConflictError — username or email already taken.
    """
    # Check username uniqueness
    result = await db.execute(select(User).where(User.username == data.username))
    if result.scalar_one_or_none() is not None:
        raise ConflictError(f"Username '{data.username}' is already taken.")

    # Check email uniqueness
    result = await db.execute(select(User).where(User.email == data.email))
    if result.scalar_one_or_none() is not None:
        raise ConflictError(f"Email '{data.email}' is already registered.")

    user = User(
        username=data.username,
        email=data.email,
        hashed_password=hash_password(data.password),
    )
    db.add(user)
    await db.flush()   # get the auto-generated id
    logger.info("New user registered: username='%s' id=%d", user.username, user.id)
    return user


async def authenticate_user(username: str, password: str, db: AsyncSession) -> tuple[str, int]:
    """
    Verify credentials and return a JWT.

    Returns:
        (access_token, expires_in_seconds)

    Raises:
        UnauthorizedError — bad credentials or inactive account.
    """
    result = await db.execute(select(User).where(User.username == username))
    user: User | None = result.scalar_one_or_none()

    if user is None or not verify_password(password, user.hashed_password):
        # Constant-time response — don't reveal whether the username exists
        raise UnauthorizedError("Invalid username or password.")

    if not user.is_active:
        raise UnauthorizedError("Account is deactivated.")

    token, expires = create_access_token(subject=user.id, extra_claims={"username": user.username})
    logger.info("User authenticated: username='%s' id=%d", user.username, user.id)
    return token, expires


async def get_current_user(token: str, db: AsyncSession) -> User:
    """
    Validate JWT and return the corresponding User row.

    Raises:
        UnauthorizedError — token invalid / user not found / inactive.
    """
    payload = decode_access_token(token)          # raises UnauthorizedError if bad
    user_id_str: str | None = payload.get("sub")
    if not user_id_str:
        raise UnauthorizedError("Token missing subject claim.")

    result = await db.execute(select(User).where(User.id == int(user_id_str)))
    user: User | None = result.scalar_one_or_none()

    if user is None:
        raise UnauthorizedError("User not found.")
    if not user.is_active:
        raise UnauthorizedError("Account is deactivated.")

    return user