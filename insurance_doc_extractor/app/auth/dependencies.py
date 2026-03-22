"""
app/auth/dependencies.py
─────────────────────────
FastAPI dependency that extracts + validates the Bearer JWT from the
Authorization header and returns the current User ORM object.

Usage:
    from app.auth.dependencies import get_current_active_user

    @router.post("/extract")
    async def extract(current_user: User = Depends(get_current_active_user)):
        ...
"""

from fastapi import Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.database import get_db
from app.auth.models import User
from app.auth.service import get_current_user

# HTTPBearer scheme — reads "Authorization: Bearer <token>"
_bearer_scheme = HTTPBearer(auto_error=True)


async def get_current_active_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """
    Dependency: validate Bearer JWT and return the active User.

    Raises:
        UnauthorizedError (mapped to HTTP 401) on any failure.
    """
    return await get_current_user(credentials.credentials, db)