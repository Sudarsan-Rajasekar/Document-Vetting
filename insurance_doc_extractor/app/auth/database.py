"""
app/auth/database.py
─────────────────────
Async SQLite engine and session factory via SQLAlchemy 2.x.

SQLite file lives at ./data/users.db by default (controlled via env var
SQLITE_DB_URL).  The directory is created automatically on startup.
"""

import os
from pathlib import Path

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.auth.models import Base

# ── DB URL ─────────────────────────────────────────────────────────────────

_DEFAULT_DB_URL = "sqlite+aiosqlite:///./data/users.db"
SQLITE_DB_URL: str = os.getenv("SQLITE_DB_URL", _DEFAULT_DB_URL)

# Ensure the data directory exists
_db_path = SQLITE_DB_URL.replace("sqlite+aiosqlite:///", "")
Path(_db_path).parent.mkdir(parents=True, exist_ok=True)

# ── Engine & session factory ───────────────────────────────────────────────

engine = create_async_engine(
    SQLITE_DB_URL,
    echo=False,          # set True to see raw SQL in dev
    connect_args={"check_same_thread": False},
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
)


# ── Table creation ─────────────────────────────────────────────────────────

async def init_db() -> None:
    """Create all tables if they don't exist.  Called on app startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


# ── FastAPI dependency ─────────────────────────────────────────────────────

async def get_db() -> AsyncSession:
    """Yield an async DB session; roll back on error, always close."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()