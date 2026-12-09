"""Database engine, session factory, and FastAPI dependency."""

from collections.abc import Generator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import settings


def normalize_database_url(url: str) -> str:
    """Convert legacy postgres:// URLs to SQLAlchemy-compatible postgresql://."""
    if url.startswith("postgres://"):
        return "postgresql://" + url.removeprefix("postgres://")
    return url


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine configured for SQLite or PostgreSQL."""
    normalized_url = normalize_database_url(database_url)
    connect_args: dict[str, object] = (
        {"check_same_thread": False} if normalized_url.startswith("sqlite") else {}
    )
    return create_engine(normalized_url, connect_args=connect_args, pool_pre_ping=True)


engine: Engine = create_db_engine(settings.DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    """Declarative base class for ORM models."""


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and close it after request completion."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
