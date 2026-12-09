"""Pytest configuration with in-memory SQLite and MOCK_ML=true."""

import os
from collections.abc import Generator
from pathlib import Path

os.environ["MOCK_ML"] = "true"

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import settings
from app.database import Base, get_db


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a clean in-memory SQLite session per test."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture()
def client(tmp_path: Path, db_session: Session) -> Generator[TestClient, None, None]:
    """Provide a FastAPI TestClient wired to in-memory SQLite and temp uploads dir."""
    from app.main import app

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    original_upload_dir = settings.UPLOAD_DIR
    settings.UPLOAD_DIR = str(upload_dir)

    def override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()
        settings.UPLOAD_DIR = original_upload_dir
