"""FastAPI application entrypoint for LeafGuard."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.database import Base, engine
from app.routers.scans import router as scans_router
from app.schemas import HealthResponse

_FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"
_uploads_static = StaticFiles(directory=settings.UPLOAD_DIR, check_dir=False)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialize local directories, DB tables, and active upload mount on startup."""
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    Path(settings.MODEL_CACHE_DIR).mkdir(parents=True, exist_ok=True)

    _uploads_static.directory = upload_dir
    _uploads_static.all_directories = _uploads_static.get_directories(upload_dir, None)

    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="LeafGuard",
    description="Offline Local ML Plant Disease Detector & Botanical Logbook",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    """Serve the Notion-style Botanical Workspace UI."""
    return FileResponse(_FRONTEND_INDEX)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Return service health and runtime ML configuration."""
    return HealthResponse(
        status="ok",
        model_repo=settings.MODEL_REPO,
        runtime="onnxruntime-cpu",
        mock_ml=settings.MOCK_ML,
        confidence_threshold=settings.CONFIDENCE_THRESHOLD,
    )


app.include_router(scans_router)
app.mount("/uploads", _uploads_static, name="uploads")
