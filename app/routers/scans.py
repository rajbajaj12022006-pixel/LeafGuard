"""FastAPI routes for leaf disease prediction, logbook CRUD, and plant timelines."""

import json
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models import ScanRecord
from app.schemas import (
    PlantSummary,
    PlantTimelineEntry,
    PlantTimelineResponse,
    RecoveryTrend,
    ScanResponse,
    ScanUpdateRequest,
)
from app.services.classifier import classify_leaf_image

router = APIRouter(tags=["scans"])

ALLOWED_CONTENT_TYPES: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB

_STATUS_SCORE: dict[str, int] = {
    "diseased": 0,
    "uncertain": 1,
    "healthy": 2,
}


def _normalize_plant_label(value: str | None) -> str:
    """Strip whitespace from plant_label and fall back to 'Unlabeled Plant'."""
    if value is None:
        return "Unlabeled Plant"
    cleaned = value.strip()
    return cleaned if cleaned else "Unlabeled Plant"


def _normalize_notes(value: str | None) -> str | None:
    """Strip whitespace from optional notes; collapse empty strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


def _compute_recovery_trend(records: list[ScanRecord]) -> RecoveryTrend:
    """Compute plant recovery trend from chronologically ordered scan records."""
    if len(records) <= 1:
        return "single_scan"
    first_score = _STATUS_SCORE.get(records[0].status, 1)
    last_score = _STATUS_SCORE.get(records[-1].status, 1)
    if last_score > first_score:
        return "improving"
    if last_score < first_score:
        return "declining"
    return "stable"


@router.post("/scans/predict", response_model=ScanResponse, status_code=status.HTTP_201_CREATED)
async def predict_scan(
    file: UploadFile = File(...),
    plant_label: str = Form("Unlabeled Plant"),
    notes: str | None = Form(None),
    db: Session = Depends(get_db),
) -> ScanResponse:
    """Validate uploaded leaf photo, run classification, and store ScanRecord."""
    content_type = (file.content_type or "").lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Please upload a JPEG, PNG, or WEBP image.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File exceeds the 10 MB maximum upload size.",
        )

    original_filename = file.filename or "leaf.jpg"
    try:
        result = classify_leaf_image(image_bytes=image_bytes, filename=original_filename)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    ext = ALLOWED_CONTENT_TYPES[content_type]
    stored_filename = f"{uuid.uuid4().hex}{ext}"
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    (upload_dir / stored_filename).write_bytes(image_bytes)

    clean_label = _normalize_plant_label(plant_label)
    clean_notes = _normalize_notes(notes)

    record = ScanRecord(
        plant_label=clean_label[:100],
        notes=clean_notes[:500] if clean_notes is not None else None,
        filename=stored_filename,
        image_url=f"/uploads/{stored_filename}",
        raw_label=result.raw_label,
        plant_name=result.plant_name,
        disease_name=result.disease_name,
        status=result.status,
        confidence=result.confidence,
        is_low_confidence=result.is_low_confidence,
        top_predictions_json=json.dumps([item.model_dump() for item in result.top_predictions]),
        remedy_json=json.dumps(result.remedy.model_dump()),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return ScanResponse.from_orm_record(record)


@router.get("/scans", response_model=list[ScanResponse])
def list_scans(
    plant_label: str | None = None,
    scan_status: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> list[ScanResponse]:
    """List scan records ordered newest first with optional plant_label and status filters."""
    query = db.query(ScanRecord)
    if plant_label is not None and plant_label.strip():
        query = query.filter(ScanRecord.plant_label == plant_label.strip())
    if scan_status is not None and scan_status.strip():
        query = query.filter(ScanRecord.status == scan_status.strip())
    records = (
        query.order_by(ScanRecord.created_at.desc(), ScanRecord.id.desc())
        .limit(limit)
        .all()
    )
    return [ScanResponse.from_orm_record(record) for record in records]


@router.get("/scans/{scan_id}", response_model=ScanResponse)
def get_scan(scan_id: int, db: Session = Depends(get_db)) -> ScanResponse:
    """Fetch a single scan diagnosis record by ID."""
    record = db.query(ScanRecord).filter(ScanRecord.id == scan_id).first()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scan {scan_id} not found.",
        )
    return ScanResponse.from_orm_record(record)


@router.patch("/scans/{scan_id}", response_model=ScanResponse)
def update_scan(
    scan_id: int,
    payload: ScanUpdateRequest,
    db: Session = Depends(get_db),
) -> ScanResponse:
    """Update a scan's plant_label or care notes."""
    record = db.query(ScanRecord).filter(ScanRecord.id == scan_id).first()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scan {scan_id} not found.",
        )

    if "plant_label" in payload.model_fields_set:
        record.plant_label = _normalize_plant_label(payload.plant_label)[:100]
    if "notes" in payload.model_fields_set:
        clean_notes = _normalize_notes(payload.notes)
        record.notes = clean_notes[:500] if clean_notes is not None else None

    db.commit()
    db.refresh(record)
    return ScanResponse.from_orm_record(record)


@router.delete("/scans/{scan_id}")
def delete_scan(scan_id: int, db: Session = Depends(get_db)) -> dict[str, object]:
    """Delete a scan record and remove its uploaded leaf photo if present."""
    record = db.query(ScanRecord).filter(ScanRecord.id == scan_id).first()
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scan {scan_id} not found.",
        )

    image_path = Path(settings.UPLOAD_DIR) / record.filename
    db.delete(record)
    db.commit()

    if image_path.is_file():
        image_path.unlink(missing_ok=True)

    return {"deleted": True, "id": scan_id}


@router.get("/plants", response_model=list[PlantSummary])
def list_plants(db: Session = Depends(get_db)) -> list[PlantSummary]:
    """Return distinct tagged plants with scan counts and latest diagnosis metadata."""
    records = (
        db.query(ScanRecord)
        .order_by(ScanRecord.created_at.desc(), ScanRecord.id.desc())
        .all()
    )
    grouped: dict[str, list[ScanRecord]] = {}
    for record in records:
        grouped.setdefault(record.plant_label, []).append(record)

    summaries: list[PlantSummary] = []
    for label, group in grouped.items():
        latest = group[0]
        summaries.append(
            PlantSummary(
                plant_label=label,
                scan_count=len(group),
                latest_status=latest.status,  # type: ignore[arg-type]
                latest_confidence=latest.confidence,
                latest_disease_name=latest.disease_name,
                latest_scan_at=latest.created_at,
            )
        )
    return summaries


@router.get("/plants/{plant_label}/timeline", response_model=PlantTimelineResponse)
def get_plant_timeline(
    plant_label: str,
    db: Session = Depends(get_db),
) -> PlantTimelineResponse:
    """Return chronological scan milestones and recovery trend for a plant label."""
    records = (
        db.query(ScanRecord)
        .filter(ScanRecord.plant_label == plant_label)
        .order_by(ScanRecord.created_at.asc(), ScanRecord.id.asc())
        .all()
    )
    if not records:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No scans found for plant '{plant_label}'.",
        )

    entries = [
        PlantTimelineEntry(
            id=record.id,
            plant_name=record.plant_name,
            disease_name=record.disease_name,
            status=record.status,  # type: ignore[arg-type]
            confidence=record.confidence,
            is_low_confidence=record.is_low_confidence,
            notes=record.notes,
            image_url=record.image_url,
            created_at=record.created_at,
        )
        for record in records
    ]
    return PlantTimelineResponse(
        plant_label=plant_label,
        scan_count=len(entries),
        recovery_trend=_compute_recovery_trend(records),
        scans=entries,
    )
