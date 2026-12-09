"""Strict Pydantic v2 schemas for API requests and responses."""

import json
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.models import ScanRecord

ScanStatus = Literal["healthy", "diseased", "uncertain"]
RecoveryTrend = Literal["improving", "stable", "declining", "single_scan"]


class PredictionItem(BaseModel):
    """Single candidate class prediction with parsed crop and condition."""

    raw_label: str
    plant_name: str
    disease_name: str
    confidence: float


class RemedyInfo(BaseModel):
    """Actionable care checklist or low-confidence photo retake guidance."""

    summary: str
    steps: list[str]
    is_retake_guidance: bool


class ScanResponse(BaseModel):
    """Full scan diagnosis record returned by the API."""

    id: int
    plant_label: str
    notes: str | None = None
    filename: str
    image_url: str
    raw_label: str
    plant_name: str
    disease_name: str
    status: ScanStatus
    confidence: float
    is_low_confidence: bool
    top_predictions: list[PredictionItem]
    remedy: RemedyInfo
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)

    @classmethod
    def from_orm_record(cls, record: ScanRecord) -> "ScanResponse":
        """Build a ScanResponse from a ScanRecord ORM instance."""
        raw_preds = json.loads(record.top_predictions_json)
        raw_remedy = json.loads(record.remedy_json)
        return cls(
            id=record.id,
            plant_label=record.plant_label,
            notes=record.notes,
            filename=record.filename,
            image_url=record.image_url,
            raw_label=record.raw_label,
            plant_name=record.plant_name,
            disease_name=record.disease_name,
            status=record.status,  # type: ignore[arg-type]
            confidence=record.confidence,
            is_low_confidence=record.is_low_confidence,
            top_predictions=[PredictionItem.model_validate(item) for item in raw_preds],
            remedy=RemedyInfo.model_validate(raw_remedy),
            created_at=record.created_at,
        )


class ScanUpdateRequest(BaseModel):
    """Payload for updating user-assigned plant label or care notes."""

    plant_label: str | None = Field(default=None, max_length=100)
    notes: str | None = Field(default=None, max_length=500)


class PlantSummary(BaseModel):
    """Aggregated metadata for a distinct plant label in the logbook."""

    plant_label: str
    scan_count: int
    latest_status: ScanStatus
    latest_confidence: float
    latest_disease_name: str
    latest_scan_at: datetime


class PlantTimelineEntry(BaseModel):
    """Chronological scan milestone for a tagged plant."""

    id: int
    plant_name: str
    disease_name: str
    status: ScanStatus
    confidence: float
    is_low_confidence: bool
    notes: str | None = None
    image_url: str
    created_at: datetime


class PlantTimelineResponse(BaseModel):
    """Chronological recovery timeline for a plant label."""

    plant_label: str
    scan_count: int
    recovery_trend: RecoveryTrend
    scans: list[PlantTimelineEntry]


class HealthResponse(BaseModel):
    """Service readiness and runtime configuration summary."""

    status: str
    model_repo: str
    runtime: str
    mock_ml: bool
    confidence_threshold: float
