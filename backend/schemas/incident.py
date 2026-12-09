"""Pydantic schemas for incident intake, storage and dispatch state."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

IncidentId = Field(pattern=r"^NG-\d{5,}$")
DispatchStatus = Literal[
    "pending",
    "dry_run",
    "disabled",
    "accepted",
    "sent",
    "delivered",
    "failed",
]


class IncidentPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str = IncidentId
    camera_id: str = Field(min_length=1, max_length=128)
    location: str = Field(default="", max_length=256)
    classification: Literal["accident", "possible_accident"] = "accident"
    confidence: float = Field(ge=0.0, le=1.0)
    timestamp: str = Field(min_length=1, max_length=64)
    source: str = Field(default="ai_engine", max_length=64)
    spatial_score: float = Field(ge=0.0, le=1.0)
    temporal_score: float | None = Field(default=None, ge=0.0, le=1.0)
    kinematic_score: float = Field(ge=0.0, le=1.0)
    motion_state: str = Field(default="unknown", max_length=64)
    snapshot_path: str | None = None
    notes: str = Field(default="", max_length=2000)
    detections: list[dict[str, Any]] = Field(default_factory=list, max_length=100)
    schema_version: int = Field(default=1, ge=1, le=1)

    @field_validator("timestamp")
    @classmethod
    def _timestamp_parseable(cls, value: str) -> str:
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("timestamp must be ISO-8601") from exc
        return value


class DispatchState(BaseModel):
    status: DispatchStatus = "pending"
    attempts: int = 0
    last_error: str | None = None
    message_id: str | None = None
    ack: int | None = None
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class StoredIncident(BaseModel):
    model_config = ConfigDict(extra="allow")

    incident_id: str
    camera_id: str
    location: str
    classification: str
    confidence: float
    timestamp: str
    source: str
    spatial_score: float
    temporal_score: float | None = None
    kinematic_score: float
    motion_state: str
    snapshot_path: str | None = None
    notes: str = ""
    detections: list[dict[str, Any]] = Field(default_factory=list)
    schema_version: int = 1
    stored_at: str
    dispatch: DispatchState = Field(default_factory=DispatchState)


class IncidentSubmitResponse(BaseModel):
    incident_id: str
    duplicate: bool
    stored_at: str
    dispatch: DispatchState
    snapshot_path: str | None = None


class IncidentListResponse(BaseModel):
    count: int
    incidents: list[StoredIncident]


class ComponentHealth(BaseModel):
    ok: bool
    detail: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    dry_run: bool
    pending_dispatches: int
    incidents_stored: int
    components: dict[str, ComponentHealth]
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
