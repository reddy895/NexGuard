"""Pydantic schemas for NexGuard incident records, dispatch attempts, and health."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class IncidentCreate(BaseModel):
    camera_id: str = Field(min_length=1)
    camera_location: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    spatial_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    temporal_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    kinematic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    motion_state: str = "COLLISION_CUE"
    involved_track_ids: list[int] = Field(default_factory=list)
    damage_assessment: str = "UNKNOWN"
    damage_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    severity: str = "UNKNOWN"
    severity_level: int = Field(default=0, ge=0, le=4)
    severity_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    recommended_action: str = ""
    is_demo_scenario: bool = False
    scenario_id: str | None = None
    human_reviewed_label: str | None = None
    ai_prediction_severity: str | None = None
    prediction_agreement: str | None = None
    source_license: str | None = None
    footage_type: str = "REAL"
    snapshot_path: str
    timestamp: str


DispatchStatus = Literal["pending", "sent", "simulated", "failed", "duplicate", "review_required"]


class DispatchAttempt(BaseModel):
    attempted_at: str
    status: DispatchStatus
    detail: str = ""
    message_id: str | None = None
    ack: int | None = None
    severity: str | None = None
    target_recipient: str | None = None
    is_escalation: bool = False


class IncidentRecord(IncidentCreate):
    incident_id: str
    created_at: str
    dispatch_status: DispatchStatus = "pending"
    routed_recipient: str | None = None
    dispatch_attempts: list[DispatchAttempt] = Field(default_factory=list)
    dispatched_severities: list[str] = Field(default_factory=list)
    escalation_history: list[dict[str, Any]] = Field(default_factory=list)
    recipient_history: list[dict[str, Any]] = Field(default_factory=list)


class HealthStatus(BaseModel):
    status: str
    incidents_total: int
    pending_dispatches: int
    whatsapp_state: str
    whatsapp_ready: bool

