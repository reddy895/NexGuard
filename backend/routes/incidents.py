"""Incident intake and inspection routes."""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from pydantic import ValidationError

from backend.schemas.incident import (
    DispatchState,
    IncidentListResponse,
    IncidentPayload,
    IncidentSubmitResponse,
    StoredIncident,
)
from backend.security import require_api_key
from backend.services.store import StoreError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/incidents", tags=["incidents"], dependencies=[Depends(require_api_key)])


def _parse_payload(raw: str) -> IncidentPayload:
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"payload is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="payload must be a JSON object")
    try:
        return IncidentPayload.model_validate(data)
    except ValidationError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=json.loads(exc.json())) from exc


@router.post("", response_model=IncidentSubmitResponse, status_code=status.HTTP_201_CREATED)
async def submit_incident(
    request: Request,
    payload: str = Form(...),
    snapshot: UploadFile | None = File(default=None),
) -> IncidentSubmitResponse:
    settings = request.app.state.settings
    store = request.app.state.store
    dispatcher = request.app.state.dispatcher
    incident = _parse_payload(payload)

    image_bytes = None
    if snapshot is not None:
        image_bytes = await snapshot.read(settings.max_image_bytes + 1)
        if len(image_bytes) > settings.max_image_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"snapshot exceeds {settings.max_image_bytes} bytes",
            )

    if settings.dry_run:
        initial = DispatchState(status="dry_run")
    elif not settings.whatsapp_enabled:
        initial = DispatchState(status="disabled", last_error="WHATSAPP_ENABLED is false")
    else:
        initial = DispatchState(status="pending")

    try:
        result = store.save(incident, image_bytes=image_bytes, initial_dispatch=initial)
    except StoreError as exc:
        code = status.HTTP_413_REQUEST_ENTITY_TOO_LARGE if "too large" in str(exc) else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=code, detail=str(exc)) from exc

    record = result["incident"]
    if not result["duplicate"] and initial.status == "pending":
        try:
            dispatcher.dispatch(incident.incident_id)
        except Exception as exc:  # never fail intake because WhatsApp is down
            logger.error("dispatch of %s failed unexpectedly: %s", incident.incident_id, exc)
        record = store.load(incident.incident_id) or record

    response = IncidentSubmitResponse(
        incident_id=record["incident_id"],
        duplicate=bool(result["duplicate"]),
        stored_at=record["stored_at"],
        dispatch=DispatchState.model_validate(record["dispatch"]),
        snapshot_path=record.get("snapshot_path"),
    )
    if result["duplicate"]:
        return response
    return response


@router.get("", response_model=IncidentListResponse)
async def list_incidents(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    status_filter: str | None = Query(default=None, alias="status"),
) -> IncidentListResponse:
    records = request.app.state.store.list(limit=limit, status=status_filter)
    return IncidentListResponse(count=len(records), incidents=[StoredIncident.model_validate(r) for r in records])


@router.get("/{incident_id}", response_model=StoredIncident)
async def get_incident(request: Request, incident_id: str) -> StoredIncident:
    try:
        record = request.app.state.store.load(incident_id)
    except StoreError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="incident not found")
    return StoredIncident.model_validate(record)


@router.post("/{incident_id}/resend", response_model=IncidentSubmitResponse)
async def resend_incident(request: Request, incident_id: str) -> IncidentSubmitResponse:
    store = request.app.state.store
    dispatcher = request.app.state.dispatcher
    record = store.load(incident_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="incident not found")
    dispatch = record.get("dispatch") or {}
    if dispatch.get("status") not in {"sent", "delivered", "accepted"}:
        store.update_dispatch(incident_id, status="pending", last_error=None)
        dispatcher.dispatch(incident_id)
        record = store.load(incident_id) or record
    return IncidentSubmitResponse(
        incident_id=record["incident_id"],
        duplicate=True,
        stored_at=record["stored_at"],
        dispatch=DispatchState.model_validate(record["dispatch"]),
        snapshot_path=record.get("snapshot_path"),
    )
