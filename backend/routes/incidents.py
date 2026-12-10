"""Incident intake and inspection routes."""

from __future__ import annotations

import hmac

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from backend.schemas.incident import IncidentCreate, IncidentRecord

router = APIRouter(prefix="/incidents", tags=["incidents"])


def require_api_key(request: Request, x_api_key: str = Header(default="")) -> None:
    expected: str = request.app.state.api_key
    if not expected or not x_api_key or not hmac.compare_digest(expected.encode("utf-8"), x_api_key.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Unauthorized: invalid X-API-Key")


@router.get("", response_model=list[IncidentRecord], dependencies=[Depends(require_api_key)])
def list_incidents(request: Request) -> list[IncidentRecord]:
    return request.app.state.incident_store.list_all()


@router.get("/{incident_id}", response_model=IncidentRecord, dependencies=[Depends(require_api_key)])
def get_incident(incident_id: str, request: Request) -> IncidentRecord:
    record = request.app.state.incident_store.get(incident_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
    return record


@router.post("", response_model=IncidentRecord, dependencies=[Depends(require_api_key)])
def create_and_dispatch_incident(payload: IncidentCreate, request: Request) -> IncidentRecord:
    store = request.app.state.incident_store
    wa_client = request.app.state.whatsapp_client
    record, created = store.create_or_dedup(payload)
    if not created:
        return record
    outcome = wa_client.dispatch_incident(record)
    updated = store.record_dispatch_attempt(
        record.incident_id,
        status=outcome.status,
        detail=outcome.detail,
        message_id=outcome.message_id,
        ack=outcome.ack,
    )
    return updated or record
