"""Health inspection endpoint for the optional FastAPI incident service."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.schemas.incident import HealthStatus

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthStatus)
def get_health(request: Request) -> HealthStatus:
    store = request.app.state.incident_store
    wa_client = request.app.state.whatsapp_client
    all_inc = store.list_all()
    pending = store.list_pending_or_failed()
    wa = wa_client.check_health()
    return HealthStatus(
        status="ok",
        incidents_total=len(all_inc),
        pending_dispatches=len(pending),
        whatsapp_state=str(wa.get("whatsapp_state", "unknown")),
        whatsapp_ready=bool(wa.get("ready", False)),
    )
