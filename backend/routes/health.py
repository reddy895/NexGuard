"""Health and metrics routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from backend.schemas.incident import ComponentHealth, HealthResponse
from backend.security import require_api_key

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    app = request.app
    settings = app.state.settings
    stats = app.state.store.stats()
    components: dict[str, ComponentHealth] = {}

    try:
        app.state.store.root.mkdir(parents=True, exist_ok=True)
        components["incident_store"] = ComponentHealth(ok=True, detail=str(app.state.store.root))
    except Exception as exc:
        components["incident_store"] = ComponentHealth(ok=False, detail=str(exc))

    components["dry_run"] = ComponentHealth(ok=True, detail="WhatsApp delivery disabled" if settings.dry_run else "live")

    if settings.dry_run or not settings.whatsapp_enabled:
        components["whatsapp"] = ComponentHealth(
            ok=True, detail="dry-run" if settings.dry_run else "disabled"
        )
    else:
        result = app.state.dispatcher.health()
        components["whatsapp"] = ComponentHealth(
            ok=bool(result.get("ok")),
            detail=result.get("error") or str(result.get("body", ""))[:200],
        )

    overall = "ok" if all(component.ok for component in components.values()) else "degraded"
    return HealthResponse(
        status=overall,
        dry_run=settings.dry_run,
        pending_dispatches=stats["by_status"].get("pending", 0) + stats["by_status"].get("failed", 0),
        incidents_stored=stats["total"],
        components=components,
    )


@router.get("/metrics", dependencies=[Depends(require_api_key)])
async def metrics(request: Request) -> dict:
    return request.app.state.dispatcher.status()
