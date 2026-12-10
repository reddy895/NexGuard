"""FastAPI app factory and optional standalone server for NexGuard incident API."""

from __future__ import annotations

import os

from fastapi import FastAPI

from ai_engine.config import Settings, load_settings
from backend.routes.health import router as health_router
from backend.routes.incidents import router as incidents_router
from backend.services.incident_store import IncidentStore
from backend.services.whatsapp_client import WhatsAppIpcClient


def create_app(
    settings: Settings | None = None,
    incident_store: IncidentStore | None = None,
    whatsapp_client: WhatsAppIpcClient | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    app = FastAPI(title="NexGuard Incident API", version="2.0.0")
    app.state.settings = cfg
    app.state.api_key = cfg.whatsapp_api_key
    app.state.incident_store = incident_store or IncidentStore(
        incidents_dir=cfg.incidents_dir,
        counter_path=cfg.storage_dir / "incident_counter.json",
        cooldown_seconds=cfg.alert_cooldown_seconds,
    )
    app.state.whatsapp_client = whatsapp_client or WhatsAppIpcClient(
        base_url=cfg.whatsapp_ipc_url,
        api_key=cfg.whatsapp_api_key,
        timeout_seconds=cfg.dispatch_timeout_seconds,
        retries=cfg.dispatch_retries,
    )
    app.include_router(health_router)
    app.include_router(incidents_router)
    return app


def main() -> None:
    import uvicorn

    host = os.environ.get("BACKEND_HOST", "127.0.0.1")
    port = int(os.environ.get("BACKEND_PORT", "8000"))
    uvicorn.run(create_app(), host=host, port=port)


if __name__ == "__main__":
    main()
