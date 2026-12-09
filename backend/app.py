"""FastAPI application factory for the local NexGuard backend."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.routes import health, incidents
from backend.services.dispatcher import WhatsAppDispatcher
from backend.services.store import IncidentStore
from backend.settings import BackendSettings, load_backend_settings

logger = logging.getLogger(__name__)


def create_app(
    settings: BackendSettings | None = None,
    store: IncidentStore | None = None,
    dispatcher: WhatsAppDispatcher | None = None,
    start_worker: bool = True,
) -> FastAPI:
    settings = settings or load_backend_settings()
    settings.require_valid()
    store = store or IncidentStore(settings.incidents_dir, max_image_bytes=settings.max_image_bytes)
    dispatcher = dispatcher or WhatsAppDispatcher(settings, store)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_worker and not settings.dry_run and settings.whatsapp_enabled:
            dispatcher.start_worker()
        logger.info(
            "backend ready on %s:%s dry_run=%s incidents=%s",
            settings.host,
            settings.port,
            settings.dry_run,
            settings.incidents_dir,
        )
        try:
            yield
        finally:
            dispatcher.stop_worker()

    app = FastAPI(
        title="NexGuard Local Incident Backend",
        version="2.0.0",
        description="Local intake and WhatsApp dispatch for verified CCTV incidents.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.store = store
    app.state.dispatcher = dispatcher
    app.include_router(health.router)
    app.include_router(incidents.router)

    @app.get("/")
    async def root() -> dict:
        return {
            "service": "nexguard-backend",
            "version": "2.0.0",
            "dry_run": settings.dry_run,
            "docs": "/docs",
        }

    return app
