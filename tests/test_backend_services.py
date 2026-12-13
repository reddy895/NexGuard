"""Tests for IncidentStore, WhatsAppIpcClient, and FastAPI backend routes."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from ai_engine.config import Settings
from backend.main import create_app
from backend.schemas.incident import IncidentCreate
from backend.services.incident_store import IncidentStore
from backend.services.whatsapp_client import DispatchOutcome, WhatsAppIpcClient


def test_incident_store_ids_cooldown_and_persistence(tmp_path: Path) -> None:
    store = IncidentStore(
        incidents_dir=tmp_path / "incidents",
        counter_path=tmp_path / "counter.json",
        cooldown_seconds=60.0,
    )
    snap = tmp_path / "snap.jpg"
    snap.write_bytes(b"\xff\xd8\xff\xd9")

    p1 = IncidentCreate(
        camera_id="CAM-01",
        camera_location="Gate A",
        confidence=0.91,
        snapshot_path=str(snap),
        timestamp="2026-12-10 17:30:00",
    )
    rec1, created1 = store.create_or_dedup(p1, now=10.0)
    assert created1 is True
    assert rec1.incident_id == "NG-00001"
    assert (tmp_path / "incidents/NG-00001.json").exists()

    # Inside cooldown window -> deduplicated to NG-00001
    rec_dup, created_dup = store.create_or_dedup(p1, now=20.0)
    assert created_dup is False
    assert rec_dup.incident_id == "NG-00001"

    # Past cooldown -> new ID NG-00002
    rec2, created2 = store.create_or_dedup(p1, now=80.0)
    assert created2 is True
    assert rec2.incident_id == "NG-00002"

    updated = store.record_dispatch_attempt("NG-00001", status="failed", detail="WhatsApp disconnected")
    assert updated is not None
    assert updated.dispatch_status == "failed"
    assert len(store.list_pending_or_failed()) == 2


def test_fastapi_routes_auth_and_dispatch_recording(tmp_path: Path) -> None:
    store = IncidentStore(tmp_path / "incidents", tmp_path / "counter.json", cooldown_seconds=60.0)

    class _FakeWaClient(WhatsAppIpcClient):
        def check_health(self):
            return {"status": "ok", "ready": True, "whatsapp_state": "ready"}

        def dispatch_incident(self, record):
            return DispatchOutcome(status="simulated", detail="test_mode")

    settings = Settings(whatsapp_api_key="key-123", test_mode=True)
    app = create_app(settings=settings, incident_store=store, whatsapp_client=_FakeWaClient())
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["whatsapp_ready"] is True

    unauth = client.get("/incidents")
    assert unauth.status_code == 401

    created = client.post(
        "/incidents",
        headers={"X-API-Key": "key-123"},
        json={
            "camera_id": "CAM-01",
            "camera_location": "Main Road",
            "confidence": 0.94,
            "severity": "HIGH",
            "severity_level": 3,
            "snapshot_path": str(tmp_path / "missing.jpg"),
            "timestamp": "2026-12-10 17:30:00",
        },
    )
    assert created.status_code == 200
    body = created.json()
    assert body["incident_id"] == "NG-00001"
    assert body["dispatch_status"] == "simulated"
