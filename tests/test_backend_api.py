import json

import pytest
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.services.store import IncidentStore
from backend.settings import load_backend_settings

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 64
HEADERS = {"X-API-Key": "test-key"}


def make_payload(incident_id="NG-00001"):
    return {
        "incident_id": incident_id,
        "camera_id": "CAM-01",
        "location": "Main junction",
        "classification": "accident",
        "confidence": 0.92,
        "timestamp": "2026-01-01T00:00:00+00:00",
        "spatial_score": 0.92,
        "temporal_score": 0.95,
        "kinematic_score": 0.62,
        "motion_state": "possible_collision",
        "notes": "test",
        "detections": [],
    }


@pytest.fixture
def client(tmp_path):
    settings = load_backend_settings(env_file="/nonexistent/.env")
    settings = _replace(settings, tmp_path, dry_run=True)
    store = IncidentStore(settings.incidents_dir, max_image_bytes=settings.max_image_bytes)
    app = create_app(settings=settings, store=store, start_worker=False)
    with TestClient(app) as test_client:
        yield test_client, store


def _replace(settings, tmp_path, **overrides):
    import dataclasses

    values = dict(
        api_key="test-key",
        storage_dir=tmp_path,
        incidents_dir=tmp_path / "incidents",
        whatsapp_api_key="test-key",
        whatsapp_url="http://127.0.0.1:8001",
        dry_run=True,
        whatsapp_enabled=True,
        dispatch_retries=2,
        dispatch_retry_seconds=0.1,
    )
    values.update(overrides)
    return dataclasses.replace(settings, **values)


def submit(client, payload=None, image=JPEG, incident_id="NG-00001"):
    return client.post(
        "/api/v1/incidents",
        headers=HEADERS,
        data={"payload": json.dumps(payload or make_payload(incident_id))},
        files={"snapshot": ("snap.jpg", image, "image/jpeg")} if image is not None else None,
    )


def test_health_and_root_are_public(client):
    test_client, _ = client
    health = test_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["dry_run"] is True
    assert test_client.get("/").json()["service"] == "nexguard-backend"


def test_submit_requires_api_key(client):
    test_client, _ = client
    response = test_client.post(
        "/api/v1/incidents",
        data={"payload": json.dumps(make_payload())},
    )
    assert response.status_code == 401


def test_submit_and_deduplicate(client):
    test_client, store = client
    first = submit(test_client)
    assert first.status_code == 201, first.text
    body = first.json()
    assert body["duplicate"] is False
    assert body["dispatch"]["status"] == "dry_run"
    assert body["snapshot_path"].endswith("snapshot.jpg")

    second = submit(test_client)
    assert second.status_code == 201
    assert second.json()["duplicate"] is True
    assert store.stats()["total"] == 1

    listing = test_client.get("/api/v1/incidents", headers=HEADERS)
    assert listing.status_code == 200
    assert listing.json()["count"] == 1

    fetched = test_client.get("/api/v1/incidents/NG-00001", headers=HEADERS)
    assert fetched.status_code == 200
    assert fetched.json()["classification"] == "accident"


def test_submit_without_snapshot(client):
    test_client, _ = client
    response = submit(test_client, image=None)
    assert response.status_code == 201
    assert response.json()["snapshot_path"] is None


def test_invalid_payload_and_image_rejected(client):
    test_client, _ = client
    bad = make_payload()
    bad["timestamp"] = "not-a-date"
    assert submit(test_client, payload=bad).status_code == 422
    assert submit(test_client, image=b"not-an-image", incident_id="NG-00002").status_code == 400


def test_resend_and_missing_incident(client):
    test_client, _ = client
    submit(test_client)
    resend = test_client.post("/api/v1/incidents/NG-00001/resend", headers=HEADERS)
    assert resend.status_code == 200
    assert resend.json()["dispatch"]["status"] == "dry_run"
    assert test_client.get("/api/v1/incidents/NG-99999", headers=HEADERS).status_code == 404
    assert test_client.get("/metrics", headers=HEADERS).status_code == 200
