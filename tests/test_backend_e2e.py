import dataclasses
import socket
import threading
import time

import pytest
import uvicorn

from ai_engine.incident import build_incident
from ai_engine.inference.client import BackendClient
from backend.app import create_app
from backend.services.store import IncidentStore
from backend.settings import load_backend_settings

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 64


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def running_backend(tmp_path):
    settings = load_backend_settings(env_file="/nonexistent/.env")
    settings = dataclasses.replace(
        settings,
        api_key="integration-key",
        storage_dir=tmp_path,
        incidents_dir=tmp_path / "incidents",
        whatsapp_api_key="integration-key",
        whatsapp_url="http://127.0.0.1:1",
        dry_run=True,
        whatsapp_enabled=True,
    )
    store = IncidentStore(settings.incidents_dir, max_image_bytes=settings.max_image_bytes)
    app = create_app(settings=settings, store=store, start_worker=False)
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    if not server.started:
        pytest.fail("backend did not start")
    try:
        yield f"http://127.0.0.1:{port}", store
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_ai_client_submits_real_incident_to_backend(running_backend, tmp_path):
    base_url, store = running_backend
    snapshot = tmp_path / "snapshot.jpg"
    snapshot.write_bytes(JPEG)
    client = BackendClient(base_url=base_url, api_key="integration-key", retries=1, retry_backoff=0)
    incident = build_incident(
        incident_id="NG-00042",
        camera_id="CAM-02",
        location="Ring road",
        confidence=0.88,
        spatial_score=0.88,
        temporal_score=0.93,
        kinematic_score=0.55,
        motion_state="possible_collision",
        snapshot_path=str(snapshot),
    )
    try:
        first = client.submit_incident(incident, snapshot)
        second = client.submit_incident(incident, snapshot)
    finally:
        client.close()

    assert first["ok"] is True, first
    assert first["body"]["incident_id"] == "NG-00042"
    assert first["body"]["duplicate"] is False
    assert first["body"]["dispatch"]["status"] == "dry_run"
    assert second["ok"] is True
    assert second["body"]["duplicate"] is True
    assert store.stats()["total"] == 1
    saved = store.load("NG-00042")
    assert saved["camera_id"] == "CAM-02"
    assert saved["temporal_score"] == pytest.approx(0.93)
