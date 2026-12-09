import dataclasses
import json

from backend.schemas.incident import DispatchState, IncidentPayload
from backend.services.dispatcher import WhatsAppDispatcher
from backend.services.store import IncidentStore
from backend.settings import load_backend_settings

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 32


class FakeResponse:
    def __init__(self, status_code, body):
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, data=None, files=None, headers=None, timeout=None):
        self.calls.append(("post", url, data, files, headers))
        return self.responses.pop(0)

    def get(self, url, timeout=None):
        self.calls.append(("get", url, None, None, None))
        return self.responses.pop(0)


def payload(incident_id="NG-00001"):
    return IncidentPayload(
        incident_id=incident_id,
        camera_id="CAM-01",
        location="Junction",
        confidence=0.9,
        timestamp="2026-01-01T00:00:00+00:00",
        spatial_score=0.9,
        temporal_score=0.95,
        kinematic_score=0.6,
        motion_state="possible_collision",
    )


def settings(tmp_path, **overrides):
    base = load_backend_settings(env_file="/nonexistent/.env")
    base = dataclasses.replace(
        base,
        storage_dir=tmp_path,
        incidents_dir=tmp_path,
        api_key="key",
        whatsapp_api_key="key",
        whatsapp_url="http://127.0.0.1:8001",
        dry_run=False,
        whatsapp_enabled=True,
        dispatch_retries=3,
        dispatch_retry_seconds=1,
    )
    return dataclasses.replace(base, **overrides)


def test_dry_run_never_calls_whatsapp(tmp_path):
    store = IncidentStore(tmp_path)
    store.save(payload(), JPEG)
    session = FakeSession([])
    dispatcher = WhatsAppDispatcher(settings(tmp_path, dry_run=True), store, session=session)
    result = dispatcher.dispatch("NG-00001")
    assert result["status"] == "dry_run"
    assert session.calls == []
    assert store.load("NG-00001")["dispatch"]["status"] == "dry_run"


def test_disabled_whatsapp(tmp_path):
    store = IncidentStore(tmp_path)
    store.save(payload(), JPEG)
    session = FakeSession([])
    dispatcher = WhatsAppDispatcher(settings(tmp_path, whatsapp_enabled=False), store, session=session)
    result = dispatcher.dispatch("NG-00001")
    assert result["status"] == "disabled"
    assert session.calls == []


def test_successful_delivery_uses_ack(tmp_path):
    store = IncidentStore(tmp_path)
    store.save(payload(), JPEG)
    session = FakeSession([FakeResponse(200, {"ok": True, "delivered": True, "status": "delivered", "message_id": "m1", "ack": 2})])
    dispatcher = WhatsAppDispatcher(settings(tmp_path), store, session=session)
    result = dispatcher.dispatch("NG-00001")
    assert result["ok"] is True
    assert result["status"] == "delivered"
    saved = store.load("NG-00001")
    assert saved["dispatch"]["message_id"] == "m1"
    assert saved["dispatch"]["ack"] == 2
    assert session.calls[0][4]["X-API-Key"] == "key"


def test_failure_is_recorded_and_retried(tmp_path):
    store = IncidentStore(tmp_path)
    store.save(payload(), JPEG)
    session = FakeSession([
        FakeResponse(500, {"ok": False, "error": "boom"}),
        FakeResponse(500, {"ok": False, "error": "still down"}),
    ])
    dispatcher = WhatsAppDispatcher(settings(tmp_path), store, session=session)
    result = dispatcher.dispatch("NG-00001")
    assert result["ok"] is False
    assert store.load("NG-00001")["dispatch"]["status"] == "failed"
    assert dispatcher.dispatch_pending()[0]["status"] == "failed"


def test_sent_incident_is_skipped(tmp_path):
    store = IncidentStore(tmp_path)
    store.save(payload(), JPEG, initial_dispatch=DispatchState(status="sent", attempts=1))
    session = FakeSession([])
    dispatcher = WhatsAppDispatcher(settings(tmp_path), store, session=session)
    result = dispatcher.dispatch("NG-00001")
    assert result["skipped"] is True
    assert session.calls == []
