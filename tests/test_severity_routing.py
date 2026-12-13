"""Tests for severity-based WhatsApp recipient routing, escalation, and UNKNOWN review holding."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from ai_engine.alert_bridge import AlertBridge
from ai_engine.config import Settings, load_settings
from backend.schemas.incident import IncidentRecord
from backend.services.whatsapp_client import WhatsAppIpcClient


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(url: str, timeout: float = 8.0) -> None:
    import requests

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = requests.get(f"{url}/health", timeout=0.5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.15)
    raise TimeoutError(f"WhatsApp IPC service did not become ready at {url}")


def test_settings_loads_and_validates_all_three_severity_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("WHATSAPP_LOW_TARGET", "WHATSAPP_MODERATE_TARGET", "WHATSAPP_HIGH_TARGET", "WHATSAPP_PRODUCTION_DISPATCH", "NEXGUARD_TEST_MODE"):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "WHATSAPP_LOW_TARGET=919380844493",
                "WHATSAPP_MODERATE_TARGET=919448186093",
                "WHATSAPP_HIGH_TARGET=919591152862",
                "WHATSAPP_PRODUCTION_DISPATCH=true",
            ]
        ),
        encoding="utf-8",
    )
    settings = load_settings(env_path=env_file, base_dir=tmp_path)
    assert settings.validate() == []
    assert settings.target_for_severity("LOW") == "919380844493"
    assert settings.target_for_severity("MODERATE") == "919448186093"
    assert settings.target_for_severity("HIGH") == "919591152862"
    assert settings.target_for_severity("CRITICAL") == "919591152862"
    assert settings.target_for_severity("UNKNOWN") is None
    assert settings.target_for_severity("SUSPECTED") is None

    # Invalid individual severity recipient must fail validation cleanly
    bad_low = Settings(whatsapp_low_target="91XXXXXXXXXX")
    assert any("WHATSAPP_LOW_TARGET" in err for err in bad_low.validate())
    bad_mod = Settings(whatsapp_moderate_target="abc")
    assert any("WHATSAPP_MODERATE_TARGET" in err for err in bad_mod.validate())
    bad_high = Settings(whatsapp_high_target="")
    assert any("WHATSAPP_HIGH_TARGET" in err for err in bad_high.validate())


def test_whatsapp_ipc_client_skips_unknown_and_sends_severity_target(tmp_path: Path) -> None:
    snap = tmp_path / "snap.jpg"
    cv2.imwrite(str(snap), np.full((32, 32, 3), 150, dtype=np.uint8))

    session = MagicMock()
    client = WhatsAppIpcClient(base_url="http://127.0.0.1:8999", api_key="k", session=session)

    unk = IncidentRecord(
        incident_id="NG-UNK-01",
        created_at="2026-12-13T12:00:00Z",
        camera_id="CAM-01",
        camera_location="Junction",
        confidence=0.45,
        severity="UNKNOWN",
        severity_level=0,
        snapshot_path=str(snap),
        timestamp="2026-12-13 12:00:00",
    )
    unk_out = client.dispatch_incident(unk)
    assert unk_out.status == "review_required"
    assert session.post.call_count == 0

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "status": "sent",
        "dispatch_status": "DELIVERED",
        "recipient": "919448186093",
        "message_id": "msg-auth-mod",
        "ack": 1,
        "delivery_confirmed": True,
    }
    session.post.return_value = mock_resp

    mod = IncidentRecord(
        incident_id="NG-MOD-01",
        created_at="2026-12-13T12:00:01Z",
        camera_id="CAM-01",
        camera_location="Junction",
        confidence=0.84,
        severity="MODERATE",
        severity_level=2,
        routed_recipient="919448186093",
        snapshot_path=str(snap),
        timestamp="2026-12-13 12:00:01",
    )
    mod_out = client.dispatch_incident(mod)
    assert mod_out.status == "sent"
    assert mod_out.target_recipient == "919448186093"
    assert session.post.call_count == 1
    posted_data = session.post.call_args.kwargs["data"]
    assert posted_data["target"] == "919448186093"
    assert posted_data["severity"] == "MODERATE"


def test_alert_bridge_routes_all_severities_and_escalates_across_real_node_ipc(tmp_path: Path) -> None:
    port = _free_port()
    ipc_url = f"http://127.0.0.1:{port}"
    snap = tmp_path / "snapshots/inc.jpg"
    snap.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(snap), np.full((64, 64, 3), 180, dtype=np.uint8))

    settings = Settings(
        camera_id="CAM-01",
        camera_location="Outer Ring Road",
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "snapshots",
        logs_dir=tmp_path / "logs",
        whatsapp_ipc_url=ipc_url,
        whatsapp_api_key="routing-e2e-key",
        whatsapp_low_target="919380844493",
        whatsapp_moderate_target="919448186093",
        whatsapp_high_target="919591152862",
        dispatch_retries=0,
        test_mode=False,
    )
    bridge = AlertBridge(settings=settings)
    wa_session = tmp_path / "wa_session"

    env = {
        **os.environ,
        "WHATSAPP_IPC_HOST": "127.0.0.1",
        "WHATSAPP_IPC_PORT": str(port),
        "WHATSAPP_API_KEY": "routing-e2e-key",
        "WHATSAPP_LOW_TARGET": "919380844493",
        "WHATSAPP_MODERATE_TARGET": "919448186093",
        "WHATSAPP_HIGH_TARGET": "919591152862",
        "WHATSAPP_SESSION_DIR": str(wa_session),
        "LOGS_DIR": str(tmp_path / "logs"),
        "NEXGUARD_TEST_MODE": "true",
        "WHATSAPP_PRODUCTION_DISPATCH": "false",
    }
    proc = subprocess.Popen(["node", "whatsapp_service/bot.js"], env=env)
    try:
        _wait_for_health(ipc_url)
        assert bridge.refresh_health_once() == "CONNECTED"

        # 1. UNKNOWN -> held for manual review only
        rec_unk = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Outer Ring Road",
                "confidence": 0.55,
                "involved_track_ids": [1],
                "severity": "UNKNOWN",
                "severity_level": 0,
                "snapshot_path": str(snap),
                "timestamp": "2026-12-13 18:20:00",
            }
        )
        assert rec_unk.incident_id == "NG-00001"
        assert rec_unk.dispatch_status == "review_required"
        assert rec_unk.routed_recipient is None

        # 2. LOW, MODERATE, HIGH incidents -> each routes to its configured recipient
        rec_low = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Outer Ring Road",
                "confidence": 0.71,
                "involved_track_ids": [2],
                "severity": "LOW",
                "severity_level": 1,
                "snapshot_path": str(snap),
                "timestamp": "2026-12-13 18:20:02",
            }
        )
        rec_mod = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Outer Ring Road",
                "confidence": 0.84,
                "involved_track_ids": [3, 4],
                "severity": "MODERATE",
                "severity_level": 2,
                "snapshot_path": str(snap),
                "timestamp": "2026-12-13 18:20:04",
            }
        )
        rec_high = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Outer Ring Road",
                "confidence": 0.94,
                "involved_track_ids": [5, 6],
                "severity": "HIGH",
                "severity_level": 3,
                "snapshot_path": str(snap),
                "timestamp": "2026-12-13 18:20:06",
            }
        )
        bridge.process_once(retry_pending=False)

        assert bridge.store.get(rec_low.incident_id).routed_recipient == "919380844493"
        assert bridge.store.get(rec_mod.incident_id).routed_recipient == "919448186093"
        assert bridge.store.get(rec_high.incident_id).routed_recipient == "919591152862"

        # 3. Escalate NG-00002 from LOW -> MODERATE -> HIGH preserving incident_id & avoiding duplicates
        bridge.submit_escalation(
            rec_low.incident_id,
            {
                "previous_severity": "LOW",
                "severity": "MODERATE",
                "severity_level": 2,
                "severity_confidence": 0.81,
                "damage_assessment": "Minor visible damage",
                "damage_confidence": 0.72,
                "recommended_action": "Dispatch traffic unit",
                "snapshot_path": str(snap),
            },
        )
        bridge.process_once(retry_pending=False)
        # Repeat MODERATE escalation should be ignored cleanly
        bridge.submit_escalation(
            rec_low.incident_id,
            {
                "previous_severity": "LOW",
                "severity": "MODERATE",
                "severity_level": 2,
                "severity_confidence": 0.82,
            },
        )
        bridge.submit_escalation(
            rec_low.incident_id,
            {
                "previous_severity": "MODERATE",
                "severity": "HIGH",
                "severity_level": 3,
                "severity_confidence": 0.91,
                "damage_assessment": "Major visible damage",
                "damage_confidence": 0.88,
                "recommended_action": "Dispatch ambulance & rescue",
                "snapshot_path": str(snap),
            },
        )
        bridge.process_once(retry_pending=False)

        esc_rec = bridge.store.get(rec_low.incident_id)
        assert esc_rec is not None
        assert esc_rec.incident_id == "NG-00002"
        assert esc_rec.dispatched_severities == ["LOW", "MODERATE", "HIGH"]
        assert esc_rec.routed_recipient == "919591152862"
        assert [h["recipient"] for h in esc_rec.recipient_history] == [
            "919380844493",
            "919448186093",
            "919591152862",
        ]

        # Verify Node persistent incident_recipients.json matches
        node_map = json.loads((wa_session / "incident_recipients.json").read_text(encoding="utf-8"))
        assert node_map["NG-00002"]["recipients_notified"] == ["919380844493", "919448186093", "919591152862"]
        assert node_map["NG-00003"]["current_recipient"] == "919448186093"
        assert node_map["NG-00004"]["current_recipient"] == "919591152862"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

