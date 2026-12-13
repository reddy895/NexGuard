"""Cross-process Python AlertBridge <-> Node.js WhatsApp IPC integration tests."""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from ai_engine.alert_bridge import AlertBridge
from ai_engine.config import Settings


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


def test_alert_bridge_disconnect_retention_and_node_ipc_retry(tmp_path: Path) -> None:
    port = _free_port()
    ipc_url = f"http://127.0.0.1:{port}"
    snap = tmp_path / "snapshots/inc.jpg"
    snap.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(snap), np.full((64, 64, 3), 120, dtype=np.uint8))

    settings = Settings(
        camera_id="CAM-01",
        camera_location="Bridge Integration",
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "snapshots",
        logs_dir=tmp_path / "logs",
        whatsapp_ipc_url=ipc_url,
        whatsapp_api_key="ipc-integration-key",
        dispatch_retries=0,
        test_mode=False,
    )

    bridge = AlertBridge(settings=settings)
    # 1. Node.js service offline -> video pipeline must NOT crash; incident retained as failed
    assert bridge.refresh_health_once() == "DISCONNECTED"
    rec = bridge.submit_incident(
        {
            "camera_id": "CAM-01",
            "camera_location": "Bridge Integration",
            "confidence": 0.94,
            "severity": "HIGH",
            "severity_level": 3,
            "snapshot_path": str(snap),
            "timestamp": "2026-12-10 17:30:00",
        }
    )
    assert rec.incident_id == "NG-00001"
    bridge.process_once(retry_pending=False)
    failed_rec = bridge.store.get("NG-00001")
    assert failed_rec is not None
    assert failed_rec.dispatch_status == "failed"

    # 2. Start real Node.js Express WhatsApp service in safe test mode and retry retained incident
    env = {
        **os.environ,
        "WHATSAPP_IPC_HOST": "127.0.0.1",
        "WHATSAPP_IPC_PORT": str(port),
        "WHATSAPP_API_KEY": "ipc-integration-key",
        "WHATSAPP_SESSION_DIR": str(tmp_path / "wa_session"),
        "LOGS_DIR": str(tmp_path / "logs"),
        "NEXGUARD_TEST_MODE": "true",
        "WHATSAPP_PRODUCTION_DISPATCH": "false",
    }
    proc = subprocess.Popen(["node", "whatsapp_service/bot.js"], env=env)
    try:
        _wait_for_health(ipc_url)
        assert bridge.refresh_health_once() == "CONNECTED"
        handled = bridge.process_once(retry_pending=True)
        assert handled >= 1
        delivered = bridge.store.get("NG-00001")
        assert delivered is not None
        assert delivered.dispatch_status == "simulated"
        assert (tmp_path / "logs/whatsapp_dispatch.jsonl").exists()
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_alert_bridge_maps_all_canonical_health_states(tmp_path: Path) -> None:
    from backend.services.whatsapp_client import WhatsAppIpcClient

    state_holder = {"state": "INITIALIZING", "ready": False, "last_error": None}

    class _FakeClient(WhatsAppIpcClient):
        def check_health(self):
            return dict(
                whatsapp_state=state_holder["state"],
                ready=state_holder["ready"],
                last_error=state_holder["last_error"],
            )

    settings = Settings(
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "snapshots",
        logs_dir=tmp_path / "logs",
        test_mode=False,
    )
    bridge = AlertBridge(settings=settings, client=_FakeClient())

    assert bridge.refresh_health_once() == "INITIALIZING"
    state_holder["state"] = "QR_REQUIRED"
    assert bridge.refresh_health_once() == "QR_REQUIRED"
    # AUTHENTICATED with ready=False must NOT report CONNECTED
    state_holder["state"] = "AUTHENTICATED"
    assert bridge.refresh_health_once() == "AUTHENTICATED"
    state_holder["state"] = "ERROR"
    state_holder["last_error"] = "Chrome crashed"
    assert bridge.refresh_health_once() == "ERROR"
    assert bridge.last_connection_error == "Chrome crashed"
    state_holder["state"] = "READY"
    state_holder["ready"] = True
    state_holder["last_error"] = None
    assert bridge.refresh_health_once() == "CONNECTED"
    assert bridge.last_health_ok_at is not None
