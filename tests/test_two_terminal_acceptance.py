"""Two-terminal subprocess acceptance test (Terminal 1 npm backend + Terminal 2 main.py)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_VIDEO = ROOT / "data/samples/traffic.mp4"
WEIGHTS = ROOT / "models/weights/yolov8n.pt"
SPATIAL = ROOT / "models/accident_spatial.pt"
TEMPORAL = ROOT / "models/accident_temporal.pt"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.skipif(
    not (SAMPLE_VIDEO.exists() and WEIGHTS.exists() and SPATIAL.exists() and TEMPORAL.exists()),
    reason="Sample video or trained model weights missing",
)
def test_two_terminal_workflow_end_to_end(tmp_path: Path) -> None:
    port = _free_port()
    ipc_url = f"http://127.0.0.1:{port}"
    env_t1 = {
        **os.environ,
        "WHATSAPP_IPC_HOST": "127.0.0.1",
        "WHATSAPP_IPC_PORT": str(port),
        "WHATSAPP_API_KEY": "acc-key",
        "WHATSAPP_SESSION_DIR": str(tmp_path / "wa_session"),
        "LOGS_DIR": str(tmp_path / "logs"),
        "NEXGUARD_TEST_MODE": "true",
        "WHATSAPP_PRODUCTION_DISPATCH": "false",
    }

    t1 = subprocess.Popen(["npm", "run", "backend"], cwd=ROOT, env=env_t1, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        import requests

        ready = False
        for _ in range(50):
            try:
                r = requests.get(f"{ipc_url}/health", timeout=0.5)
                if r.status_code == 200 and r.json().get("ready"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.15)
        assert ready, "Terminal 1 npm run backend failed to become ready"

        has_gui = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        env_t2 = {
            **os.environ,
            "WHATSAPP_IPC_URL": ipc_url,
            "WHATSAPP_API_KEY": "acc-key",
            "STORAGE_DIR": str(tmp_path / "storage"),
            "INCIDENTS_DIR": str(tmp_path / "storage/incidents"),
            "SNAPSHOTS_DIR": str(tmp_path / "storage/snapshots"),
            "LOGS_DIR": str(tmp_path / "logs"),
            "DEVICE": "cpu",
        }
        cmd = [
            sys.executable,
            "main.py",
            "--video",
            str(SAMPLE_VIDEO),
            "--max-frames",
            "20",
            "--test-mode",
        ]
        if not has_gui:
            cmd.append("--headless")

        t0 = time.monotonic()
        res = subprocess.run(cmd, cwd=ROOT, env=env_t2, capture_output=True, text=True, timeout=60, check=False)
        elapsed = time.monotonic() - t0
        assert res.returncode == 0, f"Terminal 2 failed: {res.stderr}"
        assert elapsed >= 0.8  # 20 frames cannot finish faster than 20-FPS ceiling (~0.95s)
    finally:
        t1.terminate()
        t1.wait(timeout=5)
