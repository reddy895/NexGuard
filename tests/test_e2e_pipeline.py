"""Full end-to-end multi-frame pipeline integration tests (safe test mode)."""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.accident_analyzer import AccidentAnalyzer, AccidentDecision
from ai_engine.alert_bridge import AlertBridge
from ai_engine.config import Settings
from ai_engine.detector import Detection, VehicleDetector
from ai_engine.inference import InferenceEngine


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_health(url: str) -> None:
    import requests

    for _ in range(40):
        try:
            if requests.get(f"{url}/health", timeout=0.5).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.15)
    raise TimeoutError("WhatsApp service failed to start")


class _CollisionSimDetector(VehicleDetector):
    def __init__(self) -> None:
        super().__init__("unused.pt", device="cpu")
        self.idx = 0

    def load(self) -> None:
        self._model = object()

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.idx += 1
        return [
            Detection((120, 200, 220, 280), 0.92, 2, "car"),
            Detection((180, 205, 290, 285), 0.89, 7, "truck"),
        ]


class _CollisionSimAnalyzer(AccidentAnalyzer):
    def __init__(self) -> None:
        super().__init__("s.pt", "t.pt", device="cpu", confirm_frames=3)
        self.calls = 0

    def load(self) -> None:
        self._spatial = object()  # type: ignore[assignment]
        self._temporal = object()  # type: ignore[assignment]

    def analyze(self, frame_bgr, kinematics, vehicle_count, now=None) -> AccidentDecision:
        self.calls += 1
        confirmed = self.calls == 3
        status = "CONFIRMED" if self.calls >= 3 else "SUSPECTED"
        return AccidentDecision(
            spatial_prob=0.93,
            temporal_prob=0.95,
            kinematic_score=0.88,
            combined_confidence=0.94,
            motion_state="COLLISION_CUE",
            accident_status=status,
            confirmed_now=confirmed,
            consecutive_hits=self.calls,
            involved_track_ids=(1, 2),
        )


def test_e2e_confirmed_accident_saves_snapshot_and_dispatches_to_node(tmp_path: Path) -> None:
    vid = tmp_path / "crash_clip.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (640, 480))
    for i in range(10):
        writer.write(np.full((480, 640, 3), 50 + i * 10, dtype=np.uint8))
    writer.release()

    port = _free_port()
    ipc_url = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "WHATSAPP_IPC_HOST": "127.0.0.1",
        "WHATSAPP_IPC_PORT": str(port),
        "WHATSAPP_API_KEY": "e2e-key",
        "WHATSAPP_SESSION_DIR": str(tmp_path / "wa_session"),
        "LOGS_DIR": str(tmp_path / "logs"),
        "NEXGUARD_TEST_MODE": "true",
        "WHATSAPP_PRODUCTION_DISPATCH": "false",
    }
    proc = subprocess.Popen(["node", "whatsapp_service/bot.js"], env=env)
    try:
        _wait_health(ipc_url)
        settings = Settings(
            camera_id="CAM-E2E",
            camera_location="Intersection 9",
            max_fps=20,
            storage_dir=tmp_path / "storage",
            incidents_dir=tmp_path / "storage/incidents",
            snapshots_dir=tmp_path / "storage/snapshots",
            logs_dir=tmp_path / "logs",
            whatsapp_ipc_url=ipc_url,
            whatsapp_api_key="e2e-key",
            test_mode=False,
        )
        bridge = AlertBridge(settings)
        bridge.refresh_health_once()
        engine = InferenceEngine(
            settings=settings,
            source=str(vid),
            headless=True,
            realtime_playback=False,
            max_frames=6,
            detector=_CollisionSimDetector(),
            analyzer=_CollisionSimAnalyzer(),
            alert_bridge=bridge,
        )
        assert engine.run() == 0
        bridge.process_once(retry_pending=False)

        assert engine.incidents_confirmed == 1
        rec = bridge.store.get("NG-00001")
        assert rec is not None
        assert rec.camera_id == "CAM-E2E"
        assert Path(rec.snapshot_path).exists()
        assert rec.dispatch_status == "simulated"
    finally:
        proc.terminate()
        proc.wait(timeout=5)
