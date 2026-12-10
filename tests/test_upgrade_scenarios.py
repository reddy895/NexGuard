"""Comprehensive tests for all Section 9 detection, persistence, tracking, and dispatch scenarios."""

from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from ai_engine.accident_analyzer import AccidentAnalyzer, AccidentDecision
from ai_engine.alert_bridge import AlertBridge
from ai_engine.config import Settings
from ai_engine.damage_assessor import DamageAssessor
from ai_engine.detector import Detection, VehicleDetector
from ai_engine.incident_manager import IncidentLifecycleState
from ai_engine.inference import InferenceEngine
from ai_engine.tracker import ByteTracker
from training.damage_model import VehicleDamageNet, save_damage_checkpoint


class _ScriptedDetector(VehicleDetector):
    def __init__(self, frames_dets: list[list[Detection]]) -> None:
        super().__init__("unused.pt", device="cpu")
        self._frames_dets = frames_dets
        self._idx = 0

    def load(self) -> None:
        self._model = object()

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if self._idx >= len(self._frames_dets):
            return []
        out = self._frames_dets[self._idx]
        self._idx += 1
        return out


class _ScriptedAnalyzer(AccidentAnalyzer):
    def __init__(self, probs: list[float], confirm_frames: int = 3) -> None:
        super().__init__("s.pt", "t.pt", device="cpu", threshold=0.65, confirm_frames=confirm_frames, cooldown_seconds=0.0)
        self._probs = probs
        self._idx = 0

    def load(self) -> None:
        self._spatial = object()  # type: ignore[assignment]
        self._temporal = object()  # type: ignore[assignment]

    def _infer_models(self, frame_bgr: np.ndarray) -> tuple[float, float]:
        p = self._probs[min(self._idx, len(self._probs) - 1)]
        self._idx += 1
        return p, p


def _make_video(path: Path, count: int, w: int = 640, h: int = 480) -> None:
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (w, h))
    for i in range(count):
        wr.write(np.full((h, w, 3), (i * 7) % 255, dtype=np.uint8))
    wr.release()


def _make_settings(tmp_path: Path, ipc_url: str = "http://127.0.0.1:19991") -> Settings:
    return Settings(
        camera_id="CAM-01",
        camera_location="MG Road Junction",
        max_fps=20,
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        whatsapp_ipc_url=ipc_url,
        whatsapp_api_key="test-key",
        whatsapp_target="919591152862",
        dispatch_timeout_seconds=0.5,
        dispatch_retries=0,
        confirm_frames=3,
        test_mode=False,
    )


def test_single_frame_spike_does_not_confirm_or_dispatch(tmp_path: Path) -> None:
    vid = tmp_path / "spike.mp4"
    _make_video(vid, 6)
    dets = [[Detection((100, 200, 180, 260), 0.9, 2, "car"), Detection((150, 205, 230, 265), 0.9, 2, "car")]] * 6
    probs = [0.1, 0.95, 0.1, 0.1, 0.1, 0.1]  # Only 1 isolated spike frame
    events: list[dict[str, object]] = []
    engine = InferenceEngine(
        settings=_make_settings(tmp_path),
        source=str(vid),
        headless=True,
        realtime_playback=False,
        detector=_ScriptedDetector(dets),
        analyzer=_ScriptedAnalyzer(probs, confirm_frames=3),
        on_incident=lambda p: (events.append(p), "NG-00001")[1],
    )
    assert engine.run() == 0
    assert engine.incidents_confirmed == 0
    assert events == []


def test_persistent_red_highlight_disappear_reappear_and_exit_lifecycle(tmp_path: Path) -> None:
    vid = tmp_path / "persist.mp4"
    # Frames:
    # 0-3: vehicle 1 moves into vehicle 2 (collision cue) + distant truck 3
    # 4-5: analyzer drops confidence to 0.05, vehicles still present -> MUST remain RED
    # 6-8: involved vehicle 1 temporarily disappears (3 missed frames) -> retained
    # 9-10: vehicle 1 reappears -> recovers original track ID, still RED!
    # 11-18: both involved vehicles exit camera frame (beyond max_age=5) -> INCIDENT_CLEARED!
    c1_seq = [
        Detection((140, 250, 220, 320), 0.92, 2, "car"),
        Detection((175, 250, 255, 320), 0.92, 2, "car"),
        Detection((200, 250, 280, 320), 0.92, 2, "car"),
        Detection((202, 250, 282, 320), 0.92, 2, "car"),
        Detection((202, 250, 282, 320), 0.92, 2, "car"),
        Detection((202, 250, 282, 320), 0.92, 2, "car"),
    ]
    c2 = Detection((240, 255, 320, 325), 0.90, 2, "car")
    far = Detection((520, 60, 600, 120), 0.90, 7, "truck")
    dets = (
        [[c1_seq[i], c2, far] for i in range(6)]
        + [[c2, far]] * 3  # c1 disappears temporarily
        + [[c1_seq[-1], c2, far]] * 2  # c1 reappears
        + [[far]] * 8  # both involved exit frame
    )
    _make_video(vid, len(dets))
    probs = [0.92, 0.92, 0.92, 0.92, 0.05, 0.05] + [0.05] * 13

    net = VehicleDamageNet(pretrained=False)
    dmg_ckpt = save_damage_checkpoint(tmp_path / "vehicle_damage.pt", net)
    assessor = DamageAssessor(model_path=dmg_ckpt, device="cpu", assess_interval_frames=5)

    events: list[dict[str, object]] = []
    engine = InferenceEngine(
        settings=_make_settings(tmp_path),
        source=str(vid),
        headless=True,
        realtime_playback=False,
        tracker=ByteTracker(max_age=5),
        detector=_ScriptedDetector(dets),
        analyzer=_ScriptedAnalyzer(probs, confirm_frames=3),
        damage_assessor=assessor,
        on_incident=lambda p: (events.append(p), "NG-00001")[1],
    )
    engine.setup()
    active_counts_after_drop = []
    for f_idx in range(len(dets)):
        ok, frame = engine.camera.read()
        assert ok and frame is not None
        rendered, tracks, _ = engine.process_frame(frame)
        if f_idx == 4:
            # Even after analyzer prob dropped to 0.05, incident persists & excludes distant truck (id=3)
            inv_map = engine.incident_manager.active_involved_track_map()
            assert {1, 2}.issubset(set(inv_map.keys()))
            assert 3 not in inv_map
            active_counts_after_drop.append(len(inv_map))
        if f_idx == 9:
            # Vehicle 1 reappeared and recovered track ID 1
            assert any(t.track_id == 1 for t in tracks)
            assert 1 in engine.incident_manager.active_involved_track_map()
    engine.stop()

    assert active_counts_after_drop == [2]
    assert engine.incidents_confirmed == 1  # Duplicate alerts suppressed across all frames
    assert len(events) == 1
    assert engine.incident_manager.current_state() == IncidentLifecycleState.INCIDENT_CLEARED
    assert len(engine.incident_manager.history) == 1


def test_multiple_accidents_in_one_video(tmp_path: Path) -> None:
    vid = tmp_path / "two_crashes.mp4"
    pair1 = [Detection((100, 200, 180, 260), 0.9, 2, "car"), Detection((140, 205, 220, 265), 0.9, 2, "car")]
    pair2 = [Detection((400, 200, 480, 260), 0.9, 2, "car"), Detection((440, 205, 520, 265), 0.9, 7, "truck")]
    dets = [pair1] * 4 + [[]] * 6 + [pair2] * 4
    _make_video(vid, len(dets))
    probs = [0.92, 0.92, 0.92, 0.92] + [0.05] * 6 + [0.93, 0.93, 0.93, 0.93]

    events: list[dict[str, object]] = []
    engine = InferenceEngine(
        settings=_make_settings(tmp_path),
        source=str(vid),
        headless=True,
        realtime_playback=False,
        tracker=ByteTracker(max_age=3),
        detector=_ScriptedDetector(dets),
        analyzer=_ScriptedAnalyzer(probs, confirm_frames=3),
        on_incident=lambda p: (events.append(p), f"NG-{len(events):05d}")[1],
    )
    assert engine.run() == 0
    assert engine.incidents_confirmed == 2
    assert len(events) == 2
    assert set(events[0]["involved_track_ids"]) != set(events[1]["involved_track_ids"])


def test_normal_braking_and_congestion_do_not_false_trigger(tmp_path: Path) -> None:
    vid = tmp_path / "congestion.mp4"
    # 4 vehicles creeping slowly / braking without overlap
    dets = []
    for step in range(8):
        x_shift = step * 2 if step < 4 else 8
        dets.append(
            [
                Detection((50 + x_shift, 100, 120 + x_shift, 160), 0.9, 2, "car"),
                Detection((200 + x_shift, 100, 270 + x_shift, 160), 0.9, 2, "car"),
                Detection((350 + x_shift, 100, 420 + x_shift, 160), 0.9, 2, "car"),
                Detection((500 + x_shift, 100, 570 + x_shift, 160), 0.9, 7, "truck"),
            ]
        )
    _make_video(vid, len(dets))
    # Moderate visual noise ~0.72 damped by congestion/braking FP suppression
    probs = [0.72] * len(dets)

    events: list[dict[str, object]] = []
    engine = InferenceEngine(
        settings=_make_settings(tmp_path),
        source=str(vid),
        headless=True,
        realtime_playback=False,
        detector=_ScriptedDetector(dets),
        analyzer=_ScriptedAnalyzer(probs, confirm_frames=3),
        on_incident=lambda p: (events.append(p), "NG-00001")[1],
    )
    assert engine.run() == 0
    assert engine.incidents_confirmed == 0
    assert events == []


def test_whatsapp_disconnect_during_dispatch_recovers_on_reconnect(tmp_path: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
    ipc_url = f"http://127.0.0.1:{port}"
    settings = _make_settings(tmp_path, ipc_url=ipc_url)
    bridge = AlertBridge(settings)

    vid = tmp_path / "disconnect_crash.mp4"
    dets = [[Detection((100, 200, 180, 260), 0.9, 2, "car"), Detection((140, 205, 220, 265), 0.9, 2, "car")]] * 5
    _make_video(vid, 5)

    engine = InferenceEngine(
        settings=settings,
        source=str(vid),
        headless=True,
        realtime_playback=False,
        detector=_ScriptedDetector(dets),
        analyzer=_ScriptedAnalyzer([0.92] * 5, confirm_frames=3),
        alert_bridge=bridge,
    )
    assert engine.run() == 0
    assert engine.incidents_confirmed == 1
    bridge.process_once(retry_pending=False)
    assert bridge.store.get("NG-00001").dispatch_status == "failed"

    # Now Terminal 1 comes online -> durable retry recovers and dispatches
    env = {
        **os.environ,
        "WHATSAPP_IPC_HOST": "127.0.0.1",
        "WHATSAPP_IPC_PORT": str(port),
        "WHATSAPP_API_KEY": "test-key",
        "WHATSAPP_TARGET": "9591152862",
        "WHATSAPP_SESSION_DIR": str(tmp_path / "wa_session"),
        "LOGS_DIR": str(tmp_path / "storage/logs"),
        "NEXGUARD_TEST_MODE": "true",
        "WHATSAPP_PRODUCTION_DISPATCH": "false",
    }
    proc = subprocess.Popen(["node", "whatsapp_service/bot.js"], env=env)
    try:
        import requests

        for _ in range(40):
            try:
                if requests.get(f"{ipc_url}/health", timeout=0.4).status_code == 200:
                    break
            except Exception:
                pass
            time.sleep(0.15)
        bridge.process_once(retry_pending=True)
        rec = bridge.store.get("NG-00001")
        assert rec is not None
        assert rec.dispatch_status == "simulated"
    finally:
        proc.terminate()
        proc.wait(timeout=5)
