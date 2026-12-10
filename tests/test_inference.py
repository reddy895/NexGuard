"""Tests for InferenceEngine loop, keyboard controls, 20-FPS cap, and snapshot creation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ai_engine.accident_analyzer import AccidentAnalyzer, AccidentDecision
from ai_engine.config import Settings
from ai_engine.detector import Detection, VehicleDetector
from ai_engine.inference import InferenceEngine


class _StubDetector(VehicleDetector):
    def __init__(self, dets: list[Detection]) -> None:
        super().__init__(weights="unused.pt", device="cpu")
        self._dets = dets

    def load(self) -> None:
        self._model = object()

    def detect(self, frame: np.ndarray) -> list[Detection]:
        return list(self._dets)


class _StubAnalyzer(AccidentAnalyzer):
    def __init__(self, confirm_on_call: int = 3) -> None:
        super().__init__("s.pt", "t.pt", device="cpu")
        self._calls = 0
        self._confirm_on_call = confirm_on_call

    def load(self) -> None:
        self._spatial = object()  # type: ignore[assignment]
        self._temporal = object()  # type: ignore[assignment]

    def analyze(self, frame_bgr: np.ndarray, kinematics, vehicle_count: int, now=None) -> AccidentDecision:
        self._calls += 1
        confirmed = self._calls == self._confirm_on_call
        status = "CONFIRMED" if self._calls >= self._confirm_on_call else "SUSPECTED"
        return AccidentDecision(
            spatial_prob=0.9,
            temporal_prob=0.92,
            kinematic_score=0.85,
            combined_confidence=0.91,
            motion_state="COLLISION_CUE",
            accident_status=status,
            confirmed_now=confirmed,
            consecutive_hits=self._calls,
            involved_track_ids=(1, 2),
        )


def _write_test_video(path: Path, num_frames: int = 10, fps: float = 30.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    assert writer.isOpened()
    for i in range(num_frames):
        frame = np.full((240, 320, 3), (i * 20) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_inference_engine_video_incident_and_keyboard_controls(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    _write_test_video(video_path, num_frames=12, fps=30.0)
    orig_bytes = video_path.read_bytes()

    settings = Settings(
        camera_id="CAM-TEST",
        camera_location="Lab Gate",
        max_fps=20,
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        test_mode=True,
    )
    events: list[dict[str, object]] = []
    engine = InferenceEngine(
        settings=settings,
        source=str(video_path),
        headless=True,
        realtime_playback=True,
        max_frames=5,
        detector=_StubDetector([Detection((20, 30, 120, 140), 0.9, 2, "car")]),
        analyzer=_StubAnalyzer(confirm_on_call=2),
        on_incident=lambda payload: (events.append(payload), "NG-00001")[1],
    )
    rc = engine.run()
    assert rc == 0
    assert engine.frames_processed == 5
    assert engine.incidents_confirmed == 1
    assert len(events) == 1
    assert Path(str(events[0]["snapshot_path"])).exists()
    # Original uploaded video must remain untouched
    assert video_path.read_bytes() == orig_bytes
    assert engine.summary().avg_fps <= 20.5

    # Keyboard controls: F toggles fullscreen, P toggles pause, S saves manual snapshot, R resets, Q quits
    assert engine.handle_key(ord("f")) is True
    assert engine.window.fullscreen is True
    assert engine.handle_key(ord("f")) is True
    assert engine.window.fullscreen is False
    assert engine.handle_key(ord("p")) is True
    assert engine._paused is True
    assert engine.handle_key(ord("p")) is True
    assert engine._paused is False
    engine._last_rendered_frame = np.zeros((240, 320, 3), dtype=np.uint8)
    assert engine.handle_key(ord("s")) is True
    assert any(p.name.startswith("CAM-TEST_manual_") for p in settings.snapshots_dir.iterdir())
    assert engine.handle_key(ord("r")) is True
    assert engine.active_incident_id is None
    assert engine.handle_key(ord("q")) is False

