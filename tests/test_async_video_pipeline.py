"""Priority 6 tests for decoupled async video pipeline, playback/AI FPS separation, formats, controls, and CUDA fallback."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.accident_analyzer import AccidentAnalyzer, AccidentDecision
from ai_engine.camera import CameraError
from ai_engine.config import Settings
from ai_engine.detector import Detection, VehicleDetector
from ai_engine.inference import InferenceEngine


class _SlowStubDetector(VehicleDetector):
    def __init__(self, delay_s: float = 0.09) -> None:
        super().__init__(weights="unused.pt", device="cpu")
        self.delay_s = delay_s
        self.calls = 0

    def load(self) -> None:
        self._model = object()

    def detect(self, frame: np.ndarray) -> list[Detection]:
        self.calls += 1
        time.sleep(self.delay_s)
        return [Detection((40.0, 50.0, 140.0, 130.0), 0.9, 2, "car")]


class _FastStubAnalyzer(AccidentAnalyzer):
    def __init__(self) -> None:
        super().__init__("s.pt", "t.pt", device="cpu")

    def load(self) -> None:
        self._spatial = object()  # type: ignore[assignment]
        self._temporal = object()  # type: ignore[assignment]

    def analyze(self, frame_bgr: np.ndarray, kinematics, vehicle_count: int, now=None) -> AccidentDecision:
        return AccidentDecision(0.05, 0.05, 0.0, 0.05, "NORMAL", "NONE", False, 0, ())


def _make_clip(path: Path, codec: str, fps: float, size: tuple[int, int], count: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    assert writer.isOpened()
    for i in range(count):
        frame = np.full((size[1], size[0], 3), (i * 11) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def _test_settings(tmp_path: Path) -> Settings:
    return Settings(
        camera_id="CAM-ASYNC",
        camera_location="Async Corridor",
        max_fps=20,
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        test_mode=True,
    )


def test_slow_inference_does_not_stall_30fps_uploaded_playback(tmp_path: Path) -> None:
    vid = tmp_path / "smooth_30fps.mp4"
    _make_clip(vid, "mp4v", fps=30.0, size=(640, 360), count=24)

    det = _SlowStubDetector(delay_s=0.11)  # ~9 FPS max AI throughput
    engine = InferenceEngine(
        settings=_test_settings(tmp_path),
        source=str(vid),
        headless=True,
        realtime_playback=True,
        detector=det,
        analyzer=_FastStubAnalyzer(),
    )
    t0 = time.monotonic()
    rc = engine.run()
    elapsed = time.monotonic() - t0
    stats = engine.summary()

    assert rc == 0
    # 24 frames at 30 FPS should finish in ~0.8-1.1s, NOT 24 * 0.11s = 2.64s!
    assert elapsed < 1.8
    assert stats.playback_fps >= 20.0
    assert stats.avg_fps <= 20.5
    assert det.calls < 20


def test_avi_and_various_resolutions_fps_playback(tmp_path: Path) -> None:
    avi_path = tmp_path / "sample_24fps.avi"
    _make_clip(avi_path, "MJPG", fps=24.0, size=(1280, 720), count=8)

    mp4_hi = tmp_path / "sample_60fps.mp4"
    _make_clip(mp4_hi, "mp4v", fps=60.0, size=(854, 480), count=12)

    for p, exp_fps in ((avi_path, 24.0), (mp4_hi, 60.0)):
        engine = InferenceEngine(
            settings=_test_settings(tmp_path),
            source=str(p),
            headless=True,
            realtime_playback=True,
            detector=_SlowStubDetector(delay_s=0.005),
            analyzer=_FastStubAnalyzer(),
        )
        assert engine.run() == 0
        assert abs(engine.camera.source_fps - exp_fps) < 1.0
        assert engine.summary().avg_fps <= 20.5


def test_space_seek_completion_replay_and_new_video_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vid = tmp_path / "controls.mp4"
    _make_clip(vid, "mp4v", fps=25.0, size=(320, 240), count=20)

    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "setWindowProperty", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "moveWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda *a, **k: (0, 0, 1280, 720))
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a, **k: 1.0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: -1)

    engine = InferenceEngine(
        settings=_test_settings(tmp_path),
        source=str(vid),
        headless=False,
        start_fullscreen=True,
        realtime_playback=False,
        detector=_SlowStubDetector(delay_s=0.001),
        analyzer=_FastStubAnalyzer(),
    )
    engine.setup()
    assert engine.camera.total_frames == 20
    assert engine.camera.duration_seconds > 0.0

    # SPACE toggles pause/resume
    assert engine.handle_key(ord(" ")) is True
    assert engine._paused is True
    assert engine.handle_key(ord(" ")) is True
    assert engine._paused is False

    # RIGHT / LEFT seek keys update pending seek delta cleanly
    assert engine.handle_key(65363) is True
    assert engine._pending_seek_delta == 5.0
    assert engine.handle_key(65361) is True
    assert engine._pending_seek_delta == 0.0

    # Completed video replay (R) vs new video selection (N)
    engine._video_completed = True
    assert engine.handle_key(ord("r")) is True
    assert engine._video_completed is False
    assert engine._pending_replay is True

    engine._video_completed = True
    assert engine.handle_key(ord("n")) is False
    assert engine.next_action == "select_new"
    engine.stop()


def test_corrupted_or_invalid_video_and_cuda_runtime_cpu_fallback(tmp_path: Path) -> None:
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not-a-real-video-header")
    engine = InferenceEngine(
        settings=_test_settings(tmp_path),
        source=str(corrupt),
        headless=True,
        detector=_SlowStubDetector(delay_s=0.001),
        analyzer=_FastStubAnalyzer(),
    )
    with pytest.raises(CameraError):
        engine.run()

    class _FakeCudaFailModel:
        def predict(self, **kwargs):
            if str(kwargs.get("device")) == "cuda":
                raise RuntimeError("CUDA out of memory")
            return []

    det = VehicleDetector(weights="unused.pt", device="cpu", model_loader=lambda _: _FakeCudaFailModel())
    det._model = _FakeCudaFailModel()
    det.device = "cuda"
    assert det.detect(np.zeros((64, 64, 3), dtype=np.uint8)) == []
    assert det.device == "cpu"
