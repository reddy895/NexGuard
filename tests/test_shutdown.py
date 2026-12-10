"""Graceful shutdown tests for InferenceEngine, AlertBridge, and OpenCV windows."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.accident_analyzer import AccidentAnalyzer, AccidentDecision
from ai_engine.alert_bridge import AlertBridge
from ai_engine.config import Settings
from ai_engine.detector import VehicleDetector
from ai_engine.inference import InferenceEngine


def test_q_key_and_window_destroy_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vid = tmp_path / "loop.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (160, 120))
    for _ in range(10):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    destroyed = {"count": 0}
    shown = {"count": 0}
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "setWindowProperty", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "moveWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda *a, **k: (0, 0, 1280, 720))
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: shown.__setitem__("count", shown["count"] + 1))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a, **k: 1.0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: destroyed.__setitem__("count", destroyed["count"] + 1))

    keys = iter([-1, ord("q")])
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: next(keys, -1))

    class _Det(VehicleDetector):
        def load(self):
            self._model = object()

        def detect(self, frame):
            return []

    class _An(AccidentAnalyzer):
        def load(self):
            self._spatial = object()  # type: ignore[assignment]
            self._temporal = object()  # type: ignore[assignment]

        def analyze(self, frame_bgr, kinematics, vehicle_count, now=None):
            return AccidentDecision(0.05, 0.05, 0.0, 0.05, "NORMAL", "NONE", False, 0, ())

    settings = Settings(
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        test_mode=True,
    )
    bridge = AlertBridge(settings)
    bridge.start()
    engine = InferenceEngine(
        settings=settings,
        source=str(vid),
        headless=False,
        realtime_playback=False,
        detector=_Det("unused.pt"),
        analyzer=_An("s.pt", "t.pt"),
        alert_bridge=bridge,
    )
    try:
        rc = engine.run()
        assert rc == 0
        assert shown["count"] == 2
        assert destroyed["count"] >= 1
        assert engine.camera._cap is None
    finally:
        bridge.stop()
        assert bridge._worker is None or not bridge._worker.is_alive()

