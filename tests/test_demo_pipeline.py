"""Tests for Judge Demo video loading, fullscreen toggle, FPS limits, replay, and clean exit."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ai_engine.accident_analyzer import AccidentAnalyzer, AccidentDecision
from ai_engine.config import Settings
from ai_engine.demo_scenarios import DEFAULT_METADATA_PATH, EvaluationMode, get_scenario_by_choice
from ai_engine.detector import VehicleDetector
from ai_engine.inference import InferenceEngine


class _StubDet(VehicleDetector):
    def __init__(self) -> None:
        super().__init__(weights="unused.pt", device="cpu")

    def load(self) -> None:
        self._model = object()

    def detect(self, frame: np.ndarray):
        return []


class _StubAn(AccidentAnalyzer):
    def __init__(self) -> None:
        super().__init__("s.pt", "t.pt", device="cpu")

    def load(self) -> None:
        self._spatial = object()  # type: ignore[assignment]
        self._temporal = object()  # type: ignore[assignment]

    def analyze(self, frame_bgr, kinematics, vehicle_count, now=None):
        return AccidentDecision(0.1, 0.1, 0.0, 0.1, "NORMAL", "NONE", False, 0, ())


def test_builtin_scenario_opens_fullscreen_respects_fps_and_exits_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scen = get_scenario_by_choice("2", metadata_path=DEFAULT_METADATA_PATH)
    fs_props: list[int] = []
    monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "setWindowProperty", lambda w, p, val: fs_props.append(int(val)))
    monkeypatch.setattr(cv2, "resizeWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "moveWindow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "getWindowImageRect", lambda *a, **k: (0, 0, 1920, 1080))
    monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *a, **k: 1.0)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    keys = iter([-1, ord(" "), ord(" "), ord("q")])
    monkeypatch.setattr(cv2, "waitKey", lambda *a, **k: next(keys, -1))

    settings = Settings(
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        test_mode=True,
    )
    eng = InferenceEngine(
        settings=settings,
        source=str(scen.video_path),
        headless=False,
        start_fullscreen=True,
        realtime_playback=True,
        detector=_StubDet(),
        analyzer=_StubAn(),
        scenario_spec=scen,
        evaluation_mode=EvaluationMode.JUDGE_SCENARIO,
    )
    rc = eng.run()
    assert rc == 0
    assert cv2.WINDOW_FULLSCREEN in fs_props
    assert eng.summary().avg_fps <= 20.5
    assert eng.camera._cap is None
