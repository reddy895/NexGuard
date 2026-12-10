"""Error-handling, CPU-only fallback, invalid config, and disconnect isolation tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

import main as cli_main
from ai_engine.accident_analyzer import AccidentAnalyzer, ModelUnavailableError
from ai_engine.alert_bridge import AlertBridge
from ai_engine.config import Settings
from ai_engine.detector import DetectorUnavailableError, VehicleDetector
from ai_engine.inference import InferenceEngine


def test_invalid_env_config_returns_nonzero(tmp_path: Path) -> None:
    bad_env = tmp_path / ".env"
    bad_env.write_text("MAX_FPS=45\nDEVICE=auto\n", encoding="utf-8")
    rc = cli_main.main(["--env", str(bad_env), "--check"])
    assert rc == 2


def test_missing_video_file_returns_nonzero(tmp_path: Path) -> None:
    rc = cli_main.main(["--video", str(tmp_path / "does_not_exist.mp4"), "--headless"])
    assert rc == 1


def test_cpu_only_and_missing_models_fail_cleanly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    settings = Settings(device="cpu")
    assert settings.resolved_device() == "cpu"

    with pytest.raises(DetectorUnavailableError):
        VehicleDetector(weights=tmp_path / "missing.pt", device="cpu").load()

    with pytest.raises(ModelUnavailableError):
        AccidentAnalyzer(tmp_path / "s.pt", tmp_path / "t.pt", device="cpu").load()


def test_whatsapp_unreachable_does_not_stop_video_processing(tmp_path: Path) -> None:
    vid = tmp_path / "traffic.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (320, 240))
    for _ in range(5):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    settings = Settings(
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        whatsapp_ipc_url="http://127.0.0.1:19999",
        dispatch_timeout_seconds=0.2,
        dispatch_retries=0,
        test_mode=False,
    )
    bridge = AlertBridge(settings)
    bridge.start()

    class _NoopDet(VehicleDetector):
        def load(self):
            self._model = object()

        def detect(self, frame):
            return []

    class _NoopAnalyzer(AccidentAnalyzer):
        def load(self):
            self._spatial = object()  # type: ignore[assignment]
            self._temporal = object()  # type: ignore[assignment]

        def analyze(self, frame_bgr, kinematics, vehicle_count, now=None):
            from ai_engine.accident_analyzer import AccidentDecision

            return AccidentDecision(0.1, 0.1, 0.0, 0.1, "NORMAL", "NONE", False, 0, ())

    engine = InferenceEngine(
        settings=settings,
        source=str(vid),
        headless=True,
        realtime_playback=False,
        max_frames=4,
        detector=_NoopDet("unused.pt"),
        analyzer=_NoopAnalyzer("s.pt", "t.pt"),
        alert_bridge=bridge,
    )
    try:
        rc = engine.run()
        assert rc == 0
        assert engine.frames_processed == 4
    finally:
        bridge.stop()
