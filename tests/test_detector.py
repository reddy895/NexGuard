from pathlib import Path

import numpy as np
import pytest

from ai_engine.detection.detector import DetectorError, DetectorUnavailableError, VehicleDetector


def test_missing_weights_is_explicit(tmp_path):
    detector = VehicleDetector(weights=tmp_path / "missing.pt")
    with pytest.raises(DetectorUnavailableError):
        detector.load()
    assert detector.status()["loaded"] is False


def test_detect_before_load_rejected(tmp_path):
    detector = VehicleDetector(weights=tmp_path / "missing.pt")
    with pytest.raises(DetectorUnavailableError):
        detector.detect(np.zeros((10, 10, 3), dtype=np.uint8))


@pytest.mark.skipif(
    not Path("models/weights/yolov8n.pt").exists(),
    reason="local YOLO weights not present",
)
def test_real_detector_on_blank_frame():
    detector = VehicleDetector(weights="models/weights/yolov8n.pt", device="cpu")
    detector.load()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(frame)
    assert isinstance(detections, list)
    status = detector.status()
    assert status["loaded"] is True
    assert status["frames_processed"] == 1
    assert status["last_latency_ms"] is not None
    with pytest.raises(DetectorError):
        detector.detect(np.zeros((0, 0, 3), dtype=np.uint8))
