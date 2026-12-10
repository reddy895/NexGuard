"""Integration smoke test using real trained local checkpoints on sample traffic video."""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from ai_engine.accident_analyzer import AccidentAnalyzer
from ai_engine.detector import VehicleDetector
from ai_engine.tracker import ByteTracker, assess_kinematics

ROOT = Path(__file__).resolve().parent.parent
YOLO_PATH = ROOT / "models/weights/yolov8n.pt"
SPATIAL_PATH = ROOT / "models/accident_spatial.pt"
TEMPORAL_PATH = ROOT / "models/accident_temporal.pt"
SAMPLE_VIDEO = ROOT / "data/samples/traffic.mp4"


@pytest.mark.skipif(
    not (YOLO_PATH.exists() and SPATIAL_PATH.exists() and TEMPORAL_PATH.exists() and SAMPLE_VIDEO.exists()),
    reason="Trained weights or sample traffic video not present on disk",
)
def test_real_checkpoints_process_normal_traffic_without_false_confirmation() -> None:
    detector = VehicleDetector(weights=YOLO_PATH, device="cpu", imgsz=640)
    detector.load()
    tracker = ByteTracker()
    analyzer = AccidentAnalyzer(
        spatial_model_path=SPATIAL_PATH,
        temporal_model_path=TEMPORAL_PATH,
        device="cpu",
        threshold=0.65,
        confirm_frames=5,
    )
    analyzer.load()

    cap = cv2.VideoCapture(str(SAMPLE_VIDEO))
    assert cap.isOpened()
    total_detections = 0
    decisions = []
    try:
        for _ in range(25):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            dets = detector.detect(frame)
            total_detections += len(dets)
            tracks = tracker.update(dets, frame.shape)
            kin = assess_kinematics(tracks, frame.shape)
            dec = analyzer.analyze(frame, kin, vehicle_count=len(tracks))
            decisions.append(dec)
    finally:
        cap.release()

    assert len(decisions) == 25
    assert total_detections > 0
    assert all(not d.confirmed_now for d in decisions)
