"""Tests verifying all generated judge demo videos open cleanly with consistent resolution, FPS, and metadata."""

from __future__ import annotations

from pathlib import Path

import cv2

from ai_engine.camera import VideoSource
from ai_engine.demo_scenarios import DEFAULT_METADATA_PATH, load_demo_metadata


def test_demo_videos_open_with_consistent_geometry_and_fps() -> None:
    scenarios = load_demo_metadata(DEFAULT_METADATA_PATH)
    assert set(scenarios.keys()) == {"low", "moderate", "high"}

    for key, spec in scenarios.items():
        assert spec.video_path.exists(), f"Missing demo video for {key}: {spec.video_path}"
        assert spec.is_synthetic is True
        src = VideoSource(str(spec.video_path))
        src.open()
        try:
            assert src.frame_width == 1280
            assert src.frame_height == 720
            assert abs(src.source_fps - 30.0) < 0.5
            assert src.total_frames == 300
            ok, frame = src.read()
            assert ok and frame is not None
            assert frame.shape == (720, 1280, 3)
        finally:
            src.release()

        cap = cv2.VideoCapture(str(spec.video_path))
        assert cap.isOpened()
        cap.release()


def test_metadata_event_intervals_and_ground_truth_fields() -> None:
    scenarios = load_demo_metadata(DEFAULT_METADATA_PATH)
    assert scenarios["low"].expected_severity == "LOW"
    assert scenarios["low"].expected_severity_level == 1
    assert scenarios["moderate"].expected_severity == "MODERATE"
    assert scenarios["moderate"].expected_severity_level == 2
    assert scenarios["high"].expected_severity == "HIGH"
    assert scenarios["high"].expected_severity_level == 3
    for spec in scenarios.values():
        assert 0.0 < spec.event_interval_sec[0] < spec.event_interval_sec[1] < 10.0
        assert spec.expected_collision_event
        assert spec.source
        assert spec.license
