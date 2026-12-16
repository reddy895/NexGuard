"""Tests for realistic CCTV Judge Demo scenario schema and metadata parsing."""

from __future__ import annotations

import json
from pathlib import Path

from ai_engine.camera import VideoSource
from ai_engine.demo_scenarios import (
    DEFAULT_METADATA_PATH,
    EvaluationMode,
    GroundTruthEvaluator,
    get_scenario_by_choice,
    get_scenario_by_key,
    load_demo_metadata,
)
from training.datasets.wikimedia_sources import compute_sha256


def test_real_demo_videos_open_and_match_verified_metadata() -> None:
    scenarios = load_demo_metadata(DEFAULT_METADATA_PATH)
    assert set(scenarios.keys()) == {"low", "moderate", "high"}

    for key, spec in scenarios.items():
        assert spec.video_path.exists(), f"Missing demo clip for {key}: {spec.video_path}"
        assert spec.is_real is True
        assert spec.is_synthetic is False
        assert spec.source_dataset
        assert spec.source_video_id
        assert spec.source_license
        assert spec.accident_category
        assert spec.annotation_confidence == "HIGH"
        assert 0.0 < spec.event_start_timestamp < spec.event_end_timestamp
        if spec.sha256:
            assert compute_sha256(spec.video_path) == spec.sha256

        src = VideoSource(str(spec.video_path))
        src.open()
        try:
            assert src.frame_width == 1280
            assert src.frame_height == 720
            assert src.total_frames > 100
            ok, frame = src.read()
            assert ok and frame is not None
            assert frame.shape == (720, 1280, 3)
        finally:
            src.release()


def _sample_real_metadata(tmp_dir: Path) -> Path:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("low_accident.mp4", "moderate_accident.mp4", "high_accident.mp4"):
        (tmp_dir / fname).write_bytes(b"real-clip-placeholder")
    payload = {
        "version": "2.0",
        "scenarios": {
            "low": {
                "scenario_id": "CCTV-LOW-01",
                "key": "low",
                "video_path": "low_accident.mp4",
                "source_dataset": "Wikimedia Commons Open Surveillance",
                "source_video_id": "sample_low.webm",
                "source_license": "CC BY-SA 3.0",
                "event_start_timestamp": 4.0,
                "event_end_timestamp": 9.5,
                "accident_category": "rear_end_minor",
                "human_reviewed_severity": "LOW",
                "expected_severity_level": 1,
                "involved_vehicle_ids": [10, 13],
                "annotation_confidence": "HIGH",
                "footage_type": "REAL",
            },
            "moderate": {
                "scenario_id": "CCTV-MOD-02",
                "key": "moderate",
                "video_path": "moderate_accident.mp4",
                "source_dataset": "Wikimedia Commons Open Surveillance",
                "source_video_id": "sample_mod.webm",
                "source_license": "Public domain",
                "event_start_timestamp": 3.5,
                "event_end_timestamp": 10.0,
                "accident_category": "intersection_collision",
                "human_reviewed_severity": "MODERATE",
                "expected_severity_level": 2,
                "involved_vehicle_ids": [3, 7],
                "annotation_confidence": "HIGH",
                "footage_type": "REAL",
            },
            "high": {
                "scenario_id": "CCTV-HIGH-03",
                "key": "high",
                "video_path": "high_accident.mp4",
                "source_dataset": "Wikimedia Commons Open Surveillance",
                "source_video_id": "sample_high.webm",
                "source_license": "Public domain",
                "event_start_timestamp": 5.0,
                "event_end_timestamp": 14.0,
                "accident_category": "multi_vehicle_highway_crash",
                "human_reviewed_severity": "HIGH",
                "expected_severity_level": 3,
                "involved_vehicle_ids": [2, 5, 9],
                "annotation_confidence": "HIGH",
                "footage_type": "REAL",
            },
        },
    }
    meta_path = tmp_dir / "metadata.json"
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return meta_path


def test_real_cctv_metadata_schema_parses_all_fields(tmp_path: Path) -> None:
    meta_path = _sample_real_metadata(tmp_path / "demo_videos")
    scenarios = load_demo_metadata(meta_path)
    assert set(scenarios.keys()) == {"low", "moderate", "high"}

    low = get_scenario_by_choice("1", meta_path)
    assert low.scenario_id == "CCTV-LOW-01"
    assert low.is_real is True
    assert low.is_synthetic is False
    assert low.source_dataset == "Wikimedia Commons Open Surveillance"
    assert low.source_license == "CC BY-SA 3.0"
    assert low.human_reviewed_severity == "LOW"
    assert low.expected_severity == "LOW"
    assert low.event_start_timestamp == 4.0
    assert low.event_end_timestamp == 9.5
    assert low.involved_vehicle_ids == (10, 13)
    assert low.is_within_event_interval(5.0) is True
    assert low.is_within_event_interval(1.0) is False

    mod = get_scenario_by_key("moderate", meta_path)
    assert mod.expected_severity_level == 2
    high = get_scenario_by_key("high", meta_path)
    assert high.expected_severity_level == 3


def test_ground_truth_evaluator_reports_disagreement_honestly(tmp_path: Path) -> None:
    meta_path = _sample_real_metadata(tmp_path / "demo_videos")
    scen = get_scenario_by_key("high", meta_path)
    ev = GroundTruthEvaluator(scen, EvaluationMode.JUDGE_SCENARIO)
    snap = ev.observe(timestamp_sec=6.0, ai_status="NONE", ai_severity="UNKNOWN", ai_confidence=0.12)
    assert snap.expected_severity == "HIGH"
    assert snap.ai_severity == "UNKNOWN"
    assert snap.agreement_status == "DISAGREEMENT"
    assert ev.summary_dict()["footage_type"] == "REAL"


def test_real_demo_choices_map_to_distinct_files_and_severities() -> None:
    """Verify menu choices 1/2/3 map cleanly to isolated video assets and severity labels."""
    scenarios = load_demo_metadata(DEFAULT_METADATA_PATH)
    assert set(scenarios.keys()) == {"low", "moderate", "high"}

    chosen = [get_scenario_by_choice(c, DEFAULT_METADATA_PATH) for c in ("1", "2", "3")]
    assert [s.video_path.name for s in chosen] == [
        "low_accident.mp4",
        "moderate_accident.mp4",
        "high_multi_vehicle_accident.mp4",
    ]
    assert [s.expected_severity for s in chosen] == ["LOW", "MODERATE", "HIGH"]
    assert len({s.scenario_id for s in chosen}) == 3
    assert len({s.video_path.resolve() for s in chosen}) == 3
    assert all(s.video_path.is_file() and bool(s.source_license.strip()) for s in chosen)
