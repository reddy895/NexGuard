"""Tests for dataset license verification, ACCIDENT Benchmark CSV parsing, and SHA-256 checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.datasets.accident_benchmark import check_kaggle_credentials, load_accident_benchmark_real_metadata
from training.datasets.converters import convert_accident_benchmark_real_to_intervals, extract_dota_temporal_intervals
from training.datasets.registry import get_dataset_spec, verify_non_synthetic_source
from training.datasets.wikimedia_sources import WIKIMEDIA_CCTV_CLIPS, compute_sha256, verify_clip_checksum


def test_dataset_license_registry_separates_cctv_and_non_cctv_sources() -> None:
    wiki = get_dataset_spec("wikimedia_cctv")
    ok_w, _ = wiki.validate_for_real_cctv_demo()
    assert ok_w is True
    assert wiki.allows_raw_video_redistribution is True

    tum = get_dataset_spec("dad_tum")
    ok_tum, _ = tum.validate_for_real_cctv_demo()
    assert ok_tum is False

    ab = get_dataset_spec("accident_benchmark")
    assert ab.allows_raw_video_redistribution is False
    assert "CC BY-NC-ND" in ab.license_name


def test_verify_non_synthetic_source_rejects_carla_or_synthetic() -> None:
    verify_non_synthetic_source("REAL", "Wikimedia Commons Open Surveillance")
    with pytest.raises(ValueError):
        verify_non_synthetic_source("SYNTHETIC", "OpenCV")
    with pytest.raises(ValueError):
        verify_non_synthetic_source("REAL", "ACCIDENT Benchmark synthetic_videos")


def test_accident_benchmark_real_csv_rejects_synthetic_entries(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    (root / "real_videos").mkdir(parents=True)
    (root / "real_videos" / "clip01.mp4").write_bytes(b"mp4")
    (root / "metadata-real.csv").write_text(
        "video,category,event_start,event_end,footage_type\n"
        "clip01.mp4,rear_end,2.5,6.0,REAL\n",
        encoding="utf-8",
    )
    clips = load_accident_benchmark_real_metadata(root, require_video_files=True)
    assert len(clips) == 1
    assert clips[0].video_id == "clip01"
    intervals = convert_accident_benchmark_real_to_intervals(root)
    assert intervals[0].event_start_timestamp == 2.5

    (root / "metadata-real.csv").write_text(
        "video,category,event_start,event_end,footage_type\n"
        "carla_synthetic_01.mp4,collision,1.0,4.0,SYNTHETIC\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_accident_benchmark_real_metadata(root)


def test_wikimedia_checksum_verification_and_dota_intervals(tmp_path: Path) -> None:
    sample = tmp_path / "sample.bin"
    sample.write_bytes(b"nexguard")
    clip = WIKIMEDIA_CCTV_CLIPS["hughes_park_rear_end"]
    assert verify_clip_checksum(clip, sample) is False
    assert len(compute_sha256(sample)) == 64

    dota_json = tmp_path / "metadata_val.json"
    dota_json.write_text(
        json.dumps({"vid_01": {"num_frames": 50, "anomaly_start": 15, "anomaly_end": 35, "anomaly_class": "crash"}}),
        encoding="utf-8",
    )
    intervals = extract_dota_temporal_intervals(dota_json, fps=10.0)
    assert len(intervals) == 1
    assert intervals[0].event_start_timestamp == 1.5
    assert intervals[0].event_end_timestamp == 3.5

    ok, msg = check_kaggle_credentials()
    assert isinstance(ok, bool) and msg
