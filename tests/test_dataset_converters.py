"""Tests for DoTA, CCD, and DAD annotation converters."""

from __future__ import annotations

import json
from pathlib import Path

from training.datasets.converters import (
    convert_ccd_crash_txt,
    convert_dad_annotations,
    convert_dota_metadata,
)


def test_convert_dota_metadata(tmp_path: Path) -> None:
    meta = {
        "clip_001": {"num_frames": 6, "anomaly_start": 3, "anomaly_end": 5, "anomaly_class": "collision"}
    }
    p = tmp_path / "metadata_val.json"
    p.write_text(json.dumps(meta), encoding="utf-8")
    recs = convert_dota_metadata(p)
    assert len(recs) == 6
    assert [r.label for r in recs] == [0, 0, 0, 1, 1, 1]


def test_convert_ccd_crash_txt(tmp_path: Path) -> None:
    line = "000001,[0, 0, 1, 1, 1],120,yt999,Day,Normal,Yes\n"
    p = tmp_path / "Crash-1500.txt"
    p.write_text(line, encoding="utf-8")
    recs = convert_ccd_crash_txt(p)
    assert len(recs) == 5
    assert recs[0].video_id == "000001"
    assert [r.label for r in recs] == [0, 0, 1, 1, 1]
    assert recs[2].metadata["timing"] == "Day"


def test_convert_dad_annotations(tmp_path: Path) -> None:
    dad = {"videos": [{"video_id": "dad_01", "num_frames": 5, "has_accident": True, "accident_frame": 2}]}
    p = tmp_path / "dad.json"
    p.write_text(json.dumps(dad), encoding="utf-8")
    recs = convert_dad_annotations(p)
    assert [r.label for r in recs] == [0, 0, 1, 1, 1]
