from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from ai_engine.evidence import EvidenceError, EvidenceWriter
from ai_engine.incident import build_incident


def make_incident():
    return build_incident("NG-00001", "CAM-01", "Junction", 0.9, 0.9, 0.95, 0.6, "possible_collision")


def test_writes_snapshot_and_metadata(tmp_path):
    writer = EvidenceWriter(tmp_path / "incidents")
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    result = writer.write(make_incident(), frame, supporting_frames=[frame, frame])
    assert Path(result["snapshot_path"]).exists()
    assert Path(result["metadata_path"]).exists()
    assert len(result["supporting_frames"]) == 2
    assert len(result["snapshot_sha256"]) == 64


def test_empty_snapshot_rejected(tmp_path):
    writer = EvidenceWriter(tmp_path / "incidents")
    with pytest.raises(EvidenceError):
        writer.write(make_incident(), np.zeros((0, 0, 3), dtype=np.uint8))


def test_retention_cleanup(tmp_path):
    writer = EvidenceWriter(tmp_path / "incidents")
    first = writer.write(make_incident(), np.zeros((20, 20, 3), dtype=np.uint8))
    old_dir = Path(first["incident_dir"])
    old_time = (datetime.now(timezone.utc) - timedelta(days=40)).timestamp()
    import os

    os.utime(old_dir, (old_time, old_time))
    removed = writer.cleanup(retention_days=30)
    assert old_dir.name in removed
    assert not old_dir.exists()
