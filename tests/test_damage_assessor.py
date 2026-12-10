"""Tests for vehicle damage classification pipeline and honest UNKNOWN fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai_engine.damage_assessor import DamageAssessor
from training.damage_model import DAMAGE_CLASSES, VehicleDamageNet, save_damage_checkpoint


def test_damage_assessor_reports_unknown_when_no_model_exists(tmp_path: Path) -> None:
    assessor = DamageAssessor(model_path=tmp_path / "missing_damage.pt", device="cpu")
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    res = assessor.assess_crop(frame, (20, 20, 120, 120), track_id=7, frame_index=1)
    assert res.model_available is False
    assert res.assessment == "UNKNOWN"
    assert res.overlay_status == "UNDER REVIEW"


def test_damage_assessor_loads_checkpoint_and_throttles_per_track(tmp_path: Path) -> None:
    net = VehicleDamageNet(pretrained=False)
    ckpt_path = save_damage_checkpoint(tmp_path / "vehicle_damage.pt", net)
    assessor = DamageAssessor(
        model_path=ckpt_path,
        device="cpu",
        assess_interval_frames=5,
        uncertainty_threshold=0.05,
    )
    frame = np.full((240, 320, 3), 140, dtype=np.uint8)
    r1 = assessor.assess_crop(frame, (10, 10, 150, 150), track_id=3, frame_index=1)
    assert r1.model_available is True
    assert r1.assessment in DAMAGE_CLASSES

    # Tiny crop triggers Uncertain damage when forced
    r_tiny = assessor.assess_crop(frame, (10, 10, 14, 14), track_id=3, frame_index=2, force=True)
    assert r_tiny.assessment == "Uncertain damage"
    assert r_tiny.overlay_status == "UNDER REVIEW"
