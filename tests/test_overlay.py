"""Tests for OpenCV surveillance HUD overlay rendering."""

from __future__ import annotations

import numpy as np

from ai_engine.accident_analyzer import AccidentDecision
from ai_engine.overlay import OverlayState, render_surveillance_overlay
from ai_engine.tracker import TrackState


def test_overlay_renders_monitoring_and_confirmed_states() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracks = [
        TrackState(track_id=1, bbox=(50, 120, 180, 240), class_id=2, class_name="car", confidence=0.92),
        TrackState(track_id=2, bbox=(160, 130, 300, 260), class_id=7, class_name="truck", confidence=0.87),
    ]
    normal_dec = AccidentDecision(
        spatial_prob=0.12,
        temporal_prob=0.10,
        kinematic_score=0.0,
        combined_confidence=0.11,
        motion_state="NORMAL",
        accident_status="NONE",
        confirmed_now=False,
        consecutive_hits=0,
        involved_track_ids=(),
    )
    out1 = render_surveillance_overlay(
        frame,
        tracks,
        normal_dec,
        OverlayState("CAM-01", "Gate 1", processing_fps=19.8, source_fps=30.0, whatsapp_status="CONNECTED"),
    )
    assert out1.shape == frame.shape
    assert np.any(out1 != frame)

    confirmed_dec = AccidentDecision(
        spatial_prob=0.95,
        temporal_prob=0.92,
        kinematic_score=0.88,
        combined_confidence=0.94,
        motion_state="COLLISION_CUE",
        accident_status="CONFIRMED",
        confirmed_now=True,
        consecutive_hits=5,
        involved_track_ids=(1, 2),
    )
    out2 = render_surveillance_overlay(
        frame,
        tracks,
        confirmed_dec,
        OverlayState(
            "CAM-01",
            "Gate 1",
            processing_fps=18.5,
            source_fps=0.0,
            whatsapp_status="DISCONNECTED",
            paused=False,
            incident_id="NG-00001",
            snapshot_notice="Snapshot saved",
        ),
    )
    assert out2.shape == frame.shape
    assert np.any(out2 != out1)
