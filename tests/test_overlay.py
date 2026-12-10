"""Tests for OpenCV surveillance HUD, RED vehicle highlighting, and aspect-ratio letterboxing."""

from __future__ import annotations

import numpy as np

from ai_engine.accident_analyzer import AccidentDecision
from ai_engine.display import letterbox_to_viewport
from ai_engine.incident_manager import IncidentLifecycleState, ManagedIncident
from ai_engine.overlay import OverlayState, render_surveillance_overlay
from ai_engine.tracker import TrackState


def test_overlay_renders_red_involved_and_green_normal_vehicles() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    tracks = [
        TrackState(track_id=7, bbox=(50, 120, 180, 240), class_id=2, class_name="car", confidence=0.92),
        TrackState(track_id=12, bbox=(360, 130, 500, 260), class_id=7, class_name="truck", confidence=0.87),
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
        OverlayState("CAM-01", "Gate 1", processing_fps=19.8, avg_latency_ms=14.2, source_fps=30.0, whatsapp_status="CONNECTED"),
    )
    assert out1.shape == frame.shape
    # Normal track 7 top border should be green (G > R)
    assert out1[120, 100, 1] > out1[120, 100, 2]

    inc = ManagedIncident(
        incident_id="NG-00012",
        involved_track_ids={7},
        active_track_ids={7},
        confidence=0.94,
        damage_assessment="Major visible damage",
        damage_overlay_status="DETECTED",
        state=IncidentLifecycleState.VEHICLE_DAMAGE_TRACKING,
    )
    confirmed_dec = AccidentDecision(
        spatial_prob=0.95,
        temporal_prob=0.92,
        kinematic_score=0.88,
        combined_confidence=0.94,
        motion_state="COLLISION_CUE",
        accident_status="CONFIRMED",
        confirmed_now=True,
        consecutive_hits=5,
        involved_track_ids=(7,),
    )
    out2 = render_surveillance_overlay(
        frame,
        tracks,
        confirmed_dec,
        OverlayState(
            "CAM-01",
            "Gate 1",
            processing_fps=18.5,
            avg_latency_ms=15.0,
            source_fps=0.0,
            whatsapp_status="DISCONNECTED",
            lifecycle_state=IncidentLifecycleState.VEHICLE_DAMAGE_TRACKING,
            involved_tracks={7: inc},
            suspected_tracks=set(),
            primary_incident=inc,
            dispatch_status="ALERT_PENDING",
            snapshot_notice="Snapshot saved",
        ),
    )
    assert out2.shape == frame.shape
    # Involved track 7 border is RED (R > G), unrelated track 12 remains GREEN (G > R)
    assert out2[120, 100, 2] > out2[120, 100, 1]
    assert out2[130, 420, 1] > out2[130, 420, 2]

    # Test AMBER/YELLOW suspected vehicle highlight (B=0, G=200, R=255)
    suspected_dec = AccidentDecision(
        spatial_prob=0.80,
        temporal_prob=0.80,
        kinematic_score=0.0,
        combined_confidence=0.46,
        motion_state="SUDDEN_BRAKING",
        accident_status="SUSPECTED",
        confirmed_now=False,
        consecutive_hits=1,
        involved_track_ids=(),
        suspected_track_ids=(12,),
    )
    out3 = render_surveillance_overlay(
        frame,
        tracks,
        suspected_dec,
        OverlayState(
            "CAM-01",
            "Gate 1",
            processing_fps=19.0,
            avg_latency_ms=12.0,
            source_fps=0.0,
            whatsapp_status="CONNECTED",
            lifecycle_state=IncidentLifecycleState.POTENTIAL_ACCIDENT,
            involved_tracks={},
            suspected_tracks={12},
        ),
    )
    # Track 12 bottom border (y=260) is AMBER (R=255, G=200, B=0) while Track 7 stays GREEN
    assert out3[260, 420, 2] > out3[260, 420, 0] and out3[260, 420, 1] >= 180
    assert out3[240, 100, 1] > out3[240, 100, 2]


def test_letterbox_preserves_aspect_ratio_without_distortion() -> None:
    src = np.full((720, 1280, 3), 180, dtype=np.uint8)  # 16:9
    # Fit into tall 1000x1000 viewport -> black bars top and bottom, centered 1000x562 content
    boxed = letterbox_to_viewport(src, 1000, 1000)
    assert boxed.shape == (1000, 1000, 3)
    assert np.all(boxed[10, 500] == 0)  # top bar
    assert np.all(boxed[500, 500] == 180)  # centered image
    assert np.all(boxed[990, 500] == 0)  # bottom bar
