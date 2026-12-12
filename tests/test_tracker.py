"""Tests for ByteTracker ID stability, occlusion recovery, and braking vs collision cues."""

from __future__ import annotations

from ai_engine.detector import Detection
from ai_engine.tracker import ByteTracker, assess_kinematics


def test_bytetracker_maintains_ids_across_motion_and_low_conf_occlusion() -> None:
    tracker = ByteTracker(high_thresh=0.45, low_thresh=0.15)
    shape = (720, 1280, 3)

    # Frame 1: high-confidence detection creates track 1
    t1 = tracker.update([Detection((100, 100, 200, 200), 0.90, 2, "car")], shape)
    assert len(t1) == 1
    tid = t1[0].track_id

    # Frame 2: moves smoothly
    t2 = tracker.update([Detection((112, 100, 212, 200), 0.88, 2, "car")], shape)
    assert len(t2) == 1
    assert t2[0].track_id == tid

    # Frame 3: partial occlusion drops confidence to 0.22 -> Stage 2 ByteTrack recovers same ID
    t3 = tracker.update([Detection((124, 100, 224, 200), 0.22, 2, "car")], shape)
    assert len(t3) == 1
    assert t3[0].track_id == tid


def test_kinematics_distinguishes_sudden_braking_from_collision() -> None:
    tracker = ByteTracker()
    shape = (720, 1280, 3)

    # Vehicle A drives fast alone, then brakes sharply without hitting another vehicle
    xs = [100, 135, 170, 172, 172]
    assessments = []
    for x in xs:
        tracks = tracker.update([Detection((x, 300, x + 80, 360), 0.9, 2, "car")], shape)
        assessments.append(assess_kinematics(tracks, shape))
    assert any(a.motion_state == "SUDDEN_BRAKING" for a in assessments)
    assert all(a.motion_state != "COLLISION_CUE" for a in assessments)


def test_kinematics_detects_collision_overlap_with_deceleration() -> None:
    tracker = ByteTracker()
    shape = (720, 1280, 3)

    # Two cars converge rapidly and collide with overlap + sharp deceleration
    seq = [
        [(100, 300, 180, 360), (420, 300, 500, 360)],
        [(160, 300, 240, 360), (360, 300, 440, 360)],
        [(220, 300, 300, 360), (300, 300, 380, 360)],
        [(245, 300, 325, 360), (275, 300, 355, 360)],  # overlap + sharp drop
        [(246, 300, 326, 360), (274, 300, 354, 360)],
    ]
    states = []
    for box_a, box_b in seq:
        tracks = tracker.update(
            [Detection(box_a, 0.9, 2, "car"), Detection(box_b, 0.9, 2, "car")],
            shape,
        )
        states.append(assess_kinematics(tracks, shape))
    assert any(s.motion_state == "COLLISION_CUE" and s.collision_score >= 0.45 for s in states)


def test_single_vehicle_impact_cue_without_breaking_straight_braking() -> None:
    tracker = ByteTracker()
    shape = (720, 1280, 3)
    # Build sustained track (hits >= 5) moving steadily right, then slamming obstacle with bounce + deformation
    seq = [
        (100, 300, 200, 400),
        (125, 300, 225, 400),
        (150, 300, 250, 400),
        (175, 300, 275, 400),
        (200, 300, 300, 400),
        (196, 310, 315, 385),  # abrupt rebound / deformation
        (194, 310, 313, 385),
    ]
    states = []
    for box in seq:
        tracks = tracker.update([Detection(box, 0.9, 7, "truck")], shape)
        states.append(assess_kinematics(tracks, shape))
    assert any(s.motion_state == "COLLISION_CUE" and s.involved_track_ids == (1,) for s in states)
    assert tracker.total_tracks_created == 1


def test_detector_merge_box_teleport_artifact_is_damped() -> None:
    tracker = ByteTracker()
    shape = (720, 1280, 3)
    tracker.update([Detection((200, 300, 260, 360), 0.9, 2, "car")], shape)
    tracker.update([Detection((204, 300, 264, 360), 0.9, 2, "car")], shape)
    # Sudden >100% aspect jump with huge displacement should be damped, not treated as collision deceleration
    tr = tracker.update([Detection((360, 300, 560, 360), 0.9, 2, "car")], shape)
    assert tr[0].aspect_change == 0.0
    assert tr[0].deceleration == 0.0

