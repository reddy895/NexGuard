import pytest

from ai_engine.detection.types import Detection
from ai_engine.tracking.tracker import MultiObjectTracker


def det(x1, y1, x2, y2, conf=0.9, label="car"):
    return Detection(x1, y1, x2, y2, conf, 2, label)


def test_association_keeps_ids_across_frames():
    tracker = MultiObjectTracker(iou_threshold=0.3, max_age=5)
    first = tracker.update([det(0, 0, 20, 20), det(100, 100, 120, 120)], timestamp=0.0, frame_width=200, frame_height=200)
    assert len(first) == 2
    ids = {t.track_id for t in first}

    second = tracker.update(
        [det(2, 0, 22, 20), det(102, 100, 122, 120)], timestamp=0.1, frame_width=200, frame_height=200
    )
    assert {t.track_id for t in second} == ids
    assert all(t.hits == 2 for t in second)


def test_velocity_and_heading_change():
    tracker = MultiObjectTracker()
    tracker.update([det(0, 0, 20, 20)], timestamp=0.0, frame_width=200, frame_height=200)
    tracker.update([det(4, 0, 24, 20)], timestamp=0.1, frame_width=200, frame_height=200)
    tracks = tracker.update([det(8, 4, 28, 24)], timestamp=0.2, frame_width=200, frame_height=200)
    assert tracks[0].speed > 0
    assert tracks[0].heading_change_deg > 10


def test_unmatched_track_ages_out():
    tracker = MultiObjectTracker(max_age=2)
    tracker.update([det(0, 0, 20, 20)], timestamp=0.0, frame_width=100, frame_height=100)
    assert len(tracker.tracks) == 1
    tracker.update([], timestamp=0.1, frame_width=100, frame_height=100)
    tracker.update([], timestamp=0.2, frame_width=100, frame_height=100)
    tracker.update([], timestamp=0.3, frame_width=100, frame_height=100)
    assert len(tracker.tracks) == 0
    assert tracker.status()["total_removed"] == 1


def test_new_unmatched_detection_creates_track():
    tracker = MultiObjectTracker()
    tracker.update([det(0, 0, 10, 10)], timestamp=0.0, frame_width=100, frame_height=100)
    tracks = tracker.update([det(50, 50, 60, 60)], timestamp=0.1, frame_width=100, frame_height=100)
    assert len(tracks) == 1
    assert len(tracker.tracks) == 2
    assert tracker.status()["total_created"] == 2


def test_kinematics_payload():
    tracker = MultiObjectTracker()
    tracker.update([det(0, 0, 20, 20)], timestamp=0.0, frame_width=100, frame_height=100)
    tracks = tracker.update([det(5, 0, 25, 20)], timestamp=0.1, frame_width=100, frame_height=100)
    payload = tracks[0].kinematics()
    for key in ("track_id", "speed", "acceleration", "heading_change_deg", "bbox", "confirmed"):
        assert key in payload
    assert payload["speed"] >= 0
