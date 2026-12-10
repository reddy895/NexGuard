"""Tests for persistent IncidentManager lifecycle, track recovery, and multi-accident handling."""

from __future__ import annotations

from ai_engine.detector import Detection
from ai_engine.incident_manager import IncidentLifecycleState, IncidentManager
from ai_engine.tracker import ByteTracker, assess_kinematics, select_accident_involved_tracks


def test_incident_persists_after_detection_drop_and_clears_on_exit() -> None:
    mgr = IncidentManager(exit_grace_frames=1)
    inc, is_new = mgr.register_confirmation([7, 8], confidence=0.92)
    assert is_new is True
    assert inc.state == IncidentLifecycleState.ACCIDENT_CONFIRMED
    assert inc.formatted_track_ids() == "07, 08"

    # Subsequent frame: YOLO/analyzer drops confidence, tracks 7 & 8 still tracked -> incident persists
    mgr.set_potential(False)
    cleared = mgr.step_tracks({7, 8, 12})
    assert cleared == []
    assert 7 in mgr.active_involved_track_map()
    assert 8 in mgr.active_involved_track_map()
    assert 12 not in mgr.active_involved_track_map()  # Unrelated vehicle stays normal

    # Dispatch completes -> state becomes ALERT_DISPATCHED while tracks stay highlighted
    mgr.sync_dispatch_status(inc.incident_id, "sent")
    assert mgr.current_state() == IncidentLifecycleState.ALERT_DISPATCHED

    # Vehicles exit camera frame -> grace frames elapse -> INCIDENT_CLEARED, preserved in history
    mgr.step_tracks({12})
    cleared = mgr.step_tracks({12})
    assert len(cleared) == 1
    assert cleared[0].state == IncidentLifecycleState.INCIDENT_CLEARED
    assert mgr.active_involved_track_map() == {}
    assert len(mgr.history) == 1


def test_multiple_distinct_accidents_and_duplicate_suppression() -> None:
    mgr = IncidentManager()
    inc1, new1 = mgr.register_confirmation([1, 2], confidence=0.90)
    assert new1 is True
    # Repeat confirmation on same vehicle pair -> duplicate suppressed
    inc1_dup, new_dup = mgr.register_confirmation([2], confidence=0.95)
    assert new_dup is False
    assert inc1_dup.incident_id == inc1.incident_id

    # Second collision with different vehicles [4, 5] -> creates NG-00002
    inc2, new2 = mgr.register_confirmation([4, 5], confidence=0.88)
    assert new2 is True
    assert inc2.incident_id != inc1.incident_id
    assert len(mgr.active_incidents) == 2


def test_bytetracker_recovers_temporarily_lost_track() -> None:
    tracker = ByteTracker(high_thresh=0.45, low_thresh=0.15, max_age=20)
    shape = (720, 1280, 3)

    # Establish track 1 over 3 frames
    for x in (200, 210, 220):
        tracks = tracker.update([Detection((x, 250, x + 90, 320), 0.9, 2, "car")], shape)
    orig_id = tracks[0].track_id

    # Vehicle temporarily disappears for 4 frames (complete miss)
    for _ in range(4):
        tracks = tracker.update([], shape)
    assert tracks == []
    assert orig_id in tracker.retained_track_ids()

    # Vehicle reappears nearby -> Stage 3 recovery preserves original ID
    tracks = tracker.update([Detection((235, 250, 325, 320), 0.88, 2, "car")], shape)
    assert len(tracks) == 1
    assert tracks[0].track_id == orig_id


def test_select_involved_tracks_excludes_distant_passing_vehicles() -> None:
    tracker = ByteTracker()
    shape = (720, 1280, 3)
    tracks = tracker.update(
        [
            Detection((200, 300, 300, 380), 0.9, 2, "car"),
            Detection((260, 305, 360, 385), 0.9, 2, "car"),
            Detection((950, 100, 1050, 180), 0.9, 7, "truck"),  # far unrelated truck
        ],
        shape,
    )
    kin = assess_kinematics(tracks, shape)
    involved = select_accident_involved_tracks(tracks, kin, shape)
    assert tracks[2].track_id not in involved
    assert set(involved) == {tracks[0].track_id, tracks[1].track_id}
