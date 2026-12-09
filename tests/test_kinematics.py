from ai_engine.tracking.kinematics import summarize_kinematics


def track(speed, decel, heading, confirmed=True):
    return {
        "speed": speed,
        "deceleration": decel,
        "acceleration": -decel,
        "heading_change_deg": heading,
        "confirmed": confirmed,
    }


def test_empty_tracks():
    summary = summarize_kinematics([])
    assert summary.motion_state == "empty"
    assert summary.cue_score == 0.0


def test_normal_motion_has_low_cue():
    summary = summarize_kinematics([track(0.4, 0.05, 3), track(0.3, 0.02, 1)], decel_threshold=0.5)
    assert summary.motion_state == "normal"
    assert summary.cue_score < 0.2


def test_hard_braking_is_not_automatically_collision():
    summary = summarize_kinematics([track(0.35, 0.9, 5)], decel_threshold=0.5)
    assert summary.motion_state == "hard_braking"
    assert 0.0 < summary.cue_score < 1.0


def test_deceleration_plus_heading_change_is_possible_collision():
    summary = summarize_kinematics([track(0.3, 0.9, 70)], decel_threshold=0.5)
    assert summary.motion_state == "possible_collision"
    assert summary.cue_score > 0.8


def test_stationary_and_congestion_are_distinguished():
    stationary = summarize_kinematics([track(0.0, 0.0, 0), track(0.001, 0.0, 1)], decel_threshold=0.5)
    assert stationary.motion_state == "stationary"
    congestion = summarize_kinematics([track(0.03, 0.15, 2)], decel_threshold=0.5)
    assert congestion.motion_state == "congestion"
