import json

import pytest

from ai_engine.incident import Incident, IncidentIdGenerator, build_incident


def test_id_generator_persists_and_increments(tmp_path):
    state = tmp_path / "counter.json"
    generator = IncidentIdGenerator(state)
    assert generator.next_id() == "NG-00001"
    assert generator.next_id() == "NG-00002"
    reopened = IncidentIdGenerator(state)
    assert reopened.next_id() == "NG-00003"
    assert json.loads(state.read_text())["counter"] == 3


def test_corrupt_counter_is_explicit(tmp_path):
    state = tmp_path / "counter.json"
    state.write_text("not json")
    with pytest.raises(RuntimeError):
        IncidentIdGenerator(state)


def test_incident_validation():
    incident = build_incident(
        "NG-00001",
        "CAM-01",
        "Junction",
        0.9,
        0.85,
        0.95,
        0.7,
        "possible_collision",
    )
    assert incident.as_dict()["incident_id"] == "NG-00001"
    with pytest.raises(ValueError):
        Incident(
            incident_id="bad",
            camera_id="CAM-01",
            location="x",
            classification="accident",
            confidence=0.9,
            timestamp="now",
            source="ai_engine",
            spatial_score=0.9,
            temporal_score=0.9,
            kinematic_score=0.9,
            motion_state="normal",
        )
    with pytest.raises(ValueError):
        build_incident("NG-00001", "CAM-01", "x", 1.5, 0.5, 0.5, 0.5, "normal")
