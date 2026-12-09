import pytest

from backend.schemas.incident import IncidentPayload
from backend.services.store import IncidentStore, StoreError

JPEG = b"\xff\xd8\xff\xe0" + b"0" * 32


def payload(incident_id="NG-00001"):
    return IncidentPayload(
        incident_id=incident_id,
        camera_id="CAM-01",
        location="Junction",
        confidence=0.9,
        timestamp="2026-01-01T00:00:00+00:00",
        spatial_score=0.9,
        temporal_score=0.95,
        kinematic_score=0.6,
        motion_state="possible_collision",
    )


def test_save_is_idempotent(tmp_path):
    store = IncidentStore(tmp_path)
    first = store.save(payload(), JPEG)
    second = store.save(payload(), JPEG)
    assert first["duplicate"] is False
    assert second["duplicate"] is True
    assert second["incident"]["incident_id"] == "NG-00001"
    assert (tmp_path / "NG-00001" / "snapshot.jpg").exists()
    assert store.stats()["total"] == 1


def test_invalid_id_and_image_rejected(tmp_path):
    store = IncidentStore(tmp_path)
    with pytest.raises(StoreError):
        store.save({**payload().model_dump(), "incident_id": "../evil"}, JPEG)
    with pytest.raises(StoreError):
        store.save(payload("NG-00002"), b"not an image")


def test_oversized_image_rejected(tmp_path):
    store = IncidentStore(tmp_path, max_image_bytes=10)
    with pytest.raises(StoreError):
        store.save(payload(), JPEG)


def test_list_pending_and_update_dispatch(tmp_path):
    store = IncidentStore(tmp_path)
    store.save(payload("NG-00001"), JPEG)
    store.save(payload("NG-00002"), JPEG)
    assert len(store.list()) == 2
    assert len(store.pending(max_attempts=3)) == 2
    updated = store.update_dispatch("NG-00001", status="failed", attempts=1, last_error="down")
    assert updated["dispatch"]["status"] == "failed"
    assert store.list(status="failed")[0]["incident_id"] == "NG-00001"
    store.update_dispatch("NG-00001", status="sent", attempts=2)
    assert len(store.pending(max_attempts=3)) == 1
