"""Tests for severity-based WhatsApp recipient routing, escalation, and UNKNOWN review holding."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from ai_engine.alert_bridge import AlertBridge
from ai_engine.config import Settings, load_settings
from backend.schemas.incident import IncidentRecord
from backend.services.whatsapp_client import WhatsAppIpcClient


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(url: str, timeout: float = 8.0) -> None:
    import requests

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            r = requests.get(f"{url}/health", timeout=0.5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.15)
    raise TimeoutError(f"WhatsApp IPC service did not become ready at {url}")


def test_settings_loads_and_validates_all_three_severity_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("WHATSAPP_LOW_TARGET", "WHATSAPP_MODERATE_TARGET", "WHATSAPP_HIGH_TARGET", "WHATSAPP_PRODUCTION_DISPATCH", "NEXGUARD_TEST_MODE"):
        monkeypatch.delenv(key, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "WHATSAPP_LOW_TARGET=919380844493",
                "WHATSAPP_MODERATE_TARGET=919448186093",
                "WHATSAPP_HIGH_TARGET=919591152862",
                "WHATSAPP_PRODUCTION_DISPATCH=true",
            ]
        ),
        encoding="utf-8",
    )
    settings = load_settings(env_path=env_file, base_dir=tmp_path)
    assert settings.validate() == []
    assert settings.target_for_severity("LOW") == "919380844493"
    assert settings.target_for_severity("MODERATE") == "919448186093"
    assert settings.target_for_severity("HIGH") == "919591152862"
    assert settings.target_for_severity("CRITICAL") == "919591152862"
    assert settings.target_for_severity("UNKNOWN") is None
    assert settings.target_for_severity("SUSPECTED") is None

    # Invalid individual severity recipient must fail validation cleanly
    bad_low = Settings(whatsapp_low_target="91XXXXXXXXXX")
    assert any("WHATSAPP_LOW_TARGET" in err for err in bad_low.validate())
    bad_mod = Settings(whatsapp_moderate_target="abc")
    assert any("WHATSAPP_MODERATE_TARGET" in err for err in bad_mod.validate())
    bad_high = Settings(whatsapp_high_target="")
    assert any("WHATSAPP_HIGH_TARGET" in err for err in bad_high.validate())


def test_whatsapp_ipc_client_skips_unknown_and_sends_severity_target(tmp_path: Path) -> None:
    snap = tmp_path / "snap.jpg"
    cv2.imwrite(str(snap), np.full((32, 32, 3), 150, dtype=np.uint8))

    session = MagicMock()
    client = WhatsAppIpcClient(base_url="http://127.0.0.1:8999", api_key="k", session=session)

    unk = IncidentRecord(
        incident_id="NG-UNK-01",
        created_at="2026-12-13T12:00:00Z",
        camera_id="CAM-01",
        camera_location="Junction",
        confidence=0.45,
        severity="UNKNOWN",
        severity_level=0,
        snapshot_path=str(snap),
        timestamp="2026-12-13 12:00:00",
    )
    unk_out = client.dispatch_incident(unk)
    assert unk_out.status == "review_required"
    assert session.post.call_count == 0

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "status": "sent",
        "dispatch_status": "DELIVERED",
        "recipient": "919448186093",
        "message_id": "msg-auth-mod",
        "ack": 1,
        "delivery_confirmed": True,
    }
    session.post.return_value = mock_resp

    mod = IncidentRecord(
        incident_id="NG-MOD-01",
        created_at="2026-12-13T12:00:01Z",
        camera_id="CAM-01",
        camera_location="Junction",
        confidence=0.84,
        severity="MODERATE",
        severity_level=2,
        routed_recipient="919448186093",
        snapshot_path=str(snap),
        timestamp="2026-12-13 12:00:01",
    )
    mod_out = client.dispatch_incident(mod)
    assert mod_out.status == "sent"
    assert mod_out.target_recipient == "919448186093"
    assert session.post.call_count == 1
    posted_data = session.post.call_args.kwargs["data"]
    assert posted_data["target"] == "919448186093"
    assert posted_data["severity"] == "MODERATE"


def test_alert_bridge_routes_all_severities_and_escalates_across_real_node_ipc(tmp_path: Path) -> None:
    port = _free_port()
    ipc_url = f"http://127.0.0.1:{port}"
    snap = tmp_path / "snapshots/inc.jpg"
    snap.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(snap), np.full((64, 64, 3), 180, dtype=np.uint8))

    settings = Settings(
        camera_id="CAM-01",
        camera_location="Outer Ring Road",
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "snapshots",
        logs_dir=tmp_path / "logs",
        whatsapp_ipc_url=ipc_url,
        whatsapp_api_key="routing-e2e-key",
        whatsapp_low_target="919380844493",
        whatsapp_moderate_target="919448186093",
        whatsapp_high_target="919591152862",
        dispatch_retries=0,
        test_mode=False,
    )
    bridge = AlertBridge(settings=settings)
    wa_session = tmp_path / "wa_session"

    env = {
        **os.environ,
        "WHATSAPP_IPC_HOST": "127.0.0.1",
        "WHATSAPP_IPC_PORT": str(port),
        "WHATSAPP_API_KEY": "routing-e2e-key",
        "WHATSAPP_LOW_TARGET": "919380844493",
        "WHATSAPP_MODERATE_TARGET": "919448186093",
        "WHATSAPP_HIGH_TARGET": "919591152862",
        "WHATSAPP_SESSION_DIR": str(wa_session),
        "LOGS_DIR": str(tmp_path / "logs"),
        "NEXGUARD_TEST_MODE": "true",
        "WHATSAPP_PRODUCTION_DISPATCH": "false",
    }
    proc = subprocess.Popen(["node", "whatsapp_service/bot.js"], env=env)
    try:
        _wait_for_health(ipc_url)
        assert bridge.refresh_health_once() == "CONNECTED"

        # 1. UNKNOWN -> held for manual review only
        rec_unk = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Outer Ring Road",
                "confidence": 0.55,
                "involved_track_ids": [1],
                "severity": "UNKNOWN",
                "severity_level": 0,
                "snapshot_path": str(snap),
                "timestamp": "2026-12-13 18:20:00",
            }
        )
        assert rec_unk.incident_id == "NG-00001"
        assert rec_unk.dispatch_status == "review_required"
        assert rec_unk.routed_recipient is None

        # 2. LOW, MODERATE, HIGH incidents -> each routes to its configured recipient
        rec_low = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Outer Ring Road",
                "confidence": 0.71,
                "involved_track_ids": [2],
                "severity": "LOW",
                "severity_level": 1,
                "snapshot_path": str(snap),
                "timestamp": "2026-12-13 18:20:02",
            }
        )
        rec_mod = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Outer Ring Road",
                "confidence": 0.84,
                "involved_track_ids": [3, 4],
                "severity": "MODERATE",
                "severity_level": 2,
                "snapshot_path": str(snap),
                "timestamp": "2026-12-13 18:20:04",
            }
        )
        rec_high = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Outer Ring Road",
                "confidence": 0.94,
                "involved_track_ids": [5, 6],
                "severity": "HIGH",
                "severity_level": 3,
                "snapshot_path": str(snap),
                "timestamp": "2026-12-13 18:20:06",
            }
        )
        bridge.process_once(retry_pending=False)

        assert bridge.store.get(rec_low.incident_id).routed_recipient == "919380844493"
        assert bridge.store.get(rec_mod.incident_id).routed_recipient == "919448186093"
        assert bridge.store.get(rec_high.incident_id).routed_recipient == "919591152862"

        # 3. Escalate NG-00002 from LOW -> MODERATE -> HIGH preserving incident_id & avoiding duplicates
        bridge.submit_escalation(
            rec_low.incident_id,
            {
                "previous_severity": "LOW",
                "severity": "MODERATE",
                "severity_level": 2,
                "severity_confidence": 0.81,
                "damage_assessment": "Minor visible damage",
                "damage_confidence": 0.72,
                "recommended_action": "Dispatch traffic unit",
                "snapshot_path": str(snap),
            },
        )
        bridge.process_once(retry_pending=False)
        # Repeat MODERATE escalation should be ignored cleanly
        bridge.submit_escalation(
            rec_low.incident_id,
            {
                "previous_severity": "LOW",
                "severity": "MODERATE",
                "severity_level": 2,
                "severity_confidence": 0.82,
            },
        )
        bridge.submit_escalation(
            rec_low.incident_id,
            {
                "previous_severity": "MODERATE",
                "severity": "HIGH",
                "severity_level": 3,
                "severity_confidence": 0.91,
                "damage_assessment": "Major visible damage",
                "damage_confidence": 0.88,
                "recommended_action": "Dispatch ambulance & rescue",
                "snapshot_path": str(snap),
            },
        )
        bridge.process_once(retry_pending=False)

        esc_rec = bridge.store.get(rec_low.incident_id)
        assert esc_rec is not None
        assert esc_rec.incident_id == "NG-00002"
        assert esc_rec.dispatched_severities == ["LOW", "MODERATE", "HIGH"]
        assert esc_rec.routed_recipient == "919591152862"
        assert [h["recipient"] for h in esc_rec.recipient_history] == [
            "919380844493",
            "919448186093",
            "919591152862",
        ]

        # Verify Node persistent incident_recipients.json matches
        node_map = json.loads((wa_session / "incident_recipients.json").read_text(encoding="utf-8"))
        assert node_map["NG-00002"]["recipients_notified"] == ["919380844493", "919448186093", "919591152862"]
        assert node_map["NG-00003"]["current_recipient"] == "919448186093"
        assert node_map["NG-00004"]["current_recipient"] == "919591152862"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_demo_involved_track_selector_prefers_moving_truck_over_stationary_car_and_locks_persistence(tmp_path: Path) -> None:
    from ai_engine.demo_scenarios import DEFAULT_METADATA_PATH, EvaluationMode, get_scenario_by_key
    from ai_engine.inference import InferenceEngine

    vid = tmp_path / "dummy.mp4"
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (1280, 720))
    for _ in range(4):
        wr.write(np.zeros((720, 1280, 3), dtype=np.uint8))
    wr.release()

    for key, expected_phone in (("low", "+919380844493"), ("moderate", "+919448186093"), ("high", "+919591152862")):
        scen = get_scenario_by_key(key, DEFAULT_METADATA_PATH)
        settings = Settings(
            storage_dir=tmp_path / key,
            incidents_dir=tmp_path / key / "inc",
            snapshots_dir=tmp_path / key / "snap",
            logs_dir=tmp_path / key / "logs",
            test_mode=True,
        )
        eng = InferenceEngine(
            settings=settings,
            source=str(vid),
            headless=True,
            scenario_spec=scen,
            evaluation_mode=EvaluationMode.JUDGE_SCENARIO,
        )
        # HUD shows routed recipient for that scenario tier, not hardcoded HIGH number
        assert expected_phone in eng._get_whatsapp_status()

    low_scen = get_scenario_by_key("low", DEFAULT_METADATA_PATH)
    eng_low = InferenceEngine(
        settings=Settings(
            storage_dir=tmp_path / "sel",
            incidents_dir=tmp_path / "sel/inc",
            snapshots_dir=tmp_path / "sel/snap",
            logs_dir=tmp_path / "sel/logs",
            test_mode=True,
        ),
        source=str(vid),
        headless=True,
        scenario_spec=low_scen,
        evaluation_mode=EvaluationMode.JUDGE_SCENARIO,
    )
    # Track 1 is stationary edge car; Track 4 is moving truck crashing under bridge
    eng_low._track_evidence = {
        1: {
            "track_id": 1,
            "class_name": "car",
            "bbox": (1010.0, 530.0, 1275.0, 700.0),
            "hits": 40,
            "frames_seen": 40,
            "avg_area": 45050.0,
            "max_area": 45050.0,
            "max_speed": 0.0004,
            "last_speed": 0.0001,
            "max_decel": 0.0002,
            "max_heading": 1.0,
            "max_aspect": 0.01,
            "ever_collided": False,
            "ever_suspected": False,
            "last_seen_ts": 5.5,
        },
        4: {
            "track_id": 4,
            "class_name": "truck",
            "bbox": (502.0, 329.0, 782.0, 588.0),
            "hits": 25,
            "frames_seen": 25,
            "avg_area": 72520.0,
            "max_area": 85000.0,
            "max_speed": 0.0236,
            "last_speed": 0.001,
            "max_decel": 0.006,
            "max_heading": 4.0,
            "max_aspect": 0.15,
            "ever_collided": False,
            "ever_suspected": False,
            "last_seen_ts": 6.5,
        },
    }
    assert eng_low._select_demo_involved_tracks() == (4,)

    # Demo fallback incident remains active even if occluded truck temporarily drops out
    inc, is_new = eng_low.incident_manager.register_judge_scenario_incident(
        scenario_id="CCTV-LOW-01",
        expected_severity="LOW",
        expected_severity_level=1,
        involved_track_ids=(4,),
        ai_confidence=0.12,
        ai_prediction_severity="UNKNOWN",
        prediction_agreement="DISAGREEMENT",
    )
    assert is_new is True
    for _ in range(10):
        cleared = eng_low.incident_manager.step_tracks(set())
        assert cleared == []
    assert eng_low.incident_manager.primary_active_incident() is inc


def test_escalation_race_routes_high_to_high_target_and_live_session_ignores_old_disk_incidents(tmp_path: Path) -> None:
    import threading
    from backend.schemas.incident import IncidentCreate
    from backend.services.incident_store import IncidentStore
    from backend.services.whatsapp_client import DispatchOutcome

    snap_old = tmp_path / "snapshots/old_yesterday.jpg"
    snap_live = tmp_path / "snapshots/live_upload.jpg"
    snap_esc = tmp_path / "snapshots/live_upload_esc_high.jpg"
    snap_old.parent.mkdir(parents=True, exist_ok=True)
    for sp in (snap_old, snap_live, snap_esc):
        cv2.imwrite(str(sp), np.full((64, 64, 3), 160, dtype=np.uint8))

    settings = Settings(
        camera_id="CAM-01",
        camera_location="Outer Ring Road",
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "snapshots",
        logs_dir=tmp_path / "logs",
        whatsapp_low_target="919380844493",
        whatsapp_moderate_target="919448186093",
        whatsapp_high_target="919591152862",
        test_mode=False,
    )

    # Pre-seed an abandoned failed incident from an earlier session on disk
    pre_store = IncidentStore(
        incidents_dir=settings.incidents_dir,
        counter_path=settings.storage_dir / "incident_counter.json",
        cooldown_seconds=60.0,
    )
    stale_rec, created = pre_store.create_or_dedup(
        IncidentCreate(
            camera_id="CAM-01",
            camera_location="Outer Ring Road",
            confidence=0.88,
            involved_track_ids=[9],
            severity="LOW",
            severity_level=1,
            snapshot_path=str(snap_old),
            timestamp="2026-12-14 10:00:00",
        ),
        initial_recipient="919380844493",
    )
    assert created is True
    pre_store.record_dispatch_attempt(
        stale_rec.incident_id,
        status="failed",
        detail="Offline yesterday",
        severity="LOW",
        target_recipient="919380844493",
    )

    # Now simulate a live uploaded-video session where MODERATE HTTP POST is in-flight while HIGH escalates
    sent_calls: list[tuple[str, str, str | None, str]] = []
    mod_in_flight = threading.Event()
    allow_mod_finish = threading.Event()

    class _RaceClient(WhatsAppIpcClient):
        def check_health(self):
            return {"status": "ok", "whatsapp_state": "READY", "ready": True}

        def dispatch_incident(self, record: IncidentRecord, *, is_escalation: bool = False, previous_severity: str | None = None, dispatch_key: str | None = None, target: str | None = None) -> DispatchOutcome:
            resolved = target or record.routed_recipient
            if record.severity == "MODERATE" and not is_escalation:
                mod_in_flight.set()
                allow_mod_finish.wait(timeout=3.0)
            sent_calls.append((record.incident_id, record.severity, resolved, record.snapshot_path))
            return DispatchOutcome(
                status="sent",
                detail="ok",
                message_id=f"msg-{len(sent_calls)}",
                ack=1,
                target_recipient=resolved,
            )

    bridge = AlertBridge(settings=settings, client=_RaceClient(), severity_settle_seconds=0.0)
    bridge.start()
    try:
        live_rec = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Outer Ring Road",
                "confidence": 0.72,
                "involved_track_ids": [2, 4],
                "severity": "MODERATE",
                "severity_level": 2,
                "snapshot_path": str(snap_live),
                "timestamp": "2026-12-15 19:45:00",
            }
        )
        assert live_rec.incident_id == "NG-00002"
        assert mod_in_flight.wait(timeout=3.0)

        # Escalate to HIGH while initial MODERATE dispatch is still awaiting WhatsApp ack
        bridge.submit_escalation(
            live_rec.incident_id,
            {
                "previous_severity": "MODERATE",
                "severity": "HIGH",
                "severity_level": 3,
                "severity_confidence": 0.86,
                "damage_assessment": "UNKNOWN",
                "damage_confidence": 0.0,
                "recommended_action": "Dispatch emergency units.",
                "snapshot_path": str(snap_esc),
            },
        )
        allow_mod_finish.set()
        bridge.drain(timeout=4.0)
        # Also explicitly trigger retry sweep; old NG-00001 on disk MUST NEVER be dispatched
        bridge.process_once(retry_pending=True)
    finally:
        bridge.stop()

    assert [c[0] for c in sent_calls] == ["NG-00002", "NG-00002"]
    assert sent_calls[0] == ("NG-00002", "MODERATE", "919448186093", str(snap_live))
    assert sent_calls[1] == ("NG-00002", "HIGH", "919591152862", str(snap_esc))

    final_live = bridge.store.get("NG-00002")
    assert final_live is not None
    assert final_live.routed_recipient == "919591152862"
    stale_after = bridge.store.get("NG-00001")
    assert stale_after is not None
    assert stale_after.dispatch_status == "failed"
    assert len(stale_after.dispatch_attempts) == 1


def test_demo_menu_scenario_isolation_and_single_recipient_per_incident(tmp_path: Path) -> None:
    """Covers TEST 1-3 (per-tier routing), TEST 4 (controlled escalation), TEST 5 (sequential isolation), TEST 6 (multi-incident)."""
    from ai_engine.cli_menu import prompt_input_source
    from ai_engine.demo_scenarios import DEFAULT_METADATA_PATH, load_demo_metadata
    from backend.services.whatsapp_client import DispatchOutcome

    snap = tmp_path / "snapshots/demo.jpg"
    snap.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(snap), np.full((64, 64, 3), 140, dtype=np.uint8))

    settings = Settings(
        camera_id="CAM-01",
        camera_location="Test Bay",
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "snapshots",
        logs_dir=tmp_path / "logs",
        whatsapp_low_target="919380844493",
        whatsapp_moderate_target="919448186093",
        whatsapp_high_target="919591152862",
        test_mode=False,
    )

    dispatches: list[tuple[str, str, str | None, bool]] = []

    class _MockClient(WhatsAppIpcClient):
        def check_health(self):
            return {"status": "ok", "whatsapp_state": "READY", "ready": True}

        def dispatch_incident(self, record: IncidentRecord, **kwargs) -> DispatchOutcome:
            dispatches.append((record.incident_id, record.severity, record.routed_recipient, bool(kwargs.get("is_escalation", False))))
            return DispatchOutcome(
                status="sent",
                detail="mocked",
                message_id=f"mock-{len(dispatches)}",
                ack=1,
                target_recipient=record.routed_recipient,
            )

    # TEST 5: Sequential menu selection keeps video files and expected labels isolated
    meta = load_demo_metadata(DEFAULT_METADATA_PATH)
    expected_menu = [
        ("1", "low", "LOW", "low_accident.mp4", "919380844493"),
        ("2", "moderate", "MODERATE", "moderate_accident.mp4", "919448186093"),
        ("3", "high", "HIGH", "high_multi_vehicle_accident.mp4", "919591152862"),
    ]
    assert len({meta[k].video_path.resolve() for _, k, _, _, _ in expected_menu}) == 3

    bridge = AlertBridge(settings=settings, client=_MockClient(), severity_settle_seconds=0.0)
    for idx, (choice, key, exp_sev, exp_video, exp_target) in enumerate(expected_menu, start=1):
        answers = iter([choice])
        selected = prompt_input_source(input_fn=lambda _: next(answers), print_fn=lambda _: None)
        assert selected.scenario_spec is not None
        assert selected.scenario_spec.key == key
        assert selected.scenario_spec.human_reviewed_severity == exp_sev
        assert selected.scenario_spec.video_path.name == exp_video

        rec = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Test Bay",
                "confidence": 0.85,
                "involved_track_ids": [1, 2],  # identical tracks across clips must remain isolated
                "severity": exp_sev,
                "severity_level": idx,
                "scenario_id": selected.scenario_spec.scenario_id,
                "is_demo_scenario": True,
                "snapshot_path": str(snap),
                "timestamp": f"2026-12-15 20:15:0{idx}",
            }
        )
        bridge.process_once(retry_pending=False)
        assert dispatches[-1] == (rec.incident_id, exp_sev, exp_target, False)
        bridge.reset_session_dedup()

    # TEST 6: 3 separate incidents -> 3 exact single-recipient dispatches
    assert len(dispatches) == 3
    assert [d[0] for d in dispatches] == ["NG-00001", "NG-00002", "NG-00003"]
    assert [d[2] for d in dispatches] == ["919380844493", "919448186093", "919591152862"]

    # TEST 4: Controlled escalation MODERATE (NG-00002) -> HIGH preserves ID NG-00002 & notifies HIGH once
    bridge.submit_escalation(
        "NG-00002",
        {
            "previous_severity": "MODERATE",
            "severity": "HIGH",
            "severity_level": 3,
            "severity_confidence": 0.90,
            "damage_assessment": "Major visible damage",
            "damage_confidence": 0.85,
            "recommended_action": "Dispatch rescue.",
            "snapshot_path": str(snap),
        },
    )
    bridge.process_once(retry_pending=False)
    assert len(dispatches) == 4
    assert dispatches[3] == ("NG-00002", "HIGH", "919591152862", True)


def test_rapid_moderate_to_high_settles_to_single_recipient_without_dual_dispatch(tmp_path: Path) -> None:
    """Covers TEST 7: one incident settling MODERATE->HIGH before dispatch notifies ONLY HIGH recipient (never both)."""
    from backend.services.whatsapp_client import DispatchOutcome

    snap_init = tmp_path / "snapshots/init.jpg"
    snap_high = tmp_path / "snapshots/high.jpg"
    snap_init.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(snap_init), np.full((64, 64, 3), 120, dtype=np.uint8))
    cv2.imwrite(str(snap_high), np.full((64, 64, 3), 200, dtype=np.uint8))

    settings = Settings(
        camera_id="CAM-01",
        camera_location="Test Junction",
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "snapshots",
        logs_dir=tmp_path / "logs",
        whatsapp_low_target="919380844493",
        whatsapp_moderate_target="919448186093",
        whatsapp_high_target="919591152862",
        test_mode=False,
    )

    sent_calls: list[tuple[str, str, str | None, str]] = []

    class _CountingClient(WhatsAppIpcClient):
        def check_health(self):
            return {"status": "ok", "whatsapp_state": "READY", "ready": True}

        def dispatch_incident(self, record: IncidentRecord, **kwargs) -> DispatchOutcome:
            sent_calls.append((record.incident_id, record.severity, record.routed_recipient, record.snapshot_path))
            return DispatchOutcome(
                status="sent",
                detail="mocked",
                message_id=f"settle-{len(sent_calls)}",
                ack=1,
                target_recipient=record.routed_recipient,
            )

    bridge = AlertBridge(settings=settings, client=_CountingClient(), severity_settle_seconds=0.35)
    bridge.start()
    try:
        rec = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Test Junction",
                "confidence": 0.72,
                "involved_track_ids": [1, 3],
                "severity": "MODERATE",
                "severity_level": 2,
                "snapshot_path": str(snap_init),
                "timestamp": "2026-12-15 20:16:00",
            }
        )
        time.sleep(0.05)
        # Rapid post-confirmation severity update within settle window
        bridge.submit_escalation(
            rec.incident_id,
            {
                "previous_severity": "MODERATE",
                "severity": "HIGH",
                "severity_level": 3,
                "severity_confidence": 0.82,
                "damage_assessment": "UNKNOWN",
                "damage_confidence": 0.0,
                "recommended_action": "Dispatch emergency response.",
                "snapshot_path": str(snap_high),
            },
        )
        time.sleep(0.6)
        bridge.drain(timeout=2.0)

        # Invalid/missing severity must NEVER broadcast or pick a fallback target
        bad_rec = bridge.submit_incident(
            {
                "camera_id": "CAM-01",
                "camera_location": "Test Junction",
                "confidence": 0.65,
                "involved_track_ids": [8],
                "severity": "INVALID_TIER",
                "severity_level": 0,
                "snapshot_path": str(snap_init),
                "timestamp": "2026-12-15 20:16:05",
            }
        )
        assert bad_rec.dispatch_status == "review_required"
        assert bad_rec.routed_recipient is None
    finally:
        bridge.stop()

    assert len(sent_calls) == 1
    assert sent_calls[0] == ("NG-00001", "HIGH", "919591152862", str(snap_high))




