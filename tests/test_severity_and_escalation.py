"""Tests for SeverityClassifier levels 1-4, safety guards, priority queuing, HUD colors, and escalation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ai_engine.accident_analyzer import AccidentAnalyzer, AccidentDecision
from ai_engine.alert_bridge import AlertBridge
from ai_engine.config import Settings
from ai_engine.damage_assessor import DamageAssessor, DamageResult
from ai_engine.detector import Detection, VehicleDetector
from ai_engine.incident_manager import IncidentLifecycleState, IncidentManager
from ai_engine.inference import InferenceEngine
from ai_engine.overlay import OverlayState, render_surveillance_overlay, severity_bgr_color
from ai_engine.severity import SeverityClassifier, SeverityLevel
from ai_engine.tracker import KinematicAssessment, TrackState, assess_kinematics
from backend.schemas.incident import IncidentRecord
from backend.services.incident_store import IncidentStore
from backend.services.whatsapp_client import DispatchOutcome


def _make_track(
    tid: int,
    *,
    decel: float = 0.0,
    heading_deg: float = 0.0,
    aspect_chg: float = 0.0,
    prev_speed: float = 0.02,
    speed: float = 0.02,
    bbox: tuple[float, float, float, float] = (100.0, 200.0, 180.0, 260.0),
) -> TrackState:
    return TrackState(
        track_id=tid,
        bbox=bbox,
        class_id=2,
        class_name="car",
        confidence=0.92,
        deceleration=decel,
        heading_change_deg=heading_deg,
        aspect_change=aspect_chg,
        prev_speed=prev_speed,
        speed=speed,
    )


def test_severity_levels_low_moderate_high_critical_and_safety_guards() -> None:
    clf = SeverityClassifier()

    # 1. Safety guard: unconfirmed SUSPECTED / NONE never fabricate severity, even with Severe damage
    kin_low = KinematicAssessment("NORMAL", 0.05, False, False, (1,), ())
    res_none = clf.classify(
        accident_status="NONE",
        accident_confidence=0.95,
        spatial_prob=0.95,
        temporal_prob=0.95,
        kinematics=kin_low,
        involved_tracks=[_make_track(1)],
        damage_result=DamageResult("Severe visible damage", 0.99, "DETECTED", True),
    )
    assert res_none.level == SeverityLevel.UNKNOWN

    res_susp = clf.classify(
        accident_status="SUSPECTED",
        accident_confidence=0.72,
        spatial_prob=0.75,
        temporal_prob=0.70,
        kinematics=kin_low,
        involved_tracks=[_make_track(1)],
    )
    assert res_susp.level == SeverityLevel.SUSPECTED
    assert "injur" not in res_susp.recommended_action.lower()
    assert "fatal" not in res_susp.recommended_action.lower()

    # 2. LEVEL 1 — LOW: minor single/minor impact, minor/no visible damage
    kin_minor = KinematicAssessment("COLLISION_CUE", 0.30, False, False, (1,), ())
    res_l1 = clf.classify(
        accident_status="CONFIRMED",
        accident_confidence=0.66,
        spatial_prob=0.65,
        temporal_prob=0.67,
        kinematics=kin_minor,
        involved_tracks=[_make_track(1, decel=0.008, heading_deg=8.0, prev_speed=0.010, speed=0.006)],
        damage_result=DamageResult("No visible damage", 0.80, "NONE", True),
    )
    assert res_l1.level == SeverityLevel.LOW
    assert res_l1.level_number == 1

    # 3. LEVEL 2 — MODERATE: 2 vehicles, moderate impact, minor/major visible damage
    kin_mod = KinematicAssessment("COLLISION_CUE", 0.56, True, False, (1, 2), (1, 2), False)
    res_l2 = clf.classify(
        accident_status="CONFIRMED",
        accident_confidence=0.78,
        spatial_prob=0.76,
        temporal_prob=0.80,
        kinematics=kin_mod,
        involved_tracks=[
            _make_track(1, decel=0.020, heading_deg=18.0, prev_speed=0.022, speed=0.005),
            _make_track(2, decel=0.015, heading_deg=12.0, prev_speed=0.018, speed=0.006),
        ],
        damage_result=DamageResult("Minor visible damage", 0.72, "DETECTED", True),
    )
    assert res_l2.level == SeverityLevel.MODERATE
    assert res_l2.level_number == 2

    # 4. LEVEL 3 — HIGH: severe visible damage / rollover + major collision kinematics
    kin_high = KinematicAssessment("COLLISION_CUE", 0.78, True, False, (1, 2), (1, 2), True)
    res_l3 = clf.classify(
        accident_status="CONFIRMED",
        accident_confidence=0.87,
        spatial_prob=0.85,
        temporal_prob=0.89,
        kinematics=kin_high,
        involved_tracks=[
            _make_track(1, decel=0.032, heading_deg=52.0, aspect_chg=0.65, prev_speed=0.030, speed=0.002),
            _make_track(2, decel=0.026, heading_deg=22.0, prev_speed=0.024, speed=0.003),
        ],
        damage_result=DamageResult("Major visible damage", 0.84, "DETECTED", True),
    )
    assert res_l3.level == SeverityLevel.HIGH
    assert res_l3.level_number == 3
    assert res_l3.rollover_detected is True

    # 5. LEVEL 4 — CRITICAL: multi-vehicle (>=3) + rollover + severe visible damage
    kin_crit = KinematicAssessment("COLLISION_CUE", 0.94, True, False, (1, 2, 3), (1, 2, 3), True)
    res_l4 = clf.classify(
        accident_status="CONFIRMED",
        accident_confidence=0.95,
        spatial_prob=0.94,
        temporal_prob=0.96,
        kinematics=kin_crit,
        involved_tracks=[
            _make_track(1, decel=0.045, heading_deg=85.0, aspect_chg=0.82, prev_speed=0.035, speed=0.001),
            _make_track(2, decel=0.038, heading_deg=60.0, aspect_chg=0.70, prev_speed=0.030, speed=0.001),
            _make_track(3, decel=0.030, heading_deg=42.0, prev_speed=0.025, speed=0.002),
        ],
        damage_result=DamageResult("Severe visible damage", 0.91, "DETECTED", True),
    )
    assert res_l4.level == SeverityLevel.CRITICAL
    assert res_l4.level_number == 4
    assert res_l4.accident_confidence != res_l4.damage_confidence
    assert res_l4.severity_confidence > 0.70


def test_priority_dispatch_queue_prioritizes_critical_before_low(tmp_path: Path) -> None:
    settings = Settings(
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        test_mode=False,
        whatsapp_production_dispatch=True,
        whatsapp_target="9591152862",
    )
    snap = tmp_path / "snap.jpg"
    snap.write_bytes(b"\xff\xd8\xff\xd9")

    dispatched_order: list[str] = []

    class _MockClient:
        def check_health(self):
            return {"status": "ok", "whatsapp_state": "READY", "ready": True}

        def dispatch_incident(self, record: IncidentRecord, **kwargs) -> DispatchOutcome:
            dispatched_order.append(f"{record.incident_id}:{record.severity}")
            return DispatchOutcome(status="sent", detail="ok", message_id="m1", ack=1)

    store = IncidentStore(
        incidents_dir=settings.incidents_dir,
        counter_path=settings.storage_dir / "counter.json",
        cooldown_seconds=60.0,
    )
    bridge = AlertBridge(settings=settings, store=store, client=_MockClient())  # type: ignore[arg-type]

    bridge.submit_incident(
        {
            "camera_id": "CAM-1",
            "camera_location": "Gate A",
            "confidence": 0.66,
            "involved_track_ids": [1],
            "severity": "LOW",
            "severity_level": 1,
            "severity_confidence": 0.61,
            "snapshot_path": str(snap),
            "timestamp": "2026-12-10 20:00:01",
        }
    )
    bridge.submit_incident(
        {
            "camera_id": "CAM-1",
            "camera_location": "Gate B",
            "confidence": 0.94,
            "involved_track_ids": [2, 3, 4],
            "severity": "CRITICAL",
            "severity_level": 4,
            "severity_confidence": 0.92,
            "snapshot_path": str(snap),
            "timestamp": "2026-12-10 20:00:02",
        }
    )

    bridge.process_once(retry_pending=False)
    assert dispatched_order[0].endswith(":CRITICAL")
    assert dispatched_order[1].endswith(":LOW")


def test_severity_escalation_moderate_to_critical_sends_single_escalation_alert(tmp_path: Path) -> None:
    # Write a 12-frame clip; confirm incident at MODERATE, then damage assessor upgrades to Severe -> CRITICAL.
    vid = tmp_path / "esc.mp4"
    writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (480, 320))
    for _ in range(10):
        writer.write(np.zeros((320, 480, 3), dtype=np.uint8))
    writer.release()

    t1 = Detection((120.0, 140.0, 200.0, 210.0), 0.9, 2, "car")
    t2 = Detection((170.0, 142.0, 250.0, 212.0), 0.9, 2, "car")
    t3 = Detection((140.0, 145.0, 225.0, 215.0), 0.9, 2, "car")
    dets = [
        [Detection((80.0, 140.0, 160.0, 210.0), 0.9, 2, "car"), Detection((240.0, 142.0, 320.0, 212.0), 0.9, 2, "car")],
        [Detection((135.0, 140.0, 215.0, 210.0), 0.9, 2, "car"), t2],
        [t1, t2],
        [t1, t2],
        [t1, t2, t3],
        [t1, t2, t3],
        [t1, t2, t3],
    ] + [[t1, t2, t3]] * 3

    class _Det(VehicleDetector):
        def __init__(self):
            super().__init__(weights="unused.pt", device="cpu")
            self.idx = 0

        def load(self):
            self._model = object()

        def detect(self, frame):
            out = dets[min(self.idx, len(dets) - 1)]
            self.idx += 1
            return out

    class _An(AccidentAnalyzer):
        def __init__(self):
            super().__init__("s.pt", "t.pt", device="cpu", confirm_frames=2)
            self.idx = 0

        def load(self):
            self._spatial = object()  # type: ignore[assignment]
            self._temporal = object()  # type: ignore[assignment]

        def analyze(self, frame_bgr, kinematics, vehicle_count, now=None):
            self.idx += 1
            if self.idx <= 3:
                return AccidentDecision(0.80, 0.82, 0.65, 0.78, "COLLISION_CUE", "CONFIRMED", self.idx == 2, self.idx, (1, 2))
            return AccidentDecision(0.95, 0.96, 0.94, 0.95, "COLLISION_CUE", "CONFIRMED", False, self.idx, (1, 2, 3))

    class _EscDamageAssessor(DamageAssessor):
        def __init__(self):
            super().__init__(model_path=None, assess_interval_frames=1)
            self.calls = 0

        def load(self):
            return True

        def assess_crop(self, frame_bgr, bbox, track_id, frame_index, force=False):
            self.calls += 1
            if frame_index <= 3:
                return DamageResult("Minor visible damage", 0.70, "DETECTED", True)
            return DamageResult("Severe visible damage", 0.93, "DETECTED", True)

    sent_calls: list[tuple[str, bool, str | None]] = []

    class _EscClient:
        def check_health(self):
            return {"status": "ok", "whatsapp_state": "READY", "ready": True}

        def dispatch_incident(self, record: IncidentRecord, is_escalation=False, previous_severity=None, dispatch_key=None):
            sent_calls.append((f"{record.incident_id}:{record.severity}", bool(is_escalation), previous_severity))
            return DispatchOutcome(status="sent", detail="sent", message_id=f"m-{len(sent_calls)}", ack=1)

    settings = Settings(
        camera_id="CAM-ESC",
        camera_location="Expressway KM 4",
        storage_dir=tmp_path / "storage",
        incidents_dir=tmp_path / "storage/incidents",
        snapshots_dir=tmp_path / "storage/snapshots",
        logs_dir=tmp_path / "storage/logs",
        test_mode=False,
        whatsapp_production_dispatch=True,
        whatsapp_target="9591152862",
    )
    bridge = AlertBridge(settings=settings, client=_EscClient())  # type: ignore[arg-type]
    engine = InferenceEngine(
        settings=settings,
        source=str(vid),
        headless=True,
        realtime_playback=False,
        detector=_Det(),
        analyzer=_An(),
        damage_assessor=_EscDamageAssessor(),
        alert_bridge=bridge,
    )
    engine.setup()
    # Process frames 1-2 -> confirm MODERATE, flush initial alert, then frame 3 (still MODERATE), then frames 4-10 -> CRITICAL escalation
    for _ in range(2):
        ok, frame = engine.camera.read()
        assert ok and frame is not None
        engine.process_frame(frame)
    bridge.process_once(retry_pending=False)
    for _ in range(8):
        ok, frame = engine.camera.read()
        if not ok or frame is None:
            break
        engine.process_frame(frame)
    engine.stop()
    bridge.process_once(retry_pending=False)

    assert engine.incidents_confirmed == 1
    assert len(sent_calls) == 2
    assert sent_calls[0][1] is False  # Initial alert
    assert sent_calls[1][1] is True   # Single CRITICAL escalation alert
    assert sent_calls[1][0].endswith(":CRITICAL")


def test_overlay_severity_colors_match_specification() -> None:
    assert severity_bgr_color("LOW") == (60, 220, 80)       # Green
    assert severity_bgr_color("MODERATE") == (0, 230, 255) # Yellow
    assert severity_bgr_color("HIGH") == (0, 140, 255)     # Orange
    assert severity_bgr_color("CRITICAL") == (0, 0, 255)   # Red
    assert severity_bgr_color("UNKNOWN") == (165, 170, 180) # Grey

    mgr = IncidentManager()
    tr = _make_track(7, decel=0.04, heading_deg=70.0, aspect_chg=0.7)
    inc, _ = mgr.register_confirmation([7], confidence=0.92, damage_assessment="Severe visible damage", damage_overlay_status="DETECTED")
    inc.severity = "CRITICAL"
    inc.severity_level = 4
    inc.severity_display = "LEVEL 4 — CRITICAL"
    inc.severity_confidence = 0.89

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    dec = AccidentDecision(0.92, 0.94, 0.88, 0.92, "COLLISION_CUE", "CONFIRMED", True, 3, (7,))
    out = render_surveillance_overlay(
        frame,
        [tr],
        dec,
        OverlayState(
            camera_id="CAM-01",
            camera_location="Main Rd",
            processing_fps=18.0,
            avg_latency_ms=42.0,
            source_fps=30.0,
            whatsapp_status="CONNECTED",
            lifecycle_state=IncidentLifecycleState.ACCIDENT_CONFIRMED,
            involved_tracks={7: inc},
            primary_incident=inc,
        ),
    )
    assert out.shape == frame.shape


def test_high_yolo_confidence_without_collision_never_fabricates_severity() -> None:
    clf = SeverityClassifier()
    tr = TrackState(track_id=1, bbox=(10.0, 20.0, 90.0, 70.0), class_id=2, class_name="car", confidence=0.99)
    kin = assess_kinematics([tr], (480, 640))
    sev = clf.classify(
        accident_status="NONE",
        accident_confidence=0.10,
        spatial_prob=0.12,
        temporal_prob=0.08,
        kinematics=kin,
        involved_tracks=[tr],
    )
    assert sev.level == SeverityLevel.UNKNOWN
    assert sev.is_determined() is False
    breakdown = sev.confidence_breakdown()
    assert breakdown["accident_confidence"] == 0.10
    assert breakdown["damage_confidence"] == 0.0
    assert breakdown["severity_confidence"] == 0.0

