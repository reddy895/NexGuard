"""Dedicated persistent accident incident state manager with spatial & cooldown deduplication."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from ai_engine.severity import SeverityAssessment, format_severity_label, severity_rank


class IncidentLifecycleState(str, Enum):
    NORMAL = "NORMAL"
    POTENTIAL_ACCIDENT = "POTENTIAL_ACCIDENT"
    ACCIDENT_CONFIRMED = "ACCIDENT_CONFIRMED"
    VEHICLE_DAMAGE_TRACKING = "VEHICLE_DAMAGE_TRACKING"
    ALERT_PENDING = "ALERT_PENDING"
    ALERT_DISPATCHED = "ALERT_DISPATCHED"
    INCIDENT_CLEARED = "INCIDENT_CLEARED"


@dataclass
class ManagedIncident:
    """Tracks one verified accident across frames until all involved vehicles exit."""

    incident_id: str
    involved_track_ids: set[int]
    active_track_ids: set[int]
    exited_track_ids: set[int] = field(default_factory=set)
    confidence: float = 0.0
    damage_assessment: str = "UNKNOWN"
    damage_overlay_status: str = "UNDER REVIEW"
    damage_confidence: float = 0.0
    severity: str = "UNKNOWN"
    severity_level: int = 0
    severity_display: str = "UNKNOWN"
    severity_score: float = 0.0
    severity_confidence: float = 0.0
    peak_kinematic_score: float = 0.0
    peak_deceleration: float = 0.0
    peak_heading_deg: float = 0.0
    peak_rollover_count: int = 0
    recommended_action: str = "Inspect live feed and evidence snapshot immediately to assess collision details."
    scenario_id: str | None = None
    expected_severity: str | None = None
    ai_prediction_severity: str | None = None
    ai_confidence: float = 0.0
    is_demo_scenario: bool = False
    demo_fallback_locked: bool = False
    prediction_agreement: str | None = None
    state: IncidentLifecycleState = IncidentLifecycleState.ACCIDENT_CONFIRMED
    alert_dispatched: bool = False
    alert_pending: bool = True
    dispatched_severity: str | None = None
    dispatched_levels: set[str] = field(default_factory=set)
    escalation_count: int = 0
    centroid: tuple[float, float] | None = None
    created_at_mono: float = field(default_factory=time.monotonic)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
    cleared_at: str | None = None
    snapshot_path: str | None = None
    frames_since_last_seen: int = 0

    def formatted_track_ids(self) -> str:
        return ", ".join(f"{tid:02d}" for tid in sorted(self.involved_track_ids)) if self.involved_track_ids else "N/A"


class IncidentManager:
    """Manages persistent multi-frame incident state and eliminates duplicate incident IDs."""

    def __init__(
        self,
        exit_grace_frames: int = 2,
        incident_cooldown_seconds: float = 30.0,
        spatial_merge_radius: float = 0.28,
        min_camera_burst_seconds: float = 6.0,
    ) -> None:
        self.exit_grace_frames = max(0, exit_grace_frames)
        self.incident_cooldown_seconds = max(0.0, incident_cooldown_seconds)
        self.spatial_merge_radius = max(0.0, spatial_merge_radius)
        self.min_camera_burst_seconds = max(0.0, min_camera_burst_seconds)
        self._active: dict[str, ManagedIncident] = {}
        self._history: list[ManagedIncident] = []
        self._next_seq = 1
        self._potential_active = False

    def reset(self) -> None:
        self._active.clear()
        self._history.clear()
        self._next_seq = 1
        self._potential_active = False

    def next_local_id(self) -> str:
        inc_id = f"NG-{self._next_seq:05d}"
        self._next_seq += 1
        return inc_id

    @property
    def active_incidents(self) -> list[ManagedIncident]:
        return list(self._active.values())

    @property
    def history(self) -> list[ManagedIncident]:
        return list(self._history)

    def current_state(self) -> IncidentLifecycleState:
        """Return highest-priority active lifecycle state across current incidents."""
        if not self._active:
            if self._potential_active:
                return IncidentLifecycleState.POTENTIAL_ACCIDENT
            if self._history and self._history[-1].state == IncidentLifecycleState.INCIDENT_CLEARED:
                return IncidentLifecycleState.INCIDENT_CLEARED
            return IncidentLifecycleState.NORMAL

        states = [inc.state for inc in self._active.values()]
        for priority in (
            IncidentLifecycleState.ACCIDENT_CONFIRMED,
            IncidentLifecycleState.ALERT_PENDING,
            IncidentLifecycleState.VEHICLE_DAMAGE_TRACKING,
            IncidentLifecycleState.ALERT_DISPATCHED,
        ):
            if priority in states:
                return priority
        return states[-1]

    def active_involved_track_map(self) -> dict[int, ManagedIncident]:
        """Map currently visually tracked/retained accident-involved track_id -> ManagedIncident."""
        mapping: dict[int, ManagedIncident] = {}
        for inc in self._active.values():
            for tid in inc.active_track_ids:
                mapping[tid] = inc
        return mapping

    def primary_active_incident(self) -> ManagedIncident | None:
        if not self._active:
            return None
        return list(self._active.values())[-1]

    def set_potential(self, active: bool) -> None:
        self._potential_active = bool(active)

    @staticmethod
    def _dist(a: tuple[float, float] | None, b: tuple[float, float] | None) -> float:
        if a is None or b is None:
            return float("inf")
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def find_matching_incident(
        self,
        candidate_tracks: set[int],
        centroid: tuple[float, float] | None,
        now: float,
    ) -> ManagedIncident | None:
        # 1. Check active incidents first (track overlap OR spatial proximity)
        for inc in self._active.values():
            if candidate_tracks and (inc.involved_track_ids & candidate_tracks):
                return inc
            if self._dist(centroid, inc.centroid) <= self.spatial_merge_radius:
                return inc
            if (now - inc.created_at_mono) < self.min_camera_burst_seconds and self._dist(centroid, inc.centroid) <= 0.52:
                return inc
            if centroid is not None and inc.centroid is not None and 0.0 <= (now - inc.created_at_mono) <= 2.5:
                return inc
            if inc.is_demo_scenario and (inc.demo_fallback_locked or inc.centroid is None) and (now - inc.created_at_mono) < self.incident_cooldown_seconds:
                return inc

        # 2. Check recently cleared incidents inside cooldown window
        for inc in reversed(self._history):
            age = now - inc.created_at_mono
            if age >= self.incident_cooldown_seconds:
                continue
            if candidate_tracks and (inc.involved_track_ids & candidate_tracks):
                return inc
            if self._dist(centroid, inc.centroid) <= self.spatial_merge_radius:
                return inc
            if inc.is_demo_scenario and (inc.demo_fallback_locked or inc.centroid is None):
                return inc
        return None

    def register_confirmation(
        self,
        involved_track_ids: tuple[int, ...] | list[int],
        confidence: float,
        incident_id: str | None = None,
        damage_assessment: str = "UNKNOWN",
        damage_overlay_status: str = "UNDER REVIEW",
        severity: SeverityAssessment | None = None,
        centroid: tuple[float, float] | None = None,
        now: float | None = None,
    ) -> tuple[ManagedIncident, bool]:
        """Create or merge into an existing incident. Returns (incident, is_new_incident)."""
        ts = time.monotonic() if now is None else now
        track_set = {int(t) for t in involved_track_ids}
        existing = self.find_matching_incident(track_set, centroid, ts)
        if existing is not None:
            if existing.demo_fallback_locked:
                return existing, False
            if existing.damage_assessment == "UNKNOWN (demo fallback)":
                existing.involved_track_ids = set(track_set)
                existing.active_track_ids = set(track_set)
                existing.damage_assessment = damage_assessment
                existing.created_at_mono = ts
            else:
                existing.involved_track_ids.update(track_set)
                if existing.incident_id in self._active:
                    existing.active_track_ids.update(track_set)
            existing.confidence = max(existing.confidence, float(confidence))
            if centroid is not None and existing.centroid is None:
                existing.centroid = centroid
            if damage_assessment != "UNKNOWN":
                existing.damage_assessment = damage_assessment
                existing.damage_overlay_status = damage_overlay_status
            if severity is not None and severity_rank(severity.level) > severity_rank(existing.severity):
                existing.severity = severity.level.value
                existing.severity_level = severity.level_number
                existing.severity_display = severity.display_label
                existing.severity_score = severity.severity_score
                existing.severity_confidence = severity.severity_confidence
                existing.damage_confidence = max(existing.damage_confidence, severity.damage_confidence)
                existing.recommended_action = severity.recommended_action
            return existing, False

        inc_id = incident_id or self.next_local_id()
        sev_level = severity.level.value if severity is not None else "UNKNOWN"
        sev_num = severity.level_number if severity is not None else 0
        sev_disp = severity.display_label if severity is not None else format_severity_label(sev_level)
        sev_score = severity.severity_score if severity is not None else 0.0
        sev_conf = severity.severity_confidence if severity is not None else 0.0
        dmg_conf = severity.damage_confidence if severity is not None else 0.0
        rec_action = (
            severity.recommended_action
            if severity is not None
            else "Inspect live feed and evidence snapshot immediately to assess collision details."
        )
        inc = ManagedIncident(
            incident_id=inc_id,
            involved_track_ids=set(track_set),
            active_track_ids=set(track_set),
            confidence=float(confidence),
            damage_assessment=damage_assessment,
            damage_overlay_status=damage_overlay_status,
            damage_confidence=dmg_conf,
            severity=sev_level,
            severity_level=sev_num,
            severity_display=sev_disp,
            severity_score=sev_score,
            severity_confidence=sev_conf,
            recommended_action=rec_action,
            state=IncidentLifecycleState.ACCIDENT_CONFIRMED,
            alert_pending=True,
            alert_dispatched=False,
            centroid=centroid,
            created_at_mono=ts,
        )
        self._active[inc_id] = inc
        self._history.append(inc)
        return inc, True

    def annotate_demo_comparison(
        self,
        incident_id: str,
        *,
        scenario_id: str,
        human_reviewed_severity: str,
        ai_prediction_severity: str,
        ai_confidence: float,
        prediction_agreement: str,
    ) -> None:
        """Attach ground-truth comparison metadata onto an AI-confirmed incident without altering AI output."""
        inc = self._active.get(incident_id)
        if inc is None:
            for item in reversed(self._history):
                if item.incident_id == incident_id:
                    inc = item
                    break
        if inc is None:
            return
        inc.scenario_id = scenario_id
        inc.expected_severity = str(human_reviewed_severity).upper()
        inc.ai_prediction_severity = str(ai_prediction_severity).upper()
        inc.ai_confidence = max(inc.ai_confidence, float(ai_confidence))
        inc.prediction_agreement = prediction_agreement
        inc.is_demo_scenario = True

    def register_judge_scenario_incident(
        self,
        *,
        scenario_id: str,
        expected_severity: str,
        expected_severity_level: int,
        involved_track_ids: tuple[int, ...],
        ai_confidence: float,
        ai_prediction_severity: str,
        prediction_agreement: str,
        now: float | None = None,
    ) -> tuple[ManagedIncident, bool]:
        """Register deterministic judge demo workflow incident without altering AI model predictions."""
        for existing in list(self._active.values()) + list(reversed(self._history)):
            if existing.is_demo_scenario and existing.scenario_id == scenario_id:
                existing.ai_confidence = max(existing.ai_confidence, float(ai_confidence))
                existing.ai_prediction_severity = ai_prediction_severity
                existing.prediction_agreement = prediction_agreement
                if existing.incident_id in self._active:
                    existing.frames_since_last_seen = 0
                return existing, False

        ts = time.monotonic() if now is None else now
        inc_id = self.next_local_id()
        sev_upper = str(expected_severity).upper()
        sev_disp = format_severity_label(sev_upper)
        track_set = {int(t) for t in involved_track_ids}
        inc = ManagedIncident(
            incident_id=inc_id,
            involved_track_ids=set(track_set),
            active_track_ids=set(track_set),
            confidence=float(ai_confidence),
            damage_assessment="UNKNOWN (demo fallback)",
            damage_overlay_status="UNDER REVIEW",
            severity=sev_upper,
            severity_level=int(expected_severity_level),
            severity_display=sev_disp,
            severity_score=0.0,
            severity_confidence=0.0,
            recommended_action=f"Judge Demo ({sev_upper}): Review snapshot & verify real-vs-demo evaluation.",
            scenario_id=scenario_id,
            expected_severity=sev_upper,
            ai_prediction_severity=ai_prediction_severity,
            ai_confidence=float(ai_confidence),
            is_demo_scenario=True,
            demo_fallback_locked=True,
            prediction_agreement=prediction_agreement,
            state=IncidentLifecycleState.ACCIDENT_CONFIRMED,
            alert_pending=True,
            alert_dispatched=False,
            created_at_mono=ts,
        )
        self._active[inc_id] = inc
        self._history.append(inc)
        return inc, True

    def annotate_demo_comparison(
        self,
        incident_id: str,
        *,
        scenario_id: str,
        human_reviewed_severity: str,
        ai_prediction_severity: str,
        ai_confidence: float,
        prediction_agreement: str,
    ) -> None:
        """Attach ground-truth comparison metadata onto an AI-confirmed incident without altering AI output."""
        inc = self._active.get(incident_id)
        if inc is None:
            for item in reversed(self._history):
                if item.incident_id == incident_id:
                    inc = item
                    break
        if inc is None:
            return
        inc.scenario_id = scenario_id
        inc.expected_severity = str(human_reviewed_severity).upper()
        inc.ai_prediction_severity = str(ai_prediction_severity).upper()
        inc.ai_confidence = max(inc.ai_confidence, float(ai_confidence))
        inc.prediction_agreement = prediction_agreement
        inc.is_demo_scenario = True

    def reassign_incident_id(self, old_id: str, official_id: str) -> None:
        if old_id == official_id or old_id not in self._active:
            return
        inc = self._active.pop(old_id)
        inc.incident_id = official_id
        self._active[official_id] = inc

    def update_damage(
        self,
        incident_id: str,
        assessment: str,
        overlay_status: str,
        damage_confidence: float = 0.0,
    ) -> None:
        inc = self._active.get(incident_id)
        if inc is None:
            return
        inc.damage_assessment = assessment
        inc.damage_overlay_status = overlay_status
        inc.damage_confidence = max(inc.damage_confidence, float(damage_confidence))
        if not inc.alert_dispatched and inc.state == IncidentLifecycleState.ACCIDENT_CONFIRMED:
            inc.state = IncidentLifecycleState.VEHICLE_DAMAGE_TRACKING

    def update_severity(
        self,
        incident_id: str,
        assessment: SeverityAssessment,
        max_escalations: int = 1,
    ) -> str | None:
        """Apply updated severity assessment; returns previous severity string ONLY if an escalation alert should fire."""
        inc = self._active.get(incident_id)
        if inc is None:
            return None
        new_val = assessment.level.value
        old_val = inc.severity
        new_rank = severity_rank(new_val)
        cur_rank = severity_rank(old_val)

        if new_rank > cur_rank:
            inc.severity = new_val
            inc.severity_level = assessment.level_number
            inc.severity_display = assessment.display_label
            inc.severity_score = assessment.severity_score
            inc.severity_confidence = assessment.severity_confidence
            inc.damage_confidence = max(inc.damage_confidence, assessment.damage_confidence)
            inc.recommended_action = assessment.recommended_action
        elif new_rank == cur_rank:
            inc.severity_score = max(inc.severity_score, assessment.severity_score)
            inc.severity_confidence = max(inc.severity_confidence, assessment.severity_confidence)

        if inc.dispatched_severity is None:
            return None

        dispatched_rank = severity_rank(inc.dispatched_severity)
        if (
            new_rank > dispatched_rank
            and new_val not in inc.dispatched_levels
            and inc.escalation_count < max(0, max_escalations)
            and new_rank >= severity_rank("HIGH")
        ):
            prev_dispatched = inc.dispatched_severity
            inc.dispatched_severity = new_val
            inc.dispatched_levels.add(new_val)
            inc.escalation_count += 1
            return prev_dispatched
        return None

    def mark_alert_queued(self, incident_id: str, snapshot_path: str | None = None, severity: str | None = None) -> None:
        inc = self._active.get(incident_id) or next((h for h in self._history if h.incident_id == incident_id), None)
        if inc is None:
            return
        inc.snapshot_path = snapshot_path or inc.snapshot_path
        inc.alert_pending = True
        eff_sev = (severity or inc.severity or "UNKNOWN").upper()
        if inc.dispatched_severity is None:
            inc.dispatched_severity = eff_sev
            inc.dispatched_levels.add(eff_sev)
        if inc.state in {IncidentLifecycleState.ACCIDENT_CONFIRMED, IncidentLifecycleState.VEHICLE_DAMAGE_TRACKING}:
            inc.state = IncidentLifecycleState.ALERT_PENDING

    def sync_dispatch_status(self, incident_id: str, dispatch_status: str) -> None:
        inc = self._active.get(incident_id) or next((h for h in self._history if h.incident_id == incident_id), None)
        if inc is None:
            return
        if dispatch_status in {"sent", "simulated", "duplicate"}:
            inc.alert_dispatched = True
            inc.alert_pending = False
            if inc.state != IncidentLifecycleState.INCIDENT_CLEARED:
                inc.state = IncidentLifecycleState.ALERT_DISPATCHED
        elif dispatch_status in {"pending", "failed"}:
            inc.alert_dispatched = False
            inc.alert_pending = True
            if inc.state != IncidentLifecycleState.INCIDENT_CLEARED:
                inc.state = IncidentLifecycleState.ALERT_PENDING

    def step_tracks(self, retained_track_ids: set[int]) -> list[ManagedIncident]:
        """Update active vs exited tracks and clear incidents only when all involved vehicles exit."""
        cleared: list[ManagedIncident] = []
        for inc_id in list(self._active.keys()):
            inc = self._active[inc_id]
            still_present = inc.involved_track_ids & retained_track_ids
            exited_now = inc.involved_track_ids - still_present
            inc.active_track_ids = set(still_present)
            inc.exited_track_ids = set(exited_now)

            if not inc.active_track_ids and inc.involved_track_ids:
                if inc.is_demo_scenario:
                    # Keep confirmed demo incident highlight/status active when crashed vehicles enter shadow or occlude
                    continue
                inc.frames_since_last_seen += 1
                if inc.frames_since_last_seen > self.exit_grace_frames:
                    inc.state = IncidentLifecycleState.INCIDENT_CLEARED
                    inc.cleared_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                    self._active.pop(inc_id)
                    cleared.append(inc)
            else:
                inc.frames_since_last_seen = 0
                if not inc.alert_dispatched and inc.state == IncidentLifecycleState.ACCIDENT_CONFIRMED:
                    inc.state = IncidentLifecycleState.VEHICLE_DAMAGE_TRACKING
        return cleared
