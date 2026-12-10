"""Dedicated persistent accident incident state manager."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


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
    state: IncidentLifecycleState = IncidentLifecycleState.ACCIDENT_CONFIRMED
    alert_dispatched: bool = False
    alert_pending: bool = True
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
    cleared_at: str | None = None
    snapshot_path: str | None = None
    frames_since_last_seen: int = 0

    def formatted_track_ids(self) -> str:
        return ", ".join(f"{tid:02d}" for tid in sorted(self.involved_track_ids)) if self.involved_track_ids else "N/A"


class IncidentManager:
    """Manages persistent multi-frame incident state independently of transient YOLO drops."""

    def __init__(self, exit_grace_frames: int = 2) -> None:
        self.exit_grace_frames = max(0, exit_grace_frames)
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
            if self._history:
                last = self._history[-1]
                if last.state == IncidentLifecycleState.INCIDENT_CLEARED:
                    return IncidentLifecycleState.INCIDENT_CLEARED
            return IncidentLifecycleState.NORMAL

        # Prefer showing ALERT_PENDING / ACCIDENT_CONFIRMED / VEHICLE_DAMAGE_TRACKING / ALERT_DISPATCHED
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

    def find_matching_active_incident(self, candidate_tracks: set[int]) -> ManagedIncident | None:
        if not candidate_tracks:
            return None
        for inc in self._active.values():
            if inc.involved_track_ids & candidate_tracks:
                return inc
        return None

    def register_confirmation(
        self,
        involved_track_ids: tuple[int, ...] | list[int],
        confidence: float,
        incident_id: str | None = None,
        damage_assessment: str = "UNKNOWN",
        damage_overlay_status: str = "UNDER REVIEW",
    ) -> tuple[ManagedIncident, bool]:
        """Create or update a persistent confirmed incident. Returns (incident, is_new_incident)."""
        track_set = set(int(t) for t in involved_track_ids)
        existing = self.find_matching_active_incident(track_set)
        if existing is not None:
            existing.involved_track_ids.update(track_set)
            existing.active_track_ids.update(track_set)
            existing.confidence = max(existing.confidence, float(confidence))
            if damage_assessment != "UNKNOWN":
                existing.damage_assessment = damage_assessment
                existing.damage_overlay_status = damage_overlay_status
            return existing, False

        inc_id = incident_id or self.next_local_id()
        inc = ManagedIncident(
            incident_id=inc_id,
            involved_track_ids=set(track_set),
            active_track_ids=set(track_set),
            confidence=float(confidence),
            damage_assessment=damage_assessment,
            damage_overlay_status=damage_overlay_status,
            state=IncidentLifecycleState.ACCIDENT_CONFIRMED,
            alert_pending=True,
            alert_dispatched=False,
        )
        self._active[inc_id] = inc
        self._history.append(inc)
        return inc, True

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
    ) -> None:
        inc = self._active.get(incident_id)
        if inc is None:
            return
        inc.damage_assessment = assessment
        inc.damage_overlay_status = overlay_status
        if not inc.alert_dispatched and inc.state == IncidentLifecycleState.ACCIDENT_CONFIRMED:
            inc.state = IncidentLifecycleState.VEHICLE_DAMAGE_TRACKING

    def mark_alert_queued(self, incident_id: str, snapshot_path: str | None = None) -> None:
        inc = self._active.get(incident_id) or next((h for h in self._history if h.incident_id == incident_id), None)
        if inc is None:
            return
        inc.snapshot_path = snapshot_path or inc.snapshot_path
        inc.alert_pending = True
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
