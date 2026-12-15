"""Persistent JSON incident store with atomic NG-xxxxx IDs and cooldown dedup."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from backend.schemas.incident import DispatchAttempt, IncidentCreate, IncidentRecord

_SEVERITY_ORDER = {
    "UNKNOWN": 0,
    "SUSPECTED": 0,
    "LOW": 1,
    "MODERATE": 2,
    "HIGH": 3,
    "CRITICAL": 4,
}


class IncidentStore:
    """Thread-safe file-backed incident repository under storage/incidents/."""

    def __init__(
        self,
        incidents_dir: str | Path = "storage/incidents",
        counter_path: str | Path = "storage/incident_counter.json",
        cooldown_seconds: float = 60.0,
    ) -> None:
        self.incidents_dir = Path(incidents_dir)
        self.counter_path = Path(counter_path)
        self.cooldown_seconds = cooldown_seconds
        self.incidents_dir.mkdir(parents=True, exist_ok=True)
        self.counter_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # camera_id -> list of (timestamp, set_of_track_ids, incident_id)
        self._recent_by_camera: dict[str, list[tuple[float, set[int], str]]] = {}

    def _next_incident_id(self) -> str:
        current = 0
        if self.counter_path.exists():
            try:
                data = json.loads(self.counter_path.read_text(encoding="utf-8"))
                current = int(data.get("last_id", 0))
            except Exception:
                current = 0
        nxt = current + 1
        tmp = self.counter_path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"last_id": nxt}), encoding="utf-8")
        tmp.replace(self.counter_path)
        return f"NG-{nxt:05d}"

    def _write_record(self, record: IncidentRecord) -> None:
        target = self.incidents_dir / f"{record.incident_id}.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(target)

    def create_or_dedup(
        self,
        payload: IncidentCreate,
        now: float | None = None,
        initial_recipient: str | None = None,
    ) -> tuple[IncidentRecord, bool]:
        """Persist a new incident or return existing matching record if inside cooldown."""
        ts = time.monotonic() if now is None else now
        req_tracks = set(payload.involved_track_ids)
        with self._lock:
            recent = [
                entry
                for entry in self._recent_by_camera.get(payload.camera_id, [])
                if (ts - entry[0]) < self.cooldown_seconds
            ]
            self._recent_by_camera[payload.camera_id] = recent
            for _, prev_tracks, prev_id in recent:
                same_tracks = (not req_tracks and not prev_tracks) or bool(req_tracks & prev_tracks)
                if same_tracks:
                    existing = self.get(prev_id)
                    if existing is not None:
                        if payload.scenario_id and existing.scenario_id != payload.scenario_id:
                            continue
                        return existing, False

            inc_id = self._next_incident_id()
            record = IncidentRecord(
                **payload.model_dump(),
                incident_id=inc_id,
                created_at=datetime.now(timezone.utc).isoformat(),
                dispatch_status="pending",
                routed_recipient=initial_recipient,
                dispatch_attempts=[],
            )
            self._write_record(record)
            recent.append((ts, req_tracks, inc_id))
            self._recent_by_camera[payload.camera_id] = recent
            return record, True

    def record_dispatch_attempt(
        self,
        incident_id: str,
        status: str,
        detail: str = "",
        message_id: str | None = None,
        ack: int | None = None,
        severity: str | None = None,
        is_escalation: bool = False,
        target_recipient: str | None = None,
    ) -> IncidentRecord | None:
        with self._lock:
            record = self.get(incident_id)
            if record is None:
                return None
            eff_sev = severity or record.severity
            eff_recipient = target_recipient if target_recipient is not None else record.routed_recipient
            now_iso = datetime.now(timezone.utc).isoformat()
            attempt = DispatchAttempt(
                attempted_at=now_iso,
                status=status,  # type: ignore[arg-type]
                detail=detail,
                message_id=message_id,
                ack=ack,
                severity=eff_sev,
                target_recipient=eff_recipient,
                is_escalation=is_escalation,
            )
            attempts = list(record.dispatch_attempts) + [attempt]
            disp_sevs = list(record.dispatched_severities)
            if status in {"sent", "simulated", "duplicate"} and eff_sev not in disp_sevs:
                disp_sevs.append(eff_sev)
            rec_history = list(record.recipient_history)
            rec_history.append(
                {
                    "severity": eff_sev,
                    "recipient": eff_recipient,
                    "status": status,
                    "is_escalation": is_escalation,
                    "message_id": message_id,
                    "attempted_at": now_iso,
                }
            )
            already_escalated_higher = _SEVERITY_ORDER.get(record.severity, 0) > _SEVERITY_ORDER.get(eff_sev, 0)
            next_recipient = (
                record.routed_recipient
                if already_escalated_higher
                else (eff_recipient if status != "review_required" else None)
            )
            next_status = (
                record.dispatch_status
                if already_escalated_higher
                else (status if not is_escalation else (record.dispatch_status if status == "failed" else status))
            )
            updated = record.model_copy(
                update={
                    "dispatch_status": next_status,
                    "routed_recipient": next_recipient,
                    "dispatch_attempts": attempts,
                    "dispatched_severities": disp_sevs,
                    "recipient_history": rec_history,
                }
            )
            self._write_record(updated)
            return updated

    def record_severity_escalation(
        self,
        incident_id: str,
        *,
        previous_severity: str,
        severity: str,
        severity_level: int,
        severity_confidence: float,
        damage_assessment: str,
        damage_confidence: float,
        recommended_action: str,
        snapshot_path: str | None = None,
        target_recipient: str | None = None,
    ) -> IncidentRecord | None:
        with self._lock:
            record = self.get(incident_id)
            if record is None:
                return None
            esc_list = list(record.escalation_history)
            esc_list.append(
                {
                    "previous_severity": previous_severity,
                    "severity": severity,
                    "severity_level": severity_level,
                    "severity_confidence": severity_confidence,
                    "damage_assessment": damage_assessment,
                    "damage_confidence": damage_confidence,
                    "recommended_action": recommended_action,
                    "target_recipient": target_recipient,
                    "snapshot_path": snapshot_path or record.snapshot_path,
                    "escalated_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            updated = record.model_copy(
                update={
                    "severity": severity,
                    "severity_level": severity_level,
                    "severity_confidence": severity_confidence,
                    "damage_assessment": damage_assessment,
                    "damage_confidence": damage_confidence,
                    "recommended_action": recommended_action,
                    "routed_recipient": target_recipient or record.routed_recipient,
                    "snapshot_path": snapshot_path or record.snapshot_path,
                    "escalation_history": esc_list,
                }
            )
            self._write_record(updated)
            return updated

    def get(self, incident_id: str) -> IncidentRecord | None:
        path = self.incidents_dir / f"{incident_id}.json"
        if not path.exists():
            return None
        return IncidentRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def list_all(self) -> list[IncidentRecord]:
        records: list[IncidentRecord] = []
        for path in sorted(self.incidents_dir.glob("NG-*.json")):
            try:
                records.append(IncidentRecord.model_validate_json(path.read_text(encoding="utf-8")))
            except Exception:
                continue
        return records

    def list_pending_or_failed(self) -> list[IncidentRecord]:
        return [r for r in self.list_all() if r.dispatch_status in {"pending", "failed"}]

    def clear_cooldowns(self, camera_id: str | None = None) -> None:
        """Reset in-memory cooldown cache when switching between isolated demo scenarios or sources."""
        with self._lock:
            if camera_id is None:
                self._recent_by_camera.clear()
            else:
                self._recent_by_camera.pop(camera_id, None)

