"""Non-blocking bridge connecting InferenceEngine to IncidentStore and Terminal 1 WhatsApp IPC."""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ai_engine.config import Settings
from ai_engine.severity import severity_priority, severity_rank
from backend.schemas.incident import IncidentCreate, IncidentRecord
from backend.services.incident_store import IncidentStore
from backend.services.whatsapp_client import WhatsAppIpcClient

logger = logging.getLogger(__name__)


@dataclass(order=True)
class _QueuedDispatch:
    priority: int
    seq: int
    incident_id: str = field(compare=False)
    is_escalation: bool = field(default=False, compare=False)
    previous_severity: str | None = field(default=None, compare=False)
    target_severity: str | None = field(default=None, compare=False)
    dispatch_key: str | None = field(default=None, compare=False)
    ready_at: float = field(default=0.0, compare=False)


class AlertBridge:
    """Persists verified incidents and dispatches alerts asynchronously with bounded retries."""

    def __init__(
        self,
        settings: Settings,
        store: IncidentStore | None = None,
        client: WhatsAppIpcClient | None = None,
        max_retry_attempts: int = 8,
        live_session_only: bool = True,
        severity_settle_seconds: float = 2.0,
    ) -> None:
        self.settings = settings
        self.store = store or IncidentStore(
            incidents_dir=settings.incidents_dir,
            counter_path=settings.storage_dir / "incident_counter.json",
            cooldown_seconds=settings.alert_cooldown_seconds,
        )
        self.client = client or WhatsAppIpcClient(
            base_url=settings.whatsapp_ipc_url,
            api_key=settings.whatsapp_api_key,
            timeout_seconds=settings.dispatch_timeout_seconds,
            retries=settings.dispatch_retries,
        )
        self.max_retry_attempts = max(1, max_retry_attempts)
        self.live_session_only = live_session_only
        self.severity_settle_seconds = max(0.0, float(severity_settle_seconds))
        self._dispatch_queue: queue.PriorityQueue[_QueuedDispatch] = queue.PriorityQueue(maxsize=128)
        self._seq_counter = itertools.count()
        self._pending_escalations: dict[str, _QueuedDispatch] = {}
        self._settling_incidents: dict[str, _QueuedDispatch] = {}
        self._in_flight_incidents: set[str] = set()
        self._session_incident_ids: set[str] = set()
        self._draining = threading.Event()
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._last_health_at = 0.0
        self._cached_status = "TEST MODE" if settings.test_mode else "INITIALIZING"
        self.last_health_ok_at: str | None = None
        self.last_connection_error: str | None = None
        self._retry_backoff: dict[str, tuple[int, float]] = {}  # incident_id -> (attempts, next_mono)
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_loop, name="nexguard-alert-bridge", daemon=True)
        self._worker.start()

    def drain(self, timeout: float = 4.0) -> None:
        """Wait briefly for live-session queued or in-flight dispatches when connected."""
        if self._worker is None or not self._worker.is_alive():
            return
        self._draining.set()
        try:
            deadline = time.monotonic() + max(0.0, timeout)
            while time.monotonic() < deadline:
                with self._lock:
                    in_flight = bool(self._in_flight_incidents)
                    settling = bool(self._settling_incidents)
                if self._dispatch_queue.empty() and not settling and not in_flight:
                    break
                if not self.settings.test_mode and self.whatsapp_status_label() != "CONNECTED":
                    break
                time.sleep(0.05)
        finally:
            self._draining.clear()

    def reset_session_dedup(self) -> None:
        """Clear per-camera incident cooldown cache when switching to a separate scenario or video."""
        self.store.clear_cooldowns()

    def stop(self, drain_timeout: float = 4.0) -> None:
        self.drain(timeout=drain_timeout)
        self._stop.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)

    def whatsapp_status_label(self) -> str:
        """Return cached WhatsApp connection label without blocking the OpenCV render loop."""
        if self.settings.test_mode:
            return "TEST MODE"
        with self._lock:
            return self._cached_status

    def refresh_health_once(self) -> str:
        if self.settings.test_mode:
            return "TEST MODE"
        health = self.client.check_health()
        raw_state = str(health.get("whatsapp_state", "DISCONNECTED")).upper()
        ready = bool(health.get("ready", False))
        err = health.get("error") or health.get("last_error")

        if ready and raw_state in {"READY", "TEST_MODE"}:
            label = "CONNECTED"
            self.last_health_ok_at = datetime.now(timezone.utc).isoformat()
            self.last_connection_error = None
        elif raw_state == "AUTHENTICATED":
            # Authenticated session is saved, but client is not ready to send until READY event fires
            label = "AUTHENTICATED"
            self.last_health_ok_at = datetime.now(timezone.utc).isoformat()
            self.last_connection_error = None
        elif raw_state in {"QR_REQUIRED", "WAITING_QR"}:
            label = "QR_REQUIRED"
            self.last_health_ok_at = datetime.now(timezone.utc).isoformat()
        elif raw_state == "INITIALIZING":
            label = "INITIALIZING"
            self.last_health_ok_at = datetime.now(timezone.utc).isoformat()
        elif raw_state == "ERROR":
            label = "ERROR"
            self.last_connection_error = str(err or "WhatsApp client error")
        else:
            label = "DISCONNECTED"
            self.last_connection_error = str(err or "WhatsApp service unreachable or disconnected")

        with self._lock:
            prev = self._cached_status
            self._cached_status = label

        if label != prev:
            if label == "CONNECTED":
                logger.info("WhatsApp status changed: %s -> %s (last_ok=%s)", prev, label, self.last_health_ok_at)
                # Clear retry timers on reconnect so retained incidents dispatch promptly
                self._retry_backoff.clear()
            elif self.last_connection_error:
                logger.warning("WhatsApp status changed: %s -> %s (%s)", prev, label, self.last_connection_error)
            else:
                logger.info("WhatsApp status changed: %s -> %s", prev, label)
        return label

    def get_dispatch_status(self, incident_id: str) -> str | None:
        """Return persisted dispatch status for incident_id without blocking."""
        rec = self.store.get(incident_id)
        return rec.dispatch_status if rec is not None else None

    def routing_for_severity(self, severity: str | None) -> str | None:
        return self.settings.target_for_severity(severity)

    def submit_incident(self, payload: dict[str, Any]) -> IncidentRecord:
        """Persist incident immediately and queue priority async dispatch to WhatsApp IPC."""
        inc_in = IncidentCreate(**payload)
        routed_target = self.routing_for_severity(inc_in.severity)
        record, created = self.store.create_or_dedup(inc_in, initial_recipient=routed_target)
        with self._lock:
            self._session_incident_ids.add(record.incident_id)
        if created:
            if routed_target is None:
                recorded = self.store.record_dispatch_attempt(
                    record.incident_id,
                    status="review_required",
                    detail=f"Severity {record.severity} recorded for manual review without WhatsApp alert.",
                    severity=record.severity,
                    target_recipient=None,
                )
                return recorded or record
            item = _QueuedDispatch(
                priority=severity_priority(record.severity),
                seq=next(self._seq_counter),
                incident_id=record.incident_id,
                target_severity=record.severity,
                ready_at=time.monotonic() + self.severity_settle_seconds,
            )
            try:
                self._dispatch_queue.put_nowait(item)
            except queue.Full:
                logger.warning("Alert dispatch queue full; %s saved on disk for retry", record.incident_id)
        return record

    def submit_escalation(self, incident_id: str, payload: dict[str, Any]) -> IncidentRecord | None:
        """Persist severity escalation and queue exactly one high-priority escalation message per tier."""
        previous_severity = str(payload.get("previous_severity") or "MODERATE").upper()
        target_severity = str(payload.get("severity") or "CRITICAL").upper()
        new_target = self.routing_for_severity(target_severity)
        if new_target is None:
            return self.store.get(incident_id)
        dispatch_key = f"{incident_id}:ESCALATION:{target_severity}"

        rec = self.store.get(incident_id)
        if rec is None:
            return None
        with self._lock:
            self._session_incident_ids.add(incident_id)
        if target_severity in rec.dispatched_severities or dispatch_key in self._pending_escalations:
            return rec

        with self._lock:
            in_flight = incident_id in self._in_flight_incidents
        initial_already_sent = (
            rec.dispatch_status in {"sent", "simulated", "duplicate"}
            or bool(rec.dispatched_severities)
            or in_flight
        )
        updated = self.store.record_severity_escalation(
            incident_id,
            previous_severity=previous_severity,
            severity=target_severity,
            severity_level=int(payload.get("severity_level", 4)),
            severity_confidence=float(payload.get("severity_confidence", 0.0)),
            damage_assessment=str(payload.get("damage_assessment", rec.damage_assessment)),
            damage_confidence=float(payload.get("damage_confidence", rec.damage_confidence)),
            recommended_action=str(payload.get("recommended_action", rec.recommended_action)),
            snapshot_path=str(payload.get("snapshot_path")) if payload.get("snapshot_path") else None,
            target_recipient=new_target,
        )
        # If initial alert hasn't left yet, upgrading stored severity avoids sending two alerts at once.
        if not initial_already_sent:
            return updated or rec
        item = _QueuedDispatch(
            priority=max(0, severity_priority(target_severity) - 1),
            seq=next(self._seq_counter),
            incident_id=incident_id,
            is_escalation=True,
            previous_severity=previous_severity,
            target_severity=target_severity,
            dispatch_key=dispatch_key,
        )
        self._pending_escalations[dispatch_key] = item
        try:
            self._dispatch_queue.put_nowait(item)
        except queue.Full:
            logger.warning("Alert queue full for escalation %s", dispatch_key)
        return updated or rec

    def process_once(self, retry_pending: bool = True, ignore_backoff: bool = True) -> int:
        """Process queued incident dispatches (HIGH/CRITICAL first) and pending retries. Returns count handled."""
        handled = 0
        with self._lock:
            settled_pending = list(self._settling_incidents.values())
            self._settling_incidents.clear()
        for item in sorted(settled_pending):
            self._dispatch_item(item)
            handled += 1

        while not self._dispatch_queue.empty():
            try:
                item = self._dispatch_queue.get_nowait()
            except queue.Empty:
                break
            self._dispatch_item(item)
            handled += 1

        if retry_pending:
            now = time.monotonic()
            for dispatch_key, esc_item in list(self._pending_escalations.items()):
                if self._stop.is_set():
                    break
                if not ignore_backoff:
                    attempts, next_at = self._retry_backoff.get(dispatch_key, (0, 0.0))
                    if attempts >= self.max_retry_attempts or now < next_at:
                        continue
                self._dispatch_item(esc_item)
                handled += 1

            pending_recs = self._session_pending_records()
            for rec in pending_recs:
                if self._stop.is_set():
                    break
                if not ignore_backoff:
                    attempts, next_at = self._retry_backoff.get(rec.incident_id, (0, 0.0))
                    if attempts >= self.max_retry_attempts or now < next_at:
                        continue
                self._dispatch_id(rec.incident_id)
                handled += 1
        return handled

    def _dispatch_item(self, item: _QueuedDispatch) -> None:
        if item.is_escalation:
            record = self.store.get(item.incident_id)
            if record is None:
                self._pending_escalations.pop(item.dispatch_key or "", None)
                return
            if item.target_severity and (
                item.target_severity in record.dispatched_severities
                or severity_rank(item.target_severity) < severity_rank(record.severity)
            ):
                # Skip superseded or already-dispatched intermediate escalations
                self._pending_escalations.pop(item.dispatch_key or "", None)
                return
            target_sev = str(item.target_severity or record.severity).upper()
            resolved_target = self.routing_for_severity(target_sev)
            esc_snapshot = record.snapshot_path
            for esc_entry in reversed(record.escalation_history):
                if str(esc_entry.get("severity", "")).upper() == target_sev and esc_entry.get("snapshot_path"):
                    esc_snapshot = str(esc_entry["snapshot_path"])
                    break
            dispatch_record = record.model_copy(
                update={
                    "severity": target_sev,
                    "routed_recipient": resolved_target,
                    "snapshot_path": esc_snapshot,
                }
            )
            outcome = self.client.dispatch_incident(
                dispatch_record,
                is_escalation=True,
                previous_severity=item.previous_severity,
                dispatch_key=item.dispatch_key,
            )
            self.store.record_dispatch_attempt(
                item.incident_id,
                status=outcome.status,
                detail=outcome.detail,
                message_id=outcome.message_id,
                ack=outcome.ack,
                severity=item.target_severity,
                is_escalation=True,
                target_recipient=getattr(outcome, "target_recipient", None) or resolved_target,
            )
            key = item.dispatch_key or item.incident_id
            if outcome.status in {"sent", "simulated", "duplicate", "review_required"}:
                self._pending_escalations.pop(key, None)
                self._retry_backoff.pop(key, None)
            else:
                prev_attempts, _ = self._retry_backoff.get(key, (0, 0.0))
                attempts = prev_attempts + 1
                delay = min(30.0, float(self.settings.retry_interval_seconds) * (2 ** min(prev_attempts, 3)))
                self._retry_backoff[key] = (attempts, time.monotonic() + delay)
            logger.info(
                "Escalation dispatch for %s (%s -> %s, target=%s) -> status=%s (%s)",
                item.incident_id,
                item.previous_severity,
                item.target_severity,
                getattr(outcome, "target_recipient", None) or resolved_target,
                outcome.status,
                outcome.detail,
            )
            return
        self._dispatch_id(item.incident_id)

    def _dispatch_id(self, incident_id: str) -> None:
        record = self.store.get(incident_id)
        if record is None or record.dispatch_status in {"sent", "simulated", "duplicate", "review_required"}:
            self._retry_backoff.pop(incident_id, None)
            return
        resolved_target = self.routing_for_severity(record.severity)
        if resolved_target is None:
            self.store.record_dispatch_attempt(
                incident_id,
                status="review_required",
                detail=f"Severity {record.severity} recorded for manual review without WhatsApp alert.",
                severity=record.severity,
                target_recipient=None,
            )
            self._retry_backoff.pop(incident_id, None)
            return
        if record.routed_recipient != resolved_target:
            record = record.model_copy(update={"routed_recipient": resolved_target})
        with self._lock:
            self._in_flight_incidents.add(incident_id)
        try:
            outcome = self.client.dispatch_incident(record)
        finally:
            with self._lock:
                self._in_flight_incidents.discard(incident_id)
        self.store.record_dispatch_attempt(
            incident_id,
            status=outcome.status,
            detail=outcome.detail,
            message_id=outcome.message_id,
            ack=outcome.ack,
            severity=record.severity,
            target_recipient=getattr(outcome, "target_recipient", None) or resolved_target,
        )
        if outcome.status in {"sent", "simulated", "duplicate", "review_required"}:
            self._retry_backoff.pop(incident_id, None)
        else:
            prev_attempts, _ = self._retry_backoff.get(incident_id, (0, 0.0))
            attempts = prev_attempts + 1
            delay = min(30.0, float(self.settings.retry_interval_seconds) * (2 ** min(prev_attempts, 3)))
            self._retry_backoff[incident_id] = (attempts, time.monotonic() + delay)

        logger.info(
            "Dispatch attempt for incident=%s final_severity=%s selected_recipient=%s -> status=%s (%s)",
            incident_id,
            record.severity,
            getattr(outcome, "target_recipient", None) or resolved_target,
            outcome.status,
            outcome.detail,
        )

    def _session_pending_records(self) -> list[IncidentRecord]:
        with self._lock:
            allowed_ids = set(self._session_incident_ids)
            settling_ids = set(self._settling_incidents.keys())
        recs = [
            r
            for r in self.store.list_pending_or_failed()
            if (not self.live_session_only or r.incident_id in allowed_ids) and r.incident_id not in settling_ids
        ]
        return sorted(recs, key=lambda r: (severity_priority(r.severity), r.created_at))

    def _flush_ready_settling(self, force: bool = False) -> None:
        now = time.monotonic()
        ready_items: list[_QueuedDispatch] = []
        with self._lock:
            for inc_id, item in list(self._settling_incidents.items()):
                if force or now >= item.ready_at:
                    ready_items.append(self._settling_incidents.pop(inc_id))
        for item in sorted(ready_items):
            if self._stop.is_set():
                break
            self._dispatch_item(item)

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            if (now - self._last_health_at) >= 2.0:
                self.refresh_health_once()
                self._last_health_at = now

            try:
                item = self._dispatch_queue.get(timeout=0.25)
                if not item.is_escalation and not self._draining.is_set() and time.monotonic() < item.ready_at:
                    with self._lock:
                        self._settling_incidents[item.incident_id] = item
                else:
                    self._dispatch_item(item)
            except queue.Empty:
                pass

            self._flush_ready_settling(force=self._draining.is_set())

            now = time.monotonic()
            for dispatch_key, esc_item in list(self._pending_escalations.items()):
                if self._stop.is_set():
                    break
                attempts, next_at = self._retry_backoff.get(dispatch_key, (0, 0.0))
                if attempts < self.max_retry_attempts and now >= next_at:
                    self._dispatch_item(esc_item)

            pending_recs = self._session_pending_records()
            for rec in pending_recs:
                if self._stop.is_set():
                    break
                attempts, next_at = self._retry_backoff.get(rec.incident_id, (0, 0.0))
                if attempts < self.max_retry_attempts and now >= next_at:
                    self._dispatch_id(rec.incident_id)
