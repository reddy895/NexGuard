"""Non-blocking bridge connecting InferenceEngine to IncidentStore and Terminal 1 WhatsApp IPC."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Any

from ai_engine.config import Settings
from backend.schemas.incident import IncidentCreate, IncidentRecord
from backend.services.incident_store import IncidentStore
from backend.services.whatsapp_client import WhatsAppIpcClient

logger = logging.getLogger(__name__)


class AlertBridge:
    """Persists verified incidents and dispatches alerts asynchronously without stalling video."""

    def __init__(
        self,
        settings: Settings,
        store: IncidentStore | None = None,
        client: WhatsAppIpcClient | None = None,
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
        self._dispatch_queue: queue.Queue[str] = queue.Queue(maxsize=128)
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._last_health_at = 0.0
        self._cached_status = "TEST MODE" if settings.test_mode else "CONNECTING..."
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_loop, name="nexguard-alert-bridge", daemon=True)
        self._worker.start()

    def stop(self) -> None:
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
        state = str(health.get("whatsapp_state", "disconnected")).lower()
        ready = bool(health.get("ready", False))
        if ready:
            label = "CONNECTED"
        elif state == "waiting_qr":
            label = "WAITING QR"
        elif state in {"initializing", "authenticated"}:
            label = state.upper()
        else:
            label = "DISCONNECTED"
        with self._lock:
            self._cached_status = label
        return label

    def get_dispatch_status(self, incident_id: str) -> str | None:
        """Return persisted dispatch status for incident_id without blocking."""
        rec = self.store.get(incident_id)
        return rec.dispatch_status if rec is not None else None

    def submit_incident(self, payload: dict[str, Any]) -> IncidentRecord:
        """Persist incident immediately and queue async dispatch to WhatsApp IPC."""
        inc_in = IncidentCreate(**payload)
        record, created = self.store.create_or_dedup(inc_in)
        if created:
            try:
                self._dispatch_queue.put_nowait(record.incident_id)
            except queue.Full:
                logger.warning("Alert dispatch queue full; %s saved on disk for retry", record.incident_id)
        return record

    def process_once(self, retry_pending: bool = True) -> int:
        """Process queued incident dispatches (and optional pending retries). Returns count handled."""
        handled = 0
        while not self._dispatch_queue.empty():
            try:
                inc_id = self._dispatch_queue.get_nowait()
            except queue.Empty:
                break
            self._dispatch_id(inc_id)
            handled += 1

        if retry_pending:
            for rec in self.store.list_pending_or_failed():
                if self._stop.is_set():
                    break
                self._dispatch_id(rec.incident_id)
                handled += 1
        return handled

    def _dispatch_id(self, incident_id: str) -> None:
        record = self.store.get(incident_id)
        if record is None or record.dispatch_status in {"sent", "simulated", "duplicate"}:
            return
        outcome = self.client.dispatch_incident(record)
        self.store.record_dispatch_attempt(
            incident_id,
            status=outcome.status,
            detail=outcome.detail,
            message_id=outcome.message_id,
            ack=outcome.ack,
        )
        logger.info(
            "Dispatch attempt for %s -> status=%s (%s)",
            incident_id,
            outcome.status,
            outcome.detail,
        )

    def _run_loop(self) -> None:
        last_retry = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            if (now - self._last_health_at) >= 3.0:
                self.refresh_health_once()
                self._last_health_at = now

            try:
                inc_id = self._dispatch_queue.get(timeout=0.4)
                self._dispatch_id(inc_id)
            except queue.Empty:
                pass

            if (now - last_retry) >= max(2.0, self.settings.retry_interval_seconds):
                last_retry = now
                for rec in self.store.list_pending_or_failed():
                    if self._stop.is_set():
                        break
                    self._dispatch_id(rec.incident_id)

