"""Dispatch confirmed incidents to the independent WhatsApp service.

The backend is the only process that talks to WhatsApp. In dry-run mode no
network call is made at all. Failures are recorded and retried by a background
worker; they never propagate to the AI engine.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

import requests

from backend.settings import BackendSettings
from backend.services.store import IncidentStore

logger = logging.getLogger(__name__)


class WhatsAppDispatcher:
    def __init__(
        self,
        settings: BackendSettings,
        store: IncidentStore,
        session: requests.Session | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.session = session or requests.Session()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def dispatch(self, incident_id: str) -> dict[str, Any]:
        record = self.store.load(incident_id)
        if record is None:
            raise ValueError(f"incident not found: {incident_id}")
        dispatch = record.get("dispatch") or {}
        if dispatch.get("status") in {"sent", "delivered", "accepted"}:
            return {"ok": True, "status": dispatch.get("status"), "skipped": True, "incident_id": incident_id}
        if self.settings.dry_run:
            self.store.update_dispatch(incident_id, status="dry_run", last_error=None)
            return {"ok": True, "status": "dry_run", "skipped": True, "incident_id": incident_id}
        if not self.settings.whatsapp_enabled:
            self.store.update_dispatch(incident_id, status="disabled", last_error="WHATSAPP_ENABLED is false")
            return {"ok": False, "status": "disabled", "incident_id": incident_id}

        attempts = int(dispatch.get("attempts", 0)) + 1
        url = f"{self.settings.whatsapp_url}/dispatch"
        file_handle = None
        try:
            payload = {
                key: record.get(key)
                for key in (
                    "incident_id",
                    "camera_id",
                    "location",
                    "classification",
                    "confidence",
                    "timestamp",
                    "notes",
                )
            }
            files = None
            snapshot = record.get("snapshot_path")
            if snapshot and Path(snapshot).exists():
                file_handle = Path(snapshot).open("rb")
                files = {"snapshot": (Path(snapshot).name, file_handle, "image/jpeg")}
            response = self.session.post(
                url,
                data={"payload": json.dumps(payload)},
                files=files,
                headers={"X-API-Key": self.settings.whatsapp_api_key},
                timeout=self.settings.dispatch_timeout,
            )
            body = _safe_json(response)
            if response.status_code < 300 and body.get("ok"):
                status = "delivered" if body.get("delivered") is True else body.get("status", "accepted")
                if status not in {"accepted", "sent", "delivered"}:
                    status = "accepted"
                self.store.update_dispatch(
                    incident_id,
                    status=status,
                    attempts=attempts,
                    last_error=None,
                    message_id=body.get("message_id"),
                    ack=body.get("ack"),
                )
                return {
                    "ok": True,
                    "status": status,
                    "incident_id": incident_id,
                    "message_id": body.get("message_id"),
                    "ack": body.get("ack"),
                }
            error = body.get("error") or f"whatsapp service returned {response.status_code}"
            self.store.update_dispatch(
                incident_id,
                status="failed",
                attempts=attempts,
                last_error=str(error)[:500],
            )
            return {"ok": False, "status": "failed", "incident_id": incident_id, "error": error}
        except requests.RequestException as exc:
            self.store.update_dispatch(
                incident_id,
                status="failed",
                attempts=attempts,
                last_error=str(exc)[:500],
            )
            return {"ok": False, "status": "failed", "incident_id": incident_id, "error": str(exc)}
        finally:
            if file_handle is not None:
                file_handle.close()

    def dispatch_pending(self) -> list[dict[str, Any]]:
        results = []
        for record in self.store.pending(max_attempts=self.settings.dispatch_retries):
            results.append(self.dispatch(record["incident_id"]))
        return results

    def health(self) -> dict[str, Any]:
        try:
            response = self.session.get(f"{self.settings.whatsapp_url}/health", timeout=2.0)
            body = _safe_json(response)
            return {"ok": response.status_code < 300 and bool(body.get("ready", body.get("ok"))), "body": body}
        except requests.RequestException as exc:
            return {"ok": False, "error": str(exc)}

    def start_worker(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._worker_loop, name="dispatch-worker", daemon=True)
        self._thread.start()

    def stop_worker(self) -> None:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _worker_loop(self) -> None:
        while not self._stop.is_set():
            try:
                results = self.dispatch_pending()
                if results:
                    logger.info("dispatch worker processed %s incident(s)", len(results))
            except Exception as exc:
                logger.error("dispatch worker error: %s", exc)
            self._stop.wait(max(1.0, self.settings.dispatch_retry_seconds))

    def status(self) -> dict[str, Any]:
        stats = self.store.stats()
        return {
            "dry_run": self.settings.dry_run,
            "whatsapp_enabled": self.settings.whatsapp_enabled,
            "whatsapp_url": self.settings.whatsapp_url,
            "incident_store": stats,
            "worker_running": bool(self._thread and self._thread.is_alive()),
        }


def _safe_json(response) -> dict:
    try:
        return response.json()
    except Exception:
        return {"text": getattr(response, "text", "")[:500]}
