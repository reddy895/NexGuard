"""HTTP IPC client for communicating with Terminal 1 Node.js WhatsApp service."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from backend.schemas.incident import IncidentRecord

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DispatchOutcome:
    status: str  # sent | simulated | duplicate | failed | review_required
    detail: str = ""
    message_id: str | None = None
    ack: int | None = None
    target_recipient: str | None = None


class WhatsAppIpcClient:
    """Communicates over localhost HTTP with the authenticated Node.js WhatsApp service."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8001",
        api_key: str = "change-me-local-ipc-key",
        timeout_seconds: float = 10.0,
        retries: int = 3,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.retries = max(0, retries)
        self._session = session or requests.Session()

    def check_health(self) -> dict[str, Any]:
        """Query Terminal 1 /health endpoint without throwing on connection errors."""
        try:
            resp = self._session.get(f"{self.base_url}/health", timeout=min(self.timeout_seconds, 2.0))
            if resp.status_code == 200:
                return resp.json()
            return {"status": "error", "ready": False, "whatsapp_state": f"http_{resp.status_code}"}
        except Exception as exc:
            return {"status": "unreachable", "ready": False, "whatsapp_state": "disconnected", "error": str(exc)}

    def dispatch_incident(
        self,
        record: IncidentRecord,
        *,
        is_escalation: bool = False,
        previous_severity: str | None = None,
        dispatch_key: str | None = None,
        target: str | None = None,
    ) -> DispatchOutcome:
        """Send an incident + snapshot image to Node.js WhatsApp dispatcher with retries."""
        norm_sev = str(record.severity or "UNKNOWN").strip().upper()
        if norm_sev not in {"LOW", "MODERATE", "HIGH", "CRITICAL"}:
            return DispatchOutcome(
                status="review_required",
                detail=f"Severity {norm_sev} recorded for manual review without emergency dispatch.",
                target_recipient=None,
            )

        resolved_target = target or record.routed_recipient
        url = f"{self.base_url}/dispatch"
        headers = {"X-API-Key": self.api_key}
        track_str = ", ".join(f"{tid:02d}" for tid in record.involved_track_ids) if record.involved_track_ids else "N/A"
        form_data = {
            "incident_id": record.incident_id,
            "camera_id": record.camera_id,
            "camera_location": record.camera_location,
            "confidence": str(record.confidence),
            "damage_assessment": record.damage_assessment,
            "damage_confidence": str(record.damage_confidence),
            "severity": record.severity,
            "severity_level": str(record.severity_level),
            "severity_confidence": str(record.severity_confidence),
            "recommended_action": record.recommended_action,
            "vehicle_track_id": track_str,
            "timestamp": record.timestamp,
            "is_escalation": "true" if is_escalation else "false",
            "is_demo_scenario": "true" if record.is_demo_scenario else "false",
            "footage_type": record.footage_type,
        }
        if resolved_target:
            form_data["target"] = resolved_target
        if record.scenario_id:
            form_data["scenario_id"] = record.scenario_id
        if record.human_reviewed_label:
            form_data["human_reviewed_label"] = record.human_reviewed_label
        if record.ai_prediction_severity:
            form_data["ai_prediction_severity"] = record.ai_prediction_severity
        if record.prediction_agreement:
            form_data["prediction_agreement"] = record.prediction_agreement
        if record.source_license:
            form_data["source_license"] = record.source_license
        if previous_severity:
            form_data["previous_severity"] = previous_severity
        if dispatch_key:
            form_data["dispatch_key"] = dispatch_key

        snap_path = Path(record.snapshot_path)
        last_error = "Unknown dispatch failure"

        for attempt in range(self.retries + 1):
            try:
                if snap_path.exists() and snap_path.is_file():
                    with snap_path.open("rb") as img_fh:
                        resp = self._session.post(
                            url,
                            headers=headers,
                            data=form_data,
                            files={"image": (snap_path.name, img_fh, "image/jpeg")},
                            timeout=self.timeout_seconds,
                        )
                else:
                    resp = self._session.post(
                        url,
                        headers=headers,
                        json=form_data,
                        timeout=self.timeout_seconds,
                    )

                if resp.status_code == 200:
                    payload = resp.json()
                    status = str(payload.get("status", "sent"))
                    if status not in {"sent", "simulated", "duplicate", "review_required"}:
                        status = "sent"
                    ack = payload.get("ack")
                    delivery_confirmed = bool(payload.get("delivery_confirmed", ack is not None and int(ack) >= 1))
                    if status == "sent":
                        detail = (
                            f"Sent and acknowledged (msg_id={payload.get('message_id')}, ack={ack})"
                            if delivery_confirmed
                            else f"Submitted to WhatsApp Web (msg_id={payload.get('message_id')}, delivery_ack=pending)"
                        )
                    else:
                        detail = str(payload.get("reason", f"Status={status}"))
                    return DispatchOutcome(
                        status=status,
                        detail=detail,
                        message_id=payload.get("message_id"),
                        ack=ack,
                        target_recipient=payload.get("recipient") or resolved_target,
                    )

                try:
                    err_body = resp.json()
                    last_error = f"HTTP {resp.status_code}: {err_body.get('error', resp.text)}"
                except Exception:
                    last_error = f"HTTP {resp.status_code}: {resp.text}"

                # Do not retry permanent 4xx client/validation errors
                if 400 <= resp.status_code < 500:
                    break
            except Exception as exc:
                last_error = f"IPC connection error: {exc}"

            if attempt < self.retries:
                time.sleep(min(0.5 * (attempt + 1), 2.0))

        logger.error("WhatsApp dispatch failed for %s: %s", record.incident_id, last_error)
        return DispatchOutcome(status="failed", detail=last_error)

