"""HTTP client used by the AI engine to submit verified incidents.

Delivery failures never raise into the inference loop: the result is returned and
logged so the camera/tracker/model pipeline keeps running.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import requests

from ai_engine.incident import Incident

logger = logging.getLogger(__name__)


class BackendClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        api_key: str = "",
        timeout: float = 10.0,
        retries: int = 3,
        retry_backoff: float = 0.75,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = float(timeout)
        self.retries = max(0, int(retries))
        self.retry_backoff = float(retry_backoff)
        self.session = session or requests.Session()
        self.session.headers.update({"X-API-Key": self.api_key})

    def submit_incident(self, incident: Incident, snapshot_path: str | Path | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/api/v1/incidents"
        payload = incident.to_json()
        attempt = 0
        last_error: str | None = None
        last_status: int | None = None

        for attempt in range(1, self.retries + 2):
            file_handle = None
            files = None
            try:
                if snapshot_path:
                    snapshot = Path(snapshot_path)
                    if snapshot.exists():
                        file_handle = snapshot.open("rb")
                        files = {"snapshot": (snapshot.name, file_handle, "image/jpeg")}
                    else:
                        logger.warning("snapshot missing before dispatch: %s", snapshot)
                response = self.session.post(
                    url,
                    data={"payload": payload},
                    files=files,
                    timeout=self.timeout,
                )
                last_status = response.status_code
                if response.status_code < 300:
                    return {
                        "ok": True,
                        "status_code": response.status_code,
                        "attempts": attempt,
                        "body": _safe_json(response),
                        "duplicate": response.status_code == 200 and bool(_safe_json(response).get("duplicate")),
                    }
                if response.status_code in {400, 401, 403, 404, 409, 422}:
                    return {
                        "ok": False,
                        "status_code": response.status_code,
                        "attempts": attempt,
                        "body": _safe_json(response),
                        "error": f"client error {response.status_code}",
                        "duplicate": response.status_code == 409,
                    }
                last_error = f"server error {response.status_code}"
            except requests.RequestException as exc:
                last_error = str(exc)
            finally:
                if file_handle is not None:
                    file_handle.close()

            if attempt <= self.retries:
                time.sleep(self.retry_backoff * attempt)

        logger.error("incident %s dispatch failed after %s attempts: %s", incident.incident_id, attempt, last_error)
        return {
            "ok": False,
            "status_code": last_status,
            "attempts": attempt,
            "error": last_error,
            "duplicate": False,
        }

    def health(self) -> dict[str, Any]:
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=self.timeout)
            return {"ok": response.status_code < 300, "status_code": response.status_code, "body": _safe_json(response)}
        except requests.RequestException as exc:
            return {"ok": False, "status_code": None, "error": str(exc)}

    def close(self) -> None:
        self.session.close()


def _safe_json(response) -> dict:
    try:
        return response.json()
    except Exception:
        return {"text": response.text[:500]}
