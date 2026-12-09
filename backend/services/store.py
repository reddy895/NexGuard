"""File-backed incident store with idempotent writes and dispatch state."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from backend.schemas.incident import DispatchState, IncidentPayload

_ID_RE = re.compile(r"^NG-\d{5,}$")
_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class StoreError(RuntimeError):
    pass


class IncidentStore:
    def __init__(self, root: str | Path = "storage/incidents", max_image_bytes: int = 5 * 1024 * 1024) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_image_bytes = int(max_image_bytes)
        self._lock = threading.RLock()

    def _directory(self, incident_id: str) -> Path:
        if not _ID_RE.match(incident_id):
            raise StoreError(f"invalid incident id {incident_id!r}")
        return self.root / incident_id

    def save(
        self,
        payload: IncidentPayload | dict[str, Any],
        image_bytes: bytes | None = None,
        initial_dispatch: DispatchState | None = None,
    ) -> dict[str, Any]:
        record = payload.model_dump() if isinstance(payload, IncidentPayload) else dict(payload)
        incident_id = record["incident_id"]
        directory = self._directory(incident_id)

        with self._lock:
            existing = self._load_directory(directory)
            if existing is not None:
                return {"duplicate": True, "incident": existing}

            if image_bytes is not None:
                if len(image_bytes) > self.max_image_bytes:
                    raise StoreError(
                        f"snapshot too large ({len(image_bytes)} bytes > {self.max_image_bytes})"
                    )
                if not image_bytes:
                    raise StoreError("empty snapshot")
                if not (image_bytes.startswith(_JPEG_MAGIC) or image_bytes.startswith(_PNG_MAGIC)):
                    raise StoreError("snapshot is not a JPEG or PNG image")

            try:
                directory.mkdir(parents=True, exist_ok=False)
                now = datetime.now(timezone.utc).isoformat()
                record["stored_at"] = now
                record["dispatch"] = (initial_dispatch or DispatchState()).model_dump()
                if image_bytes is not None:
                    extension = ".jpg" if image_bytes.startswith(_JPEG_MAGIC) else ".png"
                    snapshot = directory / f"snapshot{extension}"
                    _atomic_bytes(snapshot, image_bytes)
                    record["snapshot_path"] = str(snapshot)
                    record["snapshot_sha256"] = hashlib.sha256(image_bytes).hexdigest()
                    record["snapshot_bytes"] = len(image_bytes)
                _atomic_json(directory / "incident.json", record)
                return {"duplicate": False, "incident": record}
            except FileExistsError:
                existing = self._load_directory(directory)
                if existing is not None:
                    return {"duplicate": True, "incident": existing}
                raise StoreError(f"incident directory race for {incident_id}")
            except Exception as exc:
                raise StoreError(f"failed to store incident {incident_id}: {exc}") from exc

    def load(self, incident_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._load_directory(self._directory(incident_id))

    def list(self, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 500))
        records = []
        with self._lock:
            for directory in self.root.iterdir():
                if not directory.is_dir() or not _ID_RE.match(directory.name):
                    continue
                record = self._load_directory(directory)
                if record is None:
                    continue
                if status and record.get("dispatch", {}).get("status") != status:
                    continue
                records.append(record)
        records.sort(key=lambda r: r.get("stored_at", ""), reverse=True)
        return records[:limit]

    def update_dispatch(self, incident_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            directory = self._directory(incident_id)
            record = self._load_directory(directory)
            if record is None:
                raise StoreError(f"incident not found: {incident_id}")
            dispatch = dict(record.get("dispatch") or {})
            dispatch.update(fields)
            dispatch["updated_at"] = datetime.now(timezone.utc).isoformat()
            record["dispatch"] = dispatch
            _atomic_json(directory / "incident.json", record)
            return record

    def pending(self, max_attempts: int, statuses: Iterable[str] = ("pending", "failed")) -> list[dict[str, Any]]:
        statuses = set(statuses)
        pending = []
        for record in self.list(limit=500):
            dispatch = record.get("dispatch") or {}
            if dispatch.get("status") in statuses and int(dispatch.get("attempts", 0)) < max_attempts:
                pending.append(record)
        return pending

    def stats(self) -> dict[str, Any]:
        total = 0
        by_status: dict[str, int] = {}
        with self._lock:
            for directory in self.root.iterdir():
                if not directory.is_dir() or not _ID_RE.match(directory.name):
                    continue
                record = self._load_directory(directory)
                if record is None:
                    continue
                total += 1
                status = (record.get("dispatch") or {}).get("status", "unknown")
                by_status[status] = by_status.get(status, 0) + 1
        return {"total": total, "by_status": by_status, "root": str(self.root)}

    def _load_directory(self, directory: Path) -> dict[str, Any] | None:
        metadata = directory / "incident.json"
        if not metadata.exists():
            return None
        try:
            return json.loads(metadata.read_text(encoding="utf-8"))
        except Exception as exc:
            raise StoreError(f"corrupt incident metadata {metadata}: {exc}") from exc


def _atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _atomic_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
