"""Incident records and collision-free local incident identifiers."""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

INCIDENT_SCHEMA_VERSION = 1
ID_PATTERN = re.compile(r"^NG-\d{5,}$")


@dataclass
class Incident:
    incident_id: str
    camera_id: str
    location: str
    classification: str
    confidence: float
    timestamp: str
    source: str
    spatial_score: float
    temporal_score: float | None
    kinematic_score: float
    motion_state: str
    snapshot_path: str | None = None
    notes: str = ""
    detections: list[dict[str, Any]] = field(default_factory=list)
    schema_version: int = INCIDENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not ID_PATTERN.match(self.incident_id):
            raise ValueError(f"invalid incident id {self.incident_id!r}; expected NG-XXXXX")
        if not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("confidence must be between 0 and 1")
        if not self.camera_id:
            raise ValueError("camera_id is required")
        if self.classification not in {"accident", "possible_accident"}:
            raise ValueError(f"unsupported classification {self.classification!r}")

    def as_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.as_dict())


class IncidentIdGenerator:
    def __init__(self, state_file: str | Path = "storage/incident_counter.json", prefix: str = "NG") -> None:
        self.state_file = Path(state_file)
        self.prefix = prefix
        self._lock = threading.Lock()
        self._counter = self._load()

    def _load(self) -> int:
        if not self.state_file.exists():
            return 0
        try:
            payload = json.loads(self.state_file.read_text(encoding="utf-8"))
            counter = int(payload.get("counter", 0))
            if counter < 0:
                raise ValueError("negative counter")
            return counter
        except Exception as exc:
            raise RuntimeError(
                f"incident counter file {self.state_file} is corrupt: {exc}. "
                "Fix or remove it before starting the engine."
            ) from exc

    def _persist(self, counter: int) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_file.with_suffix(".tmp")
        temporary.write_text(json.dumps({"counter": counter}) + "\n", encoding="utf-8")
        os.replace(temporary, self.state_file)

    def next_id(self) -> str:
        with self._lock:
            self._counter += 1
            self._persist(self._counter)
            return f"{self.prefix}-{self._counter:05d}"

    @property
    def current(self) -> int:
        return self._counter


def build_incident(
    incident_id: str,
    camera_id: str,
    location: str,
    confidence: float,
    spatial_score: float,
    temporal_score: float | None,
    kinematic_score: float,
    motion_state: str,
    source: str = "ai_engine",
    classification: str = "accident",
    snapshot_path: str | None = None,
    detections: list[dict] | None = None,
    timestamp: str | None = None,
    notes: str = "",
) -> Incident:
    return Incident(
        incident_id=incident_id,
        camera_id=camera_id,
        location=location,
        classification=classification,
        confidence=float(confidence),
        timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
        source=source,
        spatial_score=float(spatial_score),
        temporal_score=None if temporal_score is None else float(temporal_score),
        kinematic_score=float(kinematic_score),
        motion_state=motion_state,
        snapshot_path=snapshot_path,
        notes=notes,
        detections=detections or [],
    )
