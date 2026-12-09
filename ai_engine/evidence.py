"""Accident evidence capture: snapshot, supporting frames and metadata."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .incident import Incident


class EvidenceError(RuntimeError):
    pass


class EvidenceWriter:
    def __init__(self, evidence_dir: str | Path = "storage/incidents", max_supporting_frames: int = 4) -> None:
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.max_supporting_frames = int(max_supporting_frames)

    def write(
        self,
        incident: Incident,
        frame_bgr: np.ndarray,
        supporting_frames: Sequence[np.ndarray] | None = None,
    ) -> dict:
        if frame_bgr is None or frame_bgr.size == 0:
            raise EvidenceError("cannot save an empty snapshot frame")
        directory = self.evidence_dir / incident.incident_id
        try:
            directory.mkdir(parents=True, exist_ok=True)
            snapshot = directory / "snapshot.jpg"
            _write_jpeg(snapshot, frame_bgr)

            saved_frames = []
            if supporting_frames:
                frames_dir = directory / "frames"
                frames_dir.mkdir(exist_ok=True)
                for index, frame in enumerate(list(supporting_frames)[-self.max_supporting_frames :]):
                    if frame is None or frame.size == 0:
                        continue
                    frame_path = frames_dir / f"frame_{index:02d}.jpg"
                    _write_jpeg(frame_path, frame)
                    saved_frames.append(str(frame_path))

            payload = incident.as_dict()
            payload["snapshot_path"] = str(snapshot)
            payload["snapshot_sha256"] = _sha256(snapshot)
            payload["supporting_frames"] = saved_frames
            payload["archived_at"] = datetime.now(timezone.utc).isoformat()
            metadata = directory / "incident.json"
            _atomic_write(metadata, json.dumps(payload, indent=2) + "\n")
            return {
                "incident_dir": str(directory),
                "snapshot_path": str(snapshot),
                "metadata_path": str(metadata),
                "supporting_frames": saved_frames,
                "snapshot_sha256": payload["snapshot_sha256"],
            }
        except EvidenceError:
            raise
        except Exception as exc:
            raise EvidenceError(f"failed to write evidence for {incident.incident_id}: {exc}") from exc

    def cleanup(self, retention_days: int = 30, now: datetime | None = None) -> list[str]:
        if retention_days < 0:
            raise ValueError("retention_days cannot be negative")
        now = now or datetime.now(timezone.utc)
        removed = []
        for directory in self.evidence_dir.iterdir():
            if not directory.is_dir():
                continue
            modified = datetime.fromtimestamp(directory.stat().st_mtime, tz=timezone.utc)
            if (now - modified).days >= retention_days:
                shutil.rmtree(directory)
                removed.append(directory.name)
        return removed


def _write_jpeg(path: Path, frame: np.ndarray) -> None:
    success, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not success:
        raise EvidenceError(f"JPEG encoding failed for {path}")
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(buffer.tobytes())
    temporary.replace(path)


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
