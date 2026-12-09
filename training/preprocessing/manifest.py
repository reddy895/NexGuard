"""Write and load reproducible split manifests.

Manifests contain file paths and labels only. Images stay local and are never
committed. A deterministic fingerprint lets later runs detect a changed dataset.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

from .source_parser import FrameRecord
from .split import SplitResult, assign_records, split_summary

MANIFEST_VERSION = 1


def _fingerprint(assignment: dict[str, list[FrameRecord]]) -> str:
    digest = hashlib.sha256()
    for split_name in ("train", "val", "test"):
        digest.update(split_name.encode())
        for record in assignment.get(split_name, []):
            digest.update(f"|{record.relative_path}|{record.label}|{record.source}|".encode())
    return digest.hexdigest()


def build_manifest(
    records: Iterable[FrameRecord],
    split: SplitResult,
    *,
    seed: int = 42,
    dataset_name: str = "CCTV-Accident-Detection",
    dataset_source: str = "https://www.kaggle.com/datasets/ckay16/accident-detection-from-cctv-footage",
    licence: str = "Database: Open Database, Contents: (c) Original Authors",
) -> dict:
    records = list(records)
    assignment = assign_records(records, split)
    return {
        "manifest_version": MANIFEST_VERSION,
        "dataset_name": dataset_name,
        "dataset_source": dataset_source,
        "licence": licence,
        "seed": seed,
        "splitting": "source-grouped, frame-level labels",
        "total_frames": len(records),
        "fingerprint": _fingerprint(assignment),
        "splits": split_summary(assignment),
        "records": {
            split_name: [record.as_dict() for record in assignment[split_name]]
            for split_name in ("train", "val", "test")
        },
    }


def write_manifest(manifest: dict, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return destination


def load_manifest(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_manifest(manifest: dict, data_root: str | Path) -> list[str]:
    """Return human-readable problems; empty list means the manifest is usable."""
    problems: list[str] = []
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        problems.append("unsupported manifest version")
    seen_sources: dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for record in manifest.get("records", {}).get(split_name, []):
            source = record["source"]
            previous = seen_sources.setdefault(source, split_name)
            if previous != split_name:
                problems.append(f"source {source!r} leaks across {previous} and {split_name}")
            image = Path(data_root) / record["path"]
            if not image.exists():
                problems.append(f"missing image: {image}")
    return problems
