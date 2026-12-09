"""Parse NexGuard CCTV frame filenames into source-video identities.

The Kaggle accident dataset stores frames named ``<source>_<frame>.jpg`` or
``<source> (<frame>).jpg`` (for example ``test10_57.jpg``). Grouping by source is
essential: frames from one video must never be spread across train/val/test, and
temporal models need frames in order within a source.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Iterator

ACCIDENT = "Accident"
NON_ACCIDENT = "Non Accident"
LABELS = {NON_ACCIDENT: 0, ACCIDENT: 1}

_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_PAREN_RE = re.compile(r"^(?P<source>.+?)\s*\((?P<frame>\d+)\)\s*$")
_UNDERSCORE_RE = re.compile(r"^(?P<source>.+?)_(?P<frame>\d+)\s*$")
_COPY_RE = re.compile(r"\s*-\s*copy(\s*\(\d+\))?$", re.IGNORECASE)


@dataclass(frozen=True)
class FrameIdentity:
    source: str
    frame_index: int | None
    usable_for_sequence: bool

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class FrameRecord:
    path: Path
    relative_path: str
    label: int
    label_name: str
    split_hint: str
    source: str
    frame_index: int | None
    usable_for_sequence: bool

    def as_dict(self) -> dict:
        return {
            "path": self.relative_path,
            "label": self.label,
            "label_name": self.label_name,
            "split_hint": self.split_hint,
            "source": self.source,
            "frame_index": self.frame_index,
            "usable_for_sequence": self.usable_for_sequence,
        }


def parse_frame_name(filename: str | Path) -> FrameIdentity:
    stem = Path(filename).stem.strip()
    stem = _COPY_RE.sub("", stem).strip()

    match = _PAREN_RE.match(stem) or _UNDERSCORE_RE.match(stem)
    if match:
        source = match.group("source").strip()
        if source:
            return FrameIdentity(source=source, frame_index=int(match.group("frame")), usable_for_sequence=True)

    if stem:
        return FrameIdentity(source=stem, frame_index=None, usable_for_sequence=False)
    return FrameIdentity(source="unknown", frame_index=None, usable_for_sequence=False)


def label_from_parent(parent_name: str) -> int | None:
    return LABELS.get(parent_name)


def iter_image_files(root: Path) -> Iterator[Path]:
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES:
            yield path


def scan_frames(
    raw_dir: str | Path,
    root_for_relative: str | Path | None = None,
) -> list[FrameRecord]:
    """Scan ``raw_dir/<split>/<label>/<image>`` into validated frame records."""
    raw = Path(raw_dir)
    relative_root = Path(root_for_relative) if root_for_relative else raw
    records: list[FrameRecord] = []

    for path in iter_image_files(raw):
        split_hint = path.parent.parent.name
        label_name = path.parent.name
        label = label_from_parent(label_name)
        if label is None:
            continue
        identity = parse_frame_name(path.name)
        try:
            relative = path.relative_to(relative_root).as_posix()
        except ValueError:
            relative = path.as_posix()
        records.append(
            FrameRecord(
                path=path,
                relative_path=relative,
                label=label,
                label_name=label_name,
                split_hint=split_hint,
                source=identity.source,
                frame_index=identity.frame_index,
                usable_for_sequence=identity.usable_for_sequence,
            )
        )
    return records


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def group_by_source(records: Iterable[FrameRecord]) -> dict[str, list[FrameRecord]]:
    grouped: dict[str, list[FrameRecord]] = {}
    for record in records:
        grouped.setdefault(record.source, []).append(record)
    return grouped
