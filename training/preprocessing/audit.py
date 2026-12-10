"""Dataset auditing, source-video filename parsing, and SHA-256 duplicate detection."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
LABEL_MAP = {"non accident": 0, "non_accident": 0, "normal": 0, "accident": 1}

_UNDERSCORE_RE = re.compile(r"^(.+?)_(\d+)$")
_PAREN_RE = re.compile(r"^(.+?)\s*\((\d+)\)$")


@dataclass(frozen=True)
class RawFrameItem:
    rel_path: str
    abs_path: str
    source_id: str
    frame_index: int | None
    label: int
    label_name: str
    orig_split: str
    sha256: str


def parse_source_and_frame(stem: str) -> tuple[str, int | None]:
    """Extract canonical source video identifier and frame index from image stem."""
    cleaned = stem.strip()
    m1 = _UNDERSCORE_RE.match(cleaned)
    if m1:
        return m1.group(1).strip(), int(m1.group(2))
    m2 = _PAREN_RE.match(cleaned)
    if m2:
        return m2.group(1).strip(), int(m2.group(2))
    return cleaned, None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_raw_dataset(raw_dir: str | Path) -> list[RawFrameItem]:
    """Scan data/raw/{train,val,test}/{Accident,Non Accident}/*.jpg into RawFrameItem records."""
    root = Path(raw_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {root}")

    items: list[RawFrameItem] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = path.relative_to(root)
        parts = rel.parts
        orig_split = parts[0] if len(parts) >= 3 else "unknown"
        class_dir = parts[-2] if len(parts) >= 2 else ""
        label_key = class_dir.strip().lower().replace("-", " ")
        if label_key not in LABEL_MAP:
            continue
        label = LABEL_MAP[label_key]
        source_id, frame_idx = parse_source_and_frame(path.stem)
        items.append(
            RawFrameItem(
                rel_path=str(rel),
                abs_path=str(path),
                source_id=source_id,
                frame_index=frame_idx,
                label=label,
                label_name="Accident" if label == 1 else "Non Accident",
                orig_split=orig_split,
                sha256=sha256_file(path),
            )
        )
    return items


def audit_and_deduplicate(items: list[RawFrameItem]) -> tuple[list[RawFrameItem], dict[str, Any]]:
    """Remove exact duplicates and exclude SHA-256 hashes with conflicting labels."""
    by_hash: dict[str, list[RawFrameItem]] = defaultdict(list)
    for item in items:
        by_hash[item.sha256].append(item)

    clean: list[RawFrameItem] = []
    conflicting_hashes: dict[str, list[str]] = {}
    duplicate_groups: dict[str, list[str]] = {}
    dropped_duplicates = 0
    dropped_conflicts = 0

    for digest in sorted(by_hash):
        group = by_hash[digest]
        labels = {item.label for item in group}
        if len(labels) > 1:
            conflicting_hashes[digest] = [g.rel_path for g in group]
            dropped_conflicts += len(group)
            continue
        if len(group) > 1:
            duplicate_groups[digest] = [g.rel_path for g in group]
            dropped_duplicates += len(group) - 1
        # Keep deterministic first entry (prefer parsed frame_index if available)
        ordered = sorted(group, key=lambda x: (x.frame_index is None, x.rel_path))
        clean.append(ordered[0])

    # Sort clean deterministically by source_id, frame_index, rel_path
    clean.sort(key=lambda x: (x.source_id, x.frame_index if x.frame_index is not None else 10**9, x.rel_path))

    source_splits: dict[str, set[str]] = defaultdict(set)
    for item in items:
        source_splits[item.source_id].add(item.orig_split)
    upstream_leaked_sources = sorted(src for src, splits in source_splits.items() if len(splits) > 1)

    report: dict[str, Any] = {
        "raw_frames": len(items),
        "clean_frames": len(clean),
        "dropped_exact_duplicates": dropped_duplicates,
        "dropped_label_conflicts": dropped_conflicts,
        "unique_sources_clean": len({i.source_id for i in clean}),
        "class_counts_clean": dict(Counter(i.label_name for i in clean)),
        "upstream_leaked_sources_count": len(upstream_leaked_sources),
        "upstream_leaked_sources": upstream_leaked_sources,
        "conflicting_hashes": conflicting_hashes,
        "duplicate_groups": duplicate_groups,
    }
    return clean, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit raw CCTV frames for duplicates and leakage")
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default=None, help="Optional JSON audit report output path")
    args = parser.parse_args(argv)

    items = scan_raw_dataset(args.raw)
    _, report = audit_and_deduplicate(items)
    summary = {k: v for k, v in report.items() if k not in {"conflicting_hashes", "duplicate_groups"}}
    print(json.dumps(summary, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
