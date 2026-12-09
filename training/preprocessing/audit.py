"""Audit raw CCTV frames before any split is created.

Checks for duplicate content, contradictory labels, unusable filenames and
source videos that straddle the original author split (a common leakage source).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from .source_parser import FrameRecord, scan_frames, sha256_file


def audit_dataset(records: Iterable[FrameRecord], hash_files: bool = True) -> dict:
    records = list(records)
    by_source: dict[str, list[FrameRecord]] = defaultdict(list)
    by_hash: dict[str, list[FrameRecord]] = defaultdict(list)
    for record in records:
        by_source[record.source].append(record)
        if hash_files:
            by_hash[sha256_file(record.path)].append(record)

    duplicate_groups = {
        digest: [r.relative_path for r in group]
        for digest, group in by_hash.items()
        if len(group) > 1
    }

    conflicting_hashes = {
        digest: sorted({r.label_name for r in group})
        for digest, group in by_hash.items()
        if len({r.label for r in group}) > 1
    }

    mixed_label_sources = {
        source: dict(Counter(r.label_name for r in group))
        for source, group in by_source.items()
        if len({r.label for r in group}) > 1
    }

    leaky_sources = {
        source: sorted({r.split_hint for r in group})
        for source, group in by_source.items()
        if len({r.split_hint for r in group}) > 1
    }

    unusable = [r.relative_path for r in records if not r.usable_for_sequence]

    per_source = {}
    for source, group in sorted(by_source.items()):
        frames = [r.frame_index for r in group if r.frame_index is not None]
        per_source[source] = {
            "frames": len(group),
            "accident": sum(r.label for r in group),
            "non_accident": sum(1 - r.label for r in group),
            "split_hints": sorted({r.split_hint for r in group}),
            "frame_min": min(frames) if frames else None,
            "frame_max": max(frames) if frames else None,
        }

    return {
        "total_frames": len(records),
        "total_sources": len(by_source),
        "labels": dict(Counter(r.label_name for r in records)),
        "split_hints": dict(Counter(r.split_hint for r in records)),
        "usable_for_sequence": sum(r.usable_for_sequence for r in records),
        "unusable_frames": unusable,
        "duplicate_groups": duplicate_groups,
        "duplicate_file_count": sum(len(v) for v in duplicate_groups.values()),
        "conflicting_label_hashes": conflicting_hashes,
        "sources_with_both_labels": mixed_label_sources,
        "sources_leaking_across_original_splits": leaky_sources,
        "per_source": per_source,
        "warnings": _warnings(duplicate_groups, conflicting_hashes, leaky_sources, unusable),
    }


def _warnings(duplicates, conflicts, leaky, unusable) -> list[str]:
    warnings = []
    if duplicates:
        warnings.append(f"{len(duplicates)} duplicate content group(s) detected; deduplicate before training")
    if conflicts:
        warnings.append(f"{len(conflicts)} duplicate group(s) carry contradictory labels")
    if leaky:
        warnings.append(f"{len(leaky)} source video(s) appear in more than one original split; rebuild splits by source")
    if unusable:
        warnings.append(f"{len(unusable)} frame(s) have no parsable source/frame index and are excluded from sequences")
    return warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit the raw NexGuard CCTV dataset")
    parser.add_argument("--raw", default="data/raw", help="raw dataset root")
    parser.add_argument("--json", default="data/processed/audit.json", help="where to write the report")
    parser.add_argument("--no-hash", action="store_true", help="skip duplicate hashing")
    args = parser.parse_args(argv)

    records = scan_frames(args.raw, root_for_relative=Path(args.raw).parent)
    report = audit_dataset(records, hash_files=not args.no_hash)
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"frames={report['total_frames']} sources={report['total_sources']} labels={report['labels']}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    print(f"report written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
