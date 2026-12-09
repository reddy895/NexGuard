"""Content-based deduplication and label-conflict exclusion."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from .source_parser import FrameRecord, sha256_file


@dataclass
class DedupResult:
    kept: list[FrameRecord]
    duplicates_removed: list[FrameRecord]
    conflicts_excluded: list[FrameRecord]
    groups: int

    def summary(self) -> dict:
        return {
            "kept": len(self.kept),
            "duplicates_removed": len(self.duplicates_removed),
            "conflicts_excluded": len(self.conflicts_excluded),
            "duplicate_groups": self.groups,
        }


def deduplicate_records(records: Iterable[FrameRecord], enabled: bool = True) -> DedupResult:
    records = list(records)
    if not enabled:
        return DedupResult(records, [], [], 0)

    by_hash: dict[str, list[FrameRecord]] = defaultdict(list)
    for record in records:
        by_hash[sha256_file(record.path)].append(record)

    kept: list[FrameRecord] = []
    duplicates: list[FrameRecord] = []
    conflicts: list[FrameRecord] = []
    duplicate_groups = 0

    for group in by_hash.values():
        group.sort(key=lambda r: (len(r.relative_path), r.relative_path))
        if len(group) > 1:
            duplicate_groups += 1
        labels = {r.label for r in group}
        if len(labels) > 1:
            # Same pixels with contradictory labels are unsafe to train on.
            conflicts.extend(group)
            continue
        kept.append(group[0])
        duplicates.extend(group[1:])

    kept.sort(key=lambda r: r.relative_path)
    return DedupResult(kept, duplicates, conflicts, duplicate_groups)
