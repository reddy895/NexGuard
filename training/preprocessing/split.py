"""Leak-free source-video splitting.

The original Kaggle split places frames of the same CCTV video in train, val and
test. Every source we audited had this problem, so NexGuard ignores the original
split and assigns *whole source videos* to exactly one split.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from sklearn.model_selection import train_test_split

from .source_parser import FrameRecord


@dataclass(frozen=True)
class SplitResult:
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def as_dict(self) -> dict[str, list[str]]:
        return {"train": list(self.train), "val": list(self.val), "test": list(self.test)}


def _source_stats(records: Iterable[FrameRecord]) -> dict[str, dict]:
    stats: dict[str, dict] = {}
    for record in records:
        entry = stats.setdefault(
            record.source,
            {"frames": 0, "accident": 0, "non_accident": 0},
        )
        entry["frames"] += 1
        entry["accident" if record.label == 1 else "non_accident"] += 1
    return stats


def split_sources(
    records: Iterable[FrameRecord],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> SplitResult:
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("split ratios must sum to 1.0")
    stats = _source_stats(records)
    sources = sorted(stats)
    if len(sources) < 3:
        raise ValueError("at least three distinct source videos are required for a leak-free split")

    # Stratify by each source's dominant label so both classes appear everywhere.
    dominant = [1 if stats[s]["accident"] >= stats[s]["non_accident"] else 0 for s in sources]
    try:
        train_idx, temp_idx = train_test_split(
            list(range(len(sources))),
            test_size=val_ratio + test_ratio,
            random_state=seed,
            stratify=dominant,
        )
        temp_dom = [dominant[i] for i in temp_idx]
        val_share = val_ratio / (val_ratio + test_ratio)
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=1.0 - val_share,
            random_state=seed,
            stratify=temp_dom if len(set(temp_dom)) > 1 else None,
        )
    except ValueError:
        # Tiny/degenerate datasets: deterministic non-stratified fallback.
        import random

        order = list(range(len(sources)))
        random.Random(seed).shuffle(order)
        n_temp = max(2, round(len(order) * (val_ratio + test_ratio)))
        temp_idx = order[:n_temp]
        train_idx = order[n_temp:]
        n_val = max(1, round(n_temp * (val_ratio / (val_ratio + test_ratio))))
        val_idx, test_idx = temp_idx[:n_val], temp_idx[n_val:]

    train_sources = tuple(sorted(sources[i] for i in train_idx))
    val_sources = tuple(sorted(sources[i] for i in val_idx))
    test_sources = tuple(sorted(sources[i] for i in test_idx))

    overlap = (set(train_sources) & set(val_sources)) | (set(train_sources) & set(test_sources)) | (
        set(val_sources) & set(test_sources)
    )
    if overlap:
        raise RuntimeError(f"source leakage in generated split: {sorted(overlap)}")
    return SplitResult(train=train_sources, val=val_sources, test=test_sources)


def assign_records(records: Iterable[FrameRecord], split: SplitResult) -> dict[str, list[FrameRecord]]:
    assignment = {"train": [], "val": [], "test": []}
    mapping = {}
    for name, sources in split.as_dict().items():
        for source in sources:
            mapping[source] = name
    for record in records:
        target = mapping.get(record.source)
        if target is None:
            raise RuntimeError(f"source {record.source!r} was not assigned to a split")
        assignment[target].append(record)
    for name in assignment:
        assignment[name].sort(key=lambda r: (r.source, r.frame_index if r.frame_index is not None else -1, r.relative_path))
    return assignment


def split_summary(assignment: dict[str, list[FrameRecord]]) -> dict:
    summary = {}
    for name, records in assignment.items():
        sources = sorted({r.source for r in records})
        summary[name] = {
            "frames": len(records),
            "sources": sources,
            "source_count": len(sources),
            "accident": sum(r.label for r in records),
            "non_accident": sum(1 - r.label for r in records),
        }
    return summary
