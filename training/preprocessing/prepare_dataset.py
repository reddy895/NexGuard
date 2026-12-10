"""Source-grouped, leakage-free dataset splitting with balanced class representation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from training.preprocessing.audit import RawFrameItem, audit_and_deduplicate, scan_raw_dataset


def split_by_source(
    items: list[RawFrameItem],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[RawFrameItem]]:
    """Assign entire source videos to train/val/test without leakage and with balanced classes."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    by_source: dict[str, list[RawFrameItem]] = defaultdict(list)
    for item in items:
        by_source[item.source_id].append(item)

    if len(by_source) < 3:
        raise ValueError(f"Need at least 3 distinct source videos for 3-way split, got {len(by_source)}")

    rng = random.Random(seed)
    sources = list(by_source.keys())
    rng.shuffle(sources)
    # Sort descending by number of frames so largest sources are balanced first
    sources.sort(key=lambda s: len(by_source[s]), reverse=True)

    total_frames = len(items)
    total_pos = sum(1 for i in items if i.label == 1)
    total_neg = total_frames - total_pos
    targets = {
        "train": (train_ratio * total_frames, train_ratio * total_pos, train_ratio * total_neg),
        "val": (val_ratio * total_frames, val_ratio * total_pos, val_ratio * total_neg),
        "test": (test_ratio * total_frames, test_ratio * total_pos, test_ratio * total_neg),
    }

    buckets: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    counts: dict[str, list[int]] = {"train": [0, 0, 0], "val": [0, 0, 0], "test": [0, 0, 0]}

    def assign(src: str, split_name: str) -> None:
        frames = by_source[src]
        pos = sum(1 for f in frames if f.label == 1)
        neg = len(frames) - pos
        buckets[split_name].append(src)
        counts[split_name][0] += len(frames)
        counts[split_name][1] += pos
        counts[split_name][2] += neg

    # Reserve mixed/class-bearing sources to ensure val & test receive both classes if available
    pure_neg = [s for s in sources if all(f.label == 0 for f in by_source[s])]
    pure_pos = [s for s in sources if all(f.label == 1 for f in by_source[s])]
    mixed = [s for s in sources if s not in pure_neg and s not in pure_pos]

    assigned: set[str] = set()
    # Seed val and test with at least one mixed source if available, else one pos and one neg
    for split_name in ("val", "test"):
        if mixed:
            chosen = mixed.pop(0)
            assign(chosen, split_name)
            assigned.add(chosen)
        else:
            if pure_pos:
                p = pure_pos.pop(0)
                assign(p, split_name)
                assigned.add(p)
            if pure_neg:
                n = pure_neg.pop(0)
                assign(n, split_name)
                assigned.add(n)

    remaining = [s for s in sources if s not in assigned]
    for src in remaining:
        frames = by_source[src]
        pos = sum(1 for f in frames if f.label == 1)
        neg = len(frames) - pos
        best_split = "train"
        best_cost = float("inf")
        for split_name in ("train", "val", "test"):
            tgt_tot, tgt_pos, tgt_neg = targets[split_name]
            cur_tot, cur_pos, cur_neg = counts[split_name]
            # Normalized squared deficit/overshoot cost across total, pos, and neg frames
            cost = (
                ((cur_tot + len(frames) - tgt_tot) / max(tgt_tot, 1.0)) ** 2
                + ((cur_pos + pos - tgt_pos) / max(tgt_pos, 1.0)) ** 2
                + ((cur_neg + neg - tgt_neg) / max(tgt_neg, 1.0)) ** 2
            )
            if not buckets[split_name]:
                cost -= 10.0
            if cost < best_cost:
                best_cost = cost
                best_split = split_name
        assign(src, best_split)

    splits: dict[str, list[RawFrameItem]] = {}
    for split_name, src_list in buckets.items():
        split_items: list[RawFrameItem] = []
        for src in sorted(src_list):
            split_items.extend(by_source[src])
        split_items.sort(
            key=lambda x: (x.source_id, x.frame_index if x.frame_index is not None else 10**9, x.rel_path)
        )
        splits[split_name] = split_items

    verify_no_leakage(splits)
    return splits


def verify_no_leakage(splits: dict[str, list[RawFrameItem]]) -> None:
    """Assert zero source-video and zero SHA-256 overlap across train/val/test."""
    split_names = list(splits.keys())
    sources_by_split = {s: {i.source_id for i in items} for s, items in splits.items()}
    hashes_by_split = {s: {i.sha256 for i in items} for s, items in splits.items()}

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            src_overlap = sources_by_split[a] & sources_by_split[b]
            if src_overlap:
                raise AssertionError(f"Video-level leakage between {a} and {b}: {sorted(src_overlap)}")
            hash_overlap = hashes_by_split[a] & hashes_by_split[b]
            if hash_overlap:
                raise AssertionError(f"Duplicate frame hash leakage between {a} and {b}: {len(hash_overlap)}")


def build_manifest(
    raw_dir: str | Path,
    out_dir: str | Path,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, Any]:
    raw_root = Path(raw_dir).resolve()
    out_root = Path(out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    raw_items = scan_raw_dataset(raw_root)
    clean_items, audit_report = audit_and_deduplicate(raw_items)
    splits = split_by_source(
        clean_items,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    split_summary: dict[str, Any] = {}
    records: dict[str, list[dict[str, Any]]] = {}
    for split_name, split_items in splits.items():
        cls_counts = Counter(i.label_name for i in split_items)
        split_summary[split_name] = {
            "frames": len(split_items),
            "sources": len({i.source_id for i in split_items}),
            "source_ids": sorted({i.source_id for i in split_items}),
            "classes": dict(cls_counts),
        }
        records[split_name] = [asdict(i) for i in split_items]

    fingerprint_src = json.dumps(
        {k: [x["sha256"] for x in v] for k, v in records.items()},
        sort_keys=True,
    ).encode("utf-8")
    fingerprint = hashlib.sha256(fingerprint_src).hexdigest()

    manifest = {
        "schema_version": 2,
        "seed": seed,
        "raw_root": str(raw_root),
        "fingerprint": fingerprint,
        "leakage_verified": True,
        "summary": split_summary,
        "splits": records,
    }

    (out_root / "splits.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_root / "audit.json").write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare leakage-free source-grouped dataset splits")
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    manifest = build_manifest(args.raw, args.out, seed=args.seed)
    print(json.dumps({"fingerprint": manifest["fingerprint"], "summary": manifest["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
