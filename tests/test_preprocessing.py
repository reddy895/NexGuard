"""Tests for dataset auditing, deduplication, leakage-free splits, and sequence building."""

from __future__ import annotations

import json
from pathlib import Path

from training.preprocessing.audit import audit_and_deduplicate, parse_source_and_frame, scan_raw_dataset
from training.preprocessing.build_sequences import build_sequences_from_manifest
from training.preprocessing.prepare_dataset import build_manifest


def _create_dummy_raw(root: Path) -> None:
    for split in ("train", "val", "test"):
        (root / split / "Accident").mkdir(parents=True, exist_ok=True)
        (root / split / "Non Accident").mkdir(parents=True, exist_ok=True)

    # Create 6 distinct sources with non-identical bytes and intentional upstream split leakage
    for idx in range(1, 7):
        src = f"vid{idx}"
        for frame in range(1, 7):
            cls = "Non Accident" if frame <= 3 else "Accident"
            orig_split = "train" if frame <= 4 else ("val" if frame == 5 else "test")
            p = root / orig_split / cls / f"{src}_{frame}.jpg"
            p.write_bytes(f"unique-image-{src}-{frame}".encode("utf-8"))

    # Add an exact duplicate and a label-conflicting pair
    (root / "val" / "Non Accident" / "vid1_dup.jpg").write_bytes(b"unique-image-vid1-1")
    (root / "test" / "Accident" / "vid2_conflict.jpg").write_bytes(b"unique-image-vid2-1")


def test_parse_source_and_frame_patterns() -> None:
    assert parse_source_and_frame("test10_57") == ("test10", 57)
    assert parse_source_and_frame("acc (12)") == ("acc", 12)
    assert parse_source_and_frame("singleframe") == ("singleframe", None)


def test_audit_removes_duplicates_and_conflicts(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _create_dummy_raw(raw)
    items = scan_raw_dataset(raw)
    clean, report = audit_and_deduplicate(items)
    assert report["dropped_exact_duplicates"] == 1
    assert report["dropped_label_conflicts"] == 2
    assert report["upstream_leaked_sources_count"] == 6
    assert len(clean) == 35


def test_build_manifest_zero_leakage_and_ordered_sequences(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    out = tmp_path / "processed"
    _create_dummy_raw(raw)
    manifest = build_manifest(raw, out, seed=42)

    train_srcs = set(manifest["summary"]["train"]["source_ids"])
    val_srcs = set(manifest["summary"]["val"]["source_ids"])
    test_srcs = set(manifest["summary"]["test"]["source_ids"])
    assert not (train_srcs & val_srcs)
    assert not (train_srcs & test_srcs)
    assert not (val_srcs & test_srcs)

    seq_path = out / "sequences.jsonl"
    seq_summary = build_sequences_from_manifest(out / "splits.json", seq_path, window=4, stride=1)
    assert seq_summary["total_sequences"] > 0

    lines = [json.loads(line) for line in seq_path.read_text(encoding="utf-8").splitlines()]
    for rec in lines:
        assert rec["frame_indices"] == sorted(rec["frame_indices"])
        assert len(rec["paths"]) == 4
