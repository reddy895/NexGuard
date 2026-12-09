import json
from pathlib import Path

import numpy as np
import pytest

from training.preprocessing.audit import audit_dataset
from training.preprocessing.build_sequences import build_sequences, read_sequences, sequence_stats, write_sequences
from training.preprocessing.dedup import deduplicate_records
from training.preprocessing.manifest import build_manifest, verify_manifest
from training.preprocessing.source_parser import (
    parse_frame_name,
    scan_frames,
)
from training.preprocessing.split import assign_records, split_sources


def _write_image(path: Path, pixel: int):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((16, 16, 3), pixel, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


@pytest.fixture
def raw_dataset(tmp_path):
    raw = tmp_path / "data" / "raw"
    layout = {
        "train": ["Accident", "Non Accident"],
        "val": ["Accident", "Non Accident"],
        "test": ["Accident", "Non Accident"],
    }
    pixel = 10
    for split, labels in layout.items():
        for label in labels:
            for source_idx in range(3):
                source = f"s{source_idx}"
                for frame in range(4):
                    _write_image(raw / split / label / f"{source}_{frame}.jpg", pixel)
                    pixel += 1
    return raw


def test_parse_frame_name_variants():
    assert parse_frame_name("test10_57.jpg").source == "test10"
    assert parse_frame_name("test10_57.jpg").frame_index == 57
    assert parse_frame_name("acc1 (13).jpg").source == "acc1"
    assert parse_frame_name("acc1 (13).jpg").frame_index == 13
    assert parse_frame_name("5_2.jpg").source == "5"
    assert parse_frame_name("clip - Copy.jpg").source == "clip"
    assert parse_frame_name("clip - Copy.jpg").usable_for_sequence is False


def test_scan_frames_assigns_labels_and_sources(raw_dataset):
    records = scan_frames(raw_dataset, root_for_relative=raw_dataset.parent)
    assert len(records) == 3 * 3 * 2 * 4
    assert {r.source for r in records} == {"s0", "s1", "s2"}
    assert all(r.relative_path.startswith("raw/") for r in records)


def test_audit_detects_original_split_leakage(raw_dataset):
    records = scan_frames(raw_dataset)
    report = audit_dataset(records, hash_files=False)
    assert report["total_frames"] == 72
    assert report["sources_leaking_across_original_splits"]
    assert any("original split" in warning for warning in report["warnings"])


def test_dedup_removes_identical_frames(tmp_path):
    root = tmp_path / "data" / "raw" / "train" / "Accident"
    _write_image(root / "s1_1.jpg", 5)
    _write_image(root / "s1_2.jpg", 5)
    _write_image(root / "s2_1.jpg", 6)
    records = scan_frames(tmp_path / "data" / "raw", root_for_relative=tmp_path / "data")
    result = deduplicate_records(records)
    assert len(result.kept) == 2
    assert len(result.duplicates_removed) == 1
    assert len(result.conflicts_excluded) == 0


def test_split_has_no_source_leakage(raw_dataset):
    records = scan_frames(raw_dataset, root_for_relative=raw_dataset.parent)
    split = split_sources(records, seed=7)
    assignment = assign_records(records, split)
    assert len(assignment["train"]) + len(assignment["val"]) + len(assignment["test"]) == len(records)
    train_sources = {r.source for r in assignment["train"]}
    val_sources = {r.source for r in assignment["val"]}
    test_sources = {r.source for r in assignment["test"]}
    assert not (train_sources & val_sources)
    assert not (train_sources & test_sources)
    assert not (val_sources & test_sources)


def test_manifest_verification_detects_missing_files(raw_dataset):
    records = scan_frames(raw_dataset, root_for_relative=raw_dataset.parent)
    split = split_sources(records, seed=7)
    manifest = build_manifest(records, split)
    assert verify_manifest(manifest, raw_dataset.parent) == []

    victim = manifest["records"]["train"][0]["path"]
    manifest["records"]["train"][0]["path"] = "raw/does-not-exist.jpg"
    problems = verify_manifest(manifest, raw_dataset.parent)
    assert any("missing image" in problem for problem in problems)


def test_sequences_order_and_padding(raw_dataset):
    records = scan_frames(raw_dataset, root_for_relative=raw_dataset.parent)
    split = split_sources(records, seed=7)
    manifest = build_manifest(records, split)
    sequences = build_sequences(manifest, window=3, stride=1)
    assert sequences
    for sequence in sequences:
        assert len(sequence["frames"]) == 3
        assert len(sequence["labels"]) == 3
        assert sequence["label"] in (0, 1)
        assert sequence["split"] in {"train", "val", "test"}

    first = sequences[0]
    assert first["pad_left"] >= 0
    stats = sequence_stats(sequences)
    assert stats["total"] == len(sequences)

    out = Path(raw_dataset.parent) / "processed" / "sequences.jsonl"
    write_sequences(sequences, out)
    assert len(read_sequences(out)) == len(sequences)
