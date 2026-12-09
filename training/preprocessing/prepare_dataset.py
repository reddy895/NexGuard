"""Build leak-free dataset splits from raw CCTV frames.

Usage:
    python -m training.preprocessing.prepare_dataset \
        --raw data/raw --out data/processed --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import audit_dataset
from .dedup import deduplicate_records
from .manifest import build_manifest, verify_manifest, write_manifest
from .source_parser import scan_frames
from .split import split_sources


def prepare_dataset(
    raw: str | Path,
    out: str | Path,
    seed: int = 42,
    hash_files: bool = True,
) -> dict:
    raw_path = Path(raw)
    out_path = Path(out)
    data_root = raw_path.parent

    records = scan_frames(raw_path, root_for_relative=data_root)
    if not records:
        raise FileNotFoundError(f"no labelled images found under {raw_path}")

    audit = audit_dataset(records, hash_files=hash_files)
    dedup = deduplicate_records(records, enabled=hash_files)

    split = split_sources(dedup.kept, seed=seed)
    manifest = build_manifest(dedup.kept, split, seed=seed)
    manifest["audit"] = {
        "total_raw_frames": audit["total_frames"],
        "warnings": audit["warnings"],
        "dedup": dedup.summary(),
        "source_leakage_in_original_split": len(audit["sources_leaking_across_original_splits"]),
    }

    problems = verify_manifest(manifest, data_root)
    if problems:
        raise RuntimeError("generated manifest is invalid:\n- " + "\n- ".join(problems))

    out_path.mkdir(parents=True, exist_ok=True)
    write_manifest(manifest, out_path / "splits.json")
    (out_path / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare source-grouped NexGuard splits")
    parser.add_argument("--raw", default="data/raw")
    parser.add_argument("--out", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-hash", action="store_true", help="skip content hashing/dedup")
    args = parser.parse_args(argv)

    manifest = prepare_dataset(args.raw, args.out, args.seed, hash_files=not args.no_hash)
    print(f"dataset: {manifest['total_frames']} frames, fingerprint {manifest['fingerprint'][:16]}...")
    for split_name, summary in manifest["splits"].items():
        print(
            f"  {split_name:5s}: {summary['frames']:4d} frames / {summary['source_count']:2d} sources "
            f"(accident={summary['accident']}, normal={summary['non_accident']})"
        )
    dedup = manifest["audit"]["dedup"]
    print(
        f"dedup: kept={dedup['kept']} removed_duplicates={dedup['duplicates_removed']} "
        f"excluded_conflicts={dedup['conflicts_excluded']}"
    )
    print(f"wrote {Path(args.out) / 'splits.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
