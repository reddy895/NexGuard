"""Ordered per-source temporal sequence builder for GRU accident classification."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def build_sequences_from_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
    window: int = 12,
    stride: int = 1,
    min_source_frames: int = 4,
) -> dict[str, Any]:
    """Create ordered per-source frame windows without crossing video or split boundaries."""
    if window < 2:
        raise ValueError("window must be >= 2")
    if stride < 1:
        raise ValueError("stride must be >= 1")

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    counts_by_split: dict[str, Counter[int]] = defaultdict(Counter)
    sequences: list[dict[str, Any]] = []

    for split_name in ("train", "val", "test"):
        items = manifest["splits"].get(split_name, [])
        by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            if item.get("frame_index") is not None:
                by_source[item["source_id"]].append(item)

        for source_id in sorted(by_source):
            frames = sorted(by_source[source_id], key=lambda r: (int(r["frame_index"]), r["rel_path"]))
            if len(frames) < min_source_frames:
                continue

            # Pad short sequences by repeating the leading frame so every source yields ordered windows
            if len(frames) < window:
                padded = [frames[0]] * (window - len(frames)) + frames
                seq_label = int(padded[-1]["label"])
                sequences.append(
                    {
                        "split": split_name,
                        "source_id": source_id,
                        "label": seq_label,
                        "frame_indices": [int(f["frame_index"]) for f in padded],
                        "paths": [f["abs_path"] for f in padded],
                    }
                )
                counts_by_split[split_name][seq_label] += 1
                continue

            for end_idx in range(window - 1, len(frames), stride):
                win_frames = frames[end_idx - window + 1 : end_idx + 1]
                # Causal window label: label of the current (latest) frame in the temporal window
                seq_label = int(win_frames[-1]["label"])
                sequences.append(
                    {
                        "split": split_name,
                        "source_id": source_id,
                        "label": seq_label,
                        "frame_indices": [int(f["frame_index"]) for f in win_frames],
                        "paths": [f["abs_path"] for f in win_frames],
                    }
                )
                counts_by_split[split_name][seq_label] += 1

    with out_file.open("w", encoding="utf-8") as fh:
        for seq in sequences:
            fh.write(json.dumps(seq) + "\n")

    return {
        "total_sequences": len(sequences),
        "window": window,
        "stride": stride,
        "splits": {k: {"non_accident": v[0], "accident": v[1]} for k, v in counts_by_split.items()},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build ordered temporal sequences from splits.json")
    parser.add_argument("--manifest", default="data/processed/splits.json")
    parser.add_argument("--out", default="data/processed/sequences.jsonl")
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args(argv)

    summary = build_sequences_from_manifest(args.manifest, args.out, window=args.window, stride=args.stride)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
