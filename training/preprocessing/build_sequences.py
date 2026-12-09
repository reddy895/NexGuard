"""Build ordered temporal windows from source-grouped real CCTV frames.

Frames belonging to the same source video are sorted by their numeric frame
index. Sliding windows of length ``W`` are emitted with the centre frame label as
the sequence target. Short source videos are edge-padded so every frame can be
explained by a full window.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable

from .manifest import load_manifest


def build_sequences(
    manifest: dict,
    window: int = 12,
    stride: int = 1,
    include_padding: bool = True,
) -> list[dict]:
    if window < 2:
        raise ValueError("window must be >= 2")
    if stride < 1:
        raise ValueError("stride must be >= 1")

    sequences: list[dict] = []
    for split_name, records in manifest["records"].items():
        by_source: dict[str, list[dict]] = {}
        for record in records:
            if not record.get("usable_for_sequence"):
                continue
            by_source.setdefault(record["source"], []).append(record)

        for source, frames in sorted(by_source.items()):
            frames.sort(key=lambda r: (r["frame_index"] if r["frame_index"] is not None else -1, r["path"]))
            if not frames:
                continue
            for center in range(0, len(frames), stride):
                half = window // 2
                start = center - half
                end = start + window
                pad_left = max(0, -start)
                pad_right = max(0, end - len(frames))
                if (pad_left or pad_right) and not include_padding:
                    continue
                indices = [min(max(i, 0), len(frames) - 1) for i in range(start, end)]
                window_frames = [frames[i] for i in indices]
                sequences.append(
                    {
                        "split": split_name,
                        "source": source,
                        "window": window,
                        "center_index_in_source": center,
                        "center_frame": frames[center]["frame_index"],
                        "center_path": frames[center]["path"],
                        "label": int(frames[center]["label"]),
                        "labels": [int(f["label"]) for f in window_frames],
                        "frames": [f["path"] for f in window_frames],
                        "pad_left": pad_left,
                        "pad_right": pad_right,
                    }
                )
    return sequences


def sequence_stats(sequences: Iterable[dict]) -> dict:
    sequences = list(sequences)
    per_split = Counter()
    per_source = Counter()
    labels = Counter()
    for sequence in sequences:
        per_split[sequence["split"]] += 1
        per_source[sequence["source"]] += 1
        labels[sequence["label"]] += 1
    return {
        "total": len(sequences),
        "per_split": dict(per_split),
        "per_source": dict(per_source),
        "labels": {"non_accident": labels[0], "accident": labels[1]},
    }


def write_sequences(sequences: Iterable[dict], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for sequence in sequences:
            handle.write(json.dumps(sequence) + "\n")
    return destination


def read_sequences(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build temporal frame sequences")
    parser.add_argument("--manifest", default="data/processed/splits.json")
    parser.add_argument("--out", default="data/processed/sequences.jsonl")
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--no-padding", action="store_true")
    args = parser.parse_args(argv)

    manifest = load_manifest(args.manifest)
    sequences = build_sequences(
        manifest,
        window=args.window,
        stride=args.stride,
        include_padding=not args.no_padding,
    )
    write_sequences(sequences, args.out)
    stats = sequence_stats(sequences)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
