"""Evaluate spatial accident model on held-out test split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.validate import validate_spatial


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate NexGuard spatial model on held-out test split")
    parser.add_argument("--checkpoint", default="models/accident_spatial.pt")
    parser.add_argument("--manifest", default="data/processed/splits.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="storage/logs/training/spatial_evaluation.json")
    args = parser.parse_args(argv)

    report = validate_spatial(args.checkpoint, args.manifest, split="test", device=args.device)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
