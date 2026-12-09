"""Validate a trained spatial checkpoint on a held-out split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .metrics import format_metrics, write_metrics
from .preprocessing.manifest import load_manifest, verify_manifest
from .runtime import describe_device, select_device
from .spatial_dataset import make_loader
from .spatial_model import load_spatial_checkpoint
from .train import evaluate_loader


def validate(
    checkpoint: str | Path,
    manifest_path: str | Path = "data/processed/splits.json",
    data_root: str | Path = "data",
    split: str = "val",
    batch_size: int = 32,
    workers: int = 2,
    device: str = "auto",
    output: str | Path | None = None,
) -> dict:
    torch_device = select_device(device)
    model, metadata = load_spatial_checkpoint(checkpoint, device=str(torch_device))
    manifest = load_manifest(manifest_path)
    problems = verify_manifest(manifest, data_root)
    if problems:
        raise RuntimeError("dataset manifest problems:\n- " + "\n- ".join(problems[:10]))

    image_size = int(metadata.get("image_size", 224))
    loader = make_loader(
        manifest,
        split,
        data_root,
        image_size,
        train=False,
        batch_size=batch_size,
        workers=workers,
    )
    result = evaluate_loader(model, loader, torch_device)
    report = {
        "checkpoint": str(checkpoint),
        "split": split,
        "device": describe_device(torch_device),
        "frame": result["frame"],
        "source": result["source"],
        "checkpoint_metadata": {
            key: metadata.get(key)
            for key in ("architecture", "image_size", "epoch", "dataset_fingerprint", "seed")
        },
    }
    if output:
        write_metrics(output, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate a NexGuard spatial checkpoint")
    parser.add_argument("--checkpoint", default="models/accident_spatial.pt")
    parser.add_argument("--manifest", default="data/processed/splits.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="storage/logs/training/validation.json")
    args = parser.parse_args(argv)

    report = validate(
        args.checkpoint,
        args.manifest,
        args.data_root,
        args.split,
        args.batch_size,
        args.workers,
        args.device,
        args.output,
    )
    print(f"split={report['split']} device={report['device']}")
    print("frame-level:")
    print(format_metrics(report["frame"]))
    print("source-level:")
    print(format_metrics(report["source"]))
    print(json.dumps({"output": args.output}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
