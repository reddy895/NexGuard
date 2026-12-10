"""Validate a spatial or temporal checkpoint on a dataset split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training.metrics import compute_binary_metrics
from training.runtime import select_training_runtime
from training.spatial_dataset import SpatialFrameDataset
from training.spatial_model import load_spatial_checkpoint
from training.train import predict_loader


def validate_spatial(
    checkpoint_path: str | Path,
    manifest_path: str | Path = "data/processed/splits.json",
    split: str = "val",
    device: str = "auto",
) -> dict[str, object]:
    runtime = select_training_runtime(device, 32)
    model, ckpt = load_spatial_checkpoint(checkpoint_path, device=runtime.device)
    meta = ckpt.get("meta", {})
    image_size = int(meta.get("image_size", 224))
    threshold = float(meta.get("calibrated_threshold", 0.5))

    ds = SpatialFrameDataset(manifest_path, split=split, image_size=image_size, train=False)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    labels, probs = predict_loader(model, loader, runtime.device)
    return {
        "split": split,
        "checkpoint": str(checkpoint_path),
        "device": runtime.device,
        "metrics_calibrated": compute_binary_metrics(labels, probs, threshold=threshold),
        "metrics_default_0_5": compute_binary_metrics(labels, probs, threshold=0.5),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate NexGuard spatial checkpoint")
    parser.add_argument("--checkpoint", default="models/accident_spatial.pt")
    parser.add_argument("--manifest", default="data/processed/splits.json")
    parser.add_argument("--split", default="val")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)

    result = validate_spatial(args.checkpoint, args.manifest, args.split, args.device)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
