"""Evaluate temporal GRU accident classifier on held-out test sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from training.metrics import compute_binary_metrics
from training.runtime import select_training_runtime
from training.spatial_model import load_spatial_checkpoint
from training.temporal_dataset import TemporalSequenceDataset, build_embedding_cache
from training.temporal_model import load_temporal_checkpoint
from training.train_temporal import predict_temporal_loader


def evaluate_temporal(
    checkpoint_path: str | Path = "models/accident_temporal.pt",
    spatial_checkpoint: str | Path = "models/accident_spatial.pt",
    sequences_path: str | Path = "data/processed/sequences.jsonl",
    cache_path: str | Path = "data/processed/embeddings/spatial_embeddings.pt",
    split: str = "test",
    device: str = "auto",
) -> dict[str, object]:
    runtime = select_training_runtime(device, 32)
    temporal_model, ckpt = load_temporal_checkpoint(checkpoint_path, device=runtime.device)
    meta = ckpt.get("meta", {})
    threshold = float(meta.get("calibrated_threshold", 0.5))

    cache_file = Path(cache_path)
    if cache_file.exists():
        embeddings = torch.load(cache_file, map_location="cpu", weights_only=False)
    else:
        spatial_model, sp_ckpt = load_spatial_checkpoint(spatial_checkpoint, device=runtime.device)
        img_size = int(sp_ckpt.get("meta", {}).get("image_size", 224))
        embeddings = build_embedding_cache(
            sequences_path=sequences_path,
            spatial_model=spatial_model,
            cache_path=cache_file,
            image_size=img_size,
            device=runtime.device,
        )

    ds = TemporalSequenceDataset(sequences_path, embeddings, split=split)
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    labels, probs = predict_temporal_loader(temporal_model, loader, runtime.device)
    return {
        "split": split,
        "checkpoint": str(checkpoint_path),
        "device": runtime.device,
        "metrics_calibrated": compute_binary_metrics(labels, probs, threshold=threshold),
        "metrics_default_0_5": compute_binary_metrics(labels, probs, threshold=0.5),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate NexGuard temporal GRU model")
    parser.add_argument("--checkpoint", default="models/accident_temporal.pt")
    parser.add_argument("--spatial-checkpoint", default="models/accident_spatial.pt")
    parser.add_argument("--sequences", default="data/processed/sequences.jsonl")
    parser.add_argument("--cache", default="data/processed/embeddings/spatial_embeddings.pt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="storage/logs/training/temporal_evaluation.json")
    args = parser.parse_args(argv)

    report = evaluate_temporal(
        checkpoint_path=args.checkpoint,
        spatial_checkpoint=args.spatial_checkpoint,
        sequences_path=args.sequences,
        cache_path=args.cache,
        split=args.split,
        device=args.device,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
