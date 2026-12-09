"""Evaluate the temporal GRU checkpoint on held-out real frame sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .metrics import binary_metrics, format_metrics, source_level_metrics, write_metrics
from .preprocessing.build_sequences import read_sequences
from .runtime import describe_device, select_device
from .temporal_dataset import make_temporal_loader
from .temporal_model import load_temporal_checkpoint
from .train_temporal import ensure_cache


@torch.no_grad()
def collect_temporal(model, loader, device) -> dict:
    model.eval()
    labels, probs, sources = [], [], []
    for batch in loader:
        features = batch["features"].to(device)
        logits = model(features)
        probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist()
        labels.extend(batch["label"].tolist())
        probs.extend(probabilities)
        sources.extend(batch["source"])
    return {"labels": labels, "probs": probs, "sources": sources}


def _sweep(labels, probs, metric="macro_f1"):
    best = {"threshold": 0.5, "score": -1.0}
    rows = []
    for threshold in [round(0.05 + 0.01 * i, 3) for i in range(91)]:
        preds = [1 if p >= threshold else 0 for p in probs]
        scores = binary_metrics(labels, preds, probs)
        score = scores.get(metric, -1.0)
        rows.append({"threshold": threshold, metric: score})
        if score > best["score"]:
            best = {"threshold": threshold, "score": score}
    return best, rows


def evaluate_temporal(
    checkpoint: str | Path = "models/accident_temporal.pt",
    sequences_path: str | Path = "data/processed/sequences.jsonl",
    cache_dir: str | Path = "data/processed/embeddings",
    spatial_checkpoint: str | Path = "models/accident_spatial.pt",
    data_root: str | Path = "data",
    window: int = 12,
    batch_size: int = 32,
    device: str = "auto",
    output: str | Path = "storage/logs/training/temporal_evaluation.json",
) -> dict:
    torch_device = select_device(device)
    model, metadata = load_temporal_checkpoint(checkpoint, device=str(torch_device))
    sequences = [s for s in read_sequences(sequences_path) if len(s["frames"]) == window]
    caches = {
        split: ensure_cache(
            sequences,
            split,
            cache_dir,
            window,
            spatial_checkpoint,
            data_root,
            str(torch_device),
        )
        for split in ("val", "test")
    }
    val = collect_temporal(model, make_temporal_loader(caches["val"], batch_size=batch_size), torch_device)
    test = collect_temporal(model, make_temporal_loader(caches["test"], batch_size=batch_size), torch_device)
    selected, sweep = _sweep(val["labels"], val["probs"])

    def block(probs, threshold):
        preds = [1 if p >= threshold else 0 for p in probs]
        return {
            "threshold": threshold,
            "frame": binary_metrics(test["labels"], preds, probs),
            "source": source_level_metrics(test["sources"], test["labels"], preds, probs),
        }

    report = {
        "checkpoint": str(checkpoint),
        "window": window,
        "device": describe_device(torch_device),
        "val_selected_threshold": selected,
        "test": {"at_0.5": block(test["probs"], 0.5), "at_selected": block(test["probs"], selected["threshold"])},
        "threshold_sweep": sweep,
        "checkpoint_metadata": {
            key: metadata.get(key) for key in ("epoch", "hidden_dim", "num_layers", "window", "seed")
        },
    }
    write_metrics(output, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate the NexGuard temporal checkpoint")
    parser.add_argument("--checkpoint", default="models/accident_temporal.pt")
    parser.add_argument("--sequences", default="data/processed/sequences.jsonl")
    parser.add_argument("--cache-dir", default="data/processed/embeddings")
    parser.add_argument("--spatial-checkpoint", default="models/accident_spatial.pt")
    parser.add_argument("--window", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="storage/logs/training/temporal_evaluation.json")
    args = parser.parse_args(argv)
    report = evaluate_temporal(
        args.checkpoint,
        args.sequences,
        args.cache_dir,
        args.spatial_checkpoint,
        window=args.window,
        batch_size=args.batch_size,
        device=args.device,
        output=args.output,
    )
    print(f"validation-selected threshold: {report['val_selected_threshold']}")
    for name, block in report["test"].items():
        print(f"test {name} (threshold={block['threshold']}) frame-level:")
        print(format_metrics(block["frame"]))
        print("  source-level:")
        print("  " + format_metrics(block["source"]).replace("\n", "\n  "))
    print(json.dumps({"output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
