"""Evaluate a spatial checkpoint on the held-out test split.

Selects an accident threshold on validation only, then reports untouched test
metrics at both 0.5 and the selected threshold. Frame and source-video level
metrics are included so a lucky frame cannot hide a bad clip.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .metrics import binary_metrics, format_metrics, source_level_metrics, write_metrics
from .preprocessing.manifest import load_manifest, verify_manifest
from .runtime import describe_device, select_device
from .spatial_dataset import make_loader
from .spatial_model import load_spatial_checkpoint


@torch.no_grad()
def collect_predictions(model, loader, device) -> dict:
    model.eval()
    labels, probs, sources, paths = [], [], [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist()
        labels.extend(batch["label"].tolist())
        probs.extend(probabilities)
        sources.extend(batch["source"])
        paths.extend(batch["path"])
    return {"labels": labels, "probs": probs, "sources": sources, "paths": paths}


def threshold_sweep(labels, probs, metric: str = "macro_f1", start: float = 0.05, stop: float = 0.95, step: float = 0.01):
    best = {"threshold": 0.5, "score": -1.0}
    rows = []
    value = start
    while value <= stop + 1e-9:
        preds = [1 if p >= value else 0 for p in probs]
        scores = binary_metrics(labels, preds, probs)
        score = scores.get(metric, -1.0)
        rows.append({"threshold": round(value, 3), metric: score})
        if score > best["score"]:
            best = {"threshold": round(value, 3), "score": score}
        value += step
    return best, rows


def evaluate(
    checkpoint: str | Path,
    manifest_path: str | Path = "data/processed/splits.json",
    data_root: str | Path = "data",
    batch_size: int = 32,
    workers: int = 2,
    device: str = "auto",
    output: str | Path = "storage/logs/training/evaluation.json",
    threshold: float | None = None,
) -> dict:
    torch_device = select_device(device)
    model, metadata = load_spatial_checkpoint(checkpoint, device=str(torch_device))
    manifest = load_manifest(manifest_path)
    problems = verify_manifest(manifest, data_root)
    if problems:
        raise RuntimeError("dataset manifest problems:\n- " + "\n- ".join(problems[:10]))
    image_size = int(metadata.get("image_size", 224))

    val_loader = make_loader(manifest, "val", data_root, image_size, batch_size=batch_size, workers=workers)
    test_loader = make_loader(manifest, "test", data_root, image_size, batch_size=batch_size, workers=workers)

    val = collect_predictions(model, val_loader, torch_device)
    selected, sweep = threshold_sweep(val["labels"], val["probs"])
    chosen = float(threshold) if threshold is not None else float(selected["threshold"])

    test = collect_predictions(model, test_loader, torch_device)
    def _report(probs, cutoff):
        preds = [1 if p >= cutoff else 0 for p in probs]
        frame = binary_metrics(test["labels"], preds, probs)
        source = source_level_metrics(test["sources"], test["labels"], preds, probs)
        return {"threshold": cutoff, "frame": frame, "source": source}

    report = {
        "checkpoint": str(checkpoint),
        "device": describe_device(torch_device),
        "val_selected_threshold": selected,
        "test": {
            "at_0.5": _report(test["probs"], 0.5),
            "at_selected": _report(test["probs"], chosen),
        },
        "threshold_sweep": sweep,
        "checkpoint_metadata": {
            key: metadata.get(key)
            for key in ("architecture", "image_size", "epoch", "dataset_fingerprint", "seed")
        },
        "test_predictions": [
            {"path": p, "source": s, "label": l, "probability": pr}
            for p, s, l, pr in zip(test["paths"], test["sources"], test["labels"], test["probs"])
        ],
    }
    write_metrics(output, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a NexGuard spatial checkpoint")
    parser.add_argument("--checkpoint", default="models/accident_spatial.pt")
    parser.add_argument("--manifest", default="data/processed/splits.json")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--output", default="storage/logs/training/evaluation.json")
    args = parser.parse_args(argv)

    report = evaluate(
        args.checkpoint,
        args.manifest,
        args.data_root,
        args.batch_size,
        args.workers,
        args.device,
        args.output,
        args.threshold,
    )
    print(f"validation-selected threshold: {report['val_selected_threshold']}")
    for name in ("at_0.5", "at_selected"):
        block = report["test"][name]
        print(f"test {name} (threshold={block['threshold']}) frame-level:")
        print(format_metrics(block["frame"]))
        print("  source-level:")
        print("  " + format_metrics(block["source"]).replace("\n", "\n  "))
    print(json.dumps({"output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
