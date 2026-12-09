"""Train the temporal GRU accident classifier on cached spatial embeddings.

Example:
    python -m training.train_temporal --config configs/temporal.yaml --build-cache
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from tqdm import tqdm

from .metrics import binary_metrics, format_metrics, source_level_metrics, write_metrics
from .preprocessing.build_sequences import read_sequences
from .runtime import describe_device, seed_everything, select_device, supports_amp
from .temporal_dataset import (
    build_embedding_cache,
    cache_path_for,
    class_weights_from_cache,
    make_temporal_loader,
)
from .temporal_model import build_temporal_model, load_temporal_checkpoint, save_temporal_checkpoint


def _load_yaml(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _flatten_config(raw: dict) -> dict:
    config = {}
    for section in ("sequence", "model", "training"):
        config.update(raw.get(section, {}) or {})
    for key in (
        "manifest",
        "sequences",
        "data_root",
        "spatial_checkpoint",
        "output",
        "reports_dir",
        "device",
        "seed",
    ):
        if key in raw:
            config[key] = raw[key]
    return config


def ensure_cache(
    sequences: list[dict],
    split: str,
    cache_dir: str | Path,
    window: int,
    spatial_checkpoint: str | Path,
    data_root: str | Path,
    device: str,
    force: bool = False,
) -> Path:
    destination = cache_path_for(cache_dir, split, window, spatial_checkpoint)
    if destination.exists() and not force:
        return destination
    return build_embedding_cache(
        sequences,
        data_root,
        spatial_checkpoint,
        destination,
        split=split,
        device=device,
    )


@torch.no_grad()
def evaluate_temporal_loader(model, loader, device) -> dict:
    model.eval()
    labels, preds, probs, sources = [], [], [], []
    for batch in loader:
        features = batch["features"].to(device)
        logits = model(features)
        probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu()
        labels.extend(batch["label"].tolist())
        preds.extend((probabilities >= 0.5).long().tolist())
        probs.extend(probabilities.tolist())
        sources.extend(batch["source"])
    return {
        "frame": binary_metrics(labels, preds, probs),
        "source": source_level_metrics(sources, labels, preds, probs),
    }


def train(config: dict) -> dict:
    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = select_device(config.get("device", "auto"))
    window = int(config.get("window", 12))
    data_root = config.get("data_root", "data")
    spatial_checkpoint = config.get("spatial_checkpoint", "models/accident_spatial.pt")
    cache_dir = config.get("cache_dir", "data/processed/embeddings")
    sequences = read_sequences(config.get("sequences", "data/processed/sequences.jsonl"))
    sequences = [s for s in sequences if len(s["frames"]) == window]
    if not sequences:
        raise RuntimeError(f"no sequences with window={window} were found")

    print(f"building/verifying embedding caches on {describe_device(device)}")
    caches = {}
    for split in ("train", "val", "test"):
        caches[split] = ensure_cache(
            sequences,
            split,
            cache_dir,
            window,
            spatial_checkpoint,
            data_root,
            str(device),
            force=False,
        )
        print(f"  {split}: {caches[split]}")

    batch_size = int(config.get("batch_size", 32))
    train_loader = make_temporal_loader(caches["train"], batch_size=batch_size, train=True, seed=seed)
    val_loader = make_temporal_loader(caches["val"], batch_size=batch_size, train=False, seed=seed)

    model = build_temporal_model(
        input_dim=int(config.get("input_dim", 576)),
        hidden_dim=int(config.get("hidden_dim", 128)),
        num_layers=int(config.get("num_layers", 1)),
        dropout=float(config.get("dropout", 0.2)),
        bidirectional=bool(config.get("bidirectional", False)),
    ).to(device)
    weights = class_weights_from_cache(caches["train"]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(config.get("label_smoothing", 0.05)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    epochs = int(config.get("epochs", 20))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda") if supports_amp(device) else None

    reports_dir = Path(config.get("reports_dir", "storage/logs/training/temporal"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    best_metric = -1.0
    best_epoch = -1
    stale = 0
    patience = int(config.get("patience", 5))
    history = []
    output = Path(config.get("output", "models/accident_temporal.pt"))

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        total_loss = 0.0
        seen = 0
        correct = 0
        for batch in tqdm(train_loader, desc="temporal", leave=False):
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            with torch.autocast(device_type=device.type, enabled=scaler is not None):
                logits = model(features)
                loss = criterion(logits, labels)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.item()) * features.size(0)
            seen += features.size(0)
            correct += int((logits.argmax(dim=1) == labels).sum().item())
        scheduler.step()

        validation = evaluate_temporal_loader(model, val_loader, device)
        elapsed = time.time() - started
        record = {
            "epoch": epoch,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "seconds": round(elapsed, 2),
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": total_loss / max(1, seen),
            "train_accuracy": correct / max(1, seen),
            "val_frame": validation["frame"],
            "val_source": validation["source"],
        }
        history.append(record)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        metric = validation["source"]["macro_f1"]
        if metric > best_metric:
            best_metric = metric
            best_epoch = epoch
            stale = 0
            save_temporal_checkpoint(
                reports_dir / "best.pt",
                model,
                {
                    "window": window,
                    "input_dim": int(config.get("input_dim", 576)),
                    "hidden_dim": int(config.get("hidden_dim", 128)),
                    "num_layers": int(config.get("num_layers", 1)),
                    "dropout": float(config.get("dropout", 0.2)),
                    "bidirectional": bool(config.get("bidirectional", False)),
                    "num_classes": 2,
                    "class_names": ["Non Accident", "Accident"],
                    "epoch": epoch,
                    "val_metrics": validation,
                    "training_config": config,
                    "seed": seed,
                    "spatial_checkpoint": str(spatial_checkpoint),
                    "device": describe_device(device),
                    "measured": True,
                },
            )
        else:
            stale += 1

        print(
            f"epoch {epoch:02d}/{epochs} loss={record['train_loss']:.4f} "
            f"train_acc={record['train_accuracy']:.3f} "
            f"val_acc={validation['frame']['accuracy']:.4f} "
            f"val_f1={validation['frame']['macro_f1']:.4f} "
            f"source_f1={validation['source']['macro_f1']:.4f} ({elapsed:.1f}s)"
        )
        if stale >= patience:
            print(f"early stopping after {stale} epochs without improvement")
            break

    best_path = reports_dir / "best.pt"
    if best_path.exists():
        best_model, best_meta = load_temporal_checkpoint(best_path, device=str(device))
        best_meta.update(
            {
                "history": history,
                "best_val_source_macro_f1": best_metric,
                "dataset_fingerprint": config.get("manifest"),
            }
        )
        save_temporal_checkpoint(output, best_model, best_meta)
    else:
        save_temporal_checkpoint(output, model, {"window": window, "history": history})

    summary = {
        "output": str(output),
        "best_epoch": best_epoch,
        "best_val_source_macro_f1": best_metric,
        "history": history,
    }
    write_metrics(reports_dir / "training_summary.json", summary)
    print(f"best checkpoint: {output} (epoch {best_epoch}, source macro-F1 {best_metric:.4f})")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the NexGuard temporal accident classifier")
    parser.add_argument("--config", default="configs/temporal.yaml")
    parser.add_argument("--sequences")
    parser.add_argument("--spatial-checkpoint")
    parser.add_argument("--cache-dir")
    parser.add_argument("--output")
    parser.add_argument("--window", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--build-cache", action="store_true")
    args = parser.parse_args(argv)

    config = _flatten_config(_load_yaml(args.config))
    overrides = {
        "sequences": args.sequences,
        "spatial_checkpoint": args.spatial_checkpoint,
        "cache_dir": args.cache_dir,
        "output": args.output,
        "window": args.window,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "device": args.device,
        "seed": args.seed,
    }
    config.update({k: v for k, v in overrides.items() if v is not None})
    train(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
