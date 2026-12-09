"""Train the NexGuard spatial accident classifier on real CCTV frames.

Example:
    python -m training.train --config configs/spatial.yaml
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
from .runtime import (
    auto_batch_size,
    auto_grad_accum,
    describe_device,
    seed_everything,
    select_device,
    supports_amp,
)
from .spatial_dataset import CLASS_NAMES, class_weights, make_loader
from .spatial_model import build_spatial_model, save_spatial_checkpoint
from .preprocessing.manifest import load_manifest, verify_manifest


def _load_yaml(path: str | None) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    labels, preds, probs, sources = [], [], [], []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        logits = model(images)
        probabilities = torch.softmax(logits.float(), dim=1)[:, 1].cpu()
        prediction = (probabilities >= 0.5).long()
        labels.extend(batch["label"].tolist())
        preds.extend(prediction.tolist())
        probs.extend(probabilities.tolist())
        sources.extend(batch["source"])
    frame = binary_metrics(labels, preds, probs)
    source = source_level_metrics(sources, labels, preds, probs)
    return {"frame": frame, "source": source, "labels": labels, "preds": preds, "probs": probs}


def _train_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    scaler,
    grad_accum: int,
) -> dict:
    model.train()
    total_loss = 0.0
    seen = 0
    correct = 0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(tqdm(loader, desc="train", leave=False)):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            logits = model(images)
            loss = criterion(logits, labels)
        scaled = loss / grad_accum
        if scaler is not None:
            scaler.scale(scaled).backward()
        else:
            scaled.backward()
        if (step + 1) % grad_accum == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total_loss += float(loss.item()) * images.size(0)
        seen += images.size(0)
        correct += int((logits.argmax(dim=1) == labels).sum().item())
    return {"loss": total_loss / max(1, seen), "accuracy": correct / max(1, seen)}


def train(config: dict) -> dict:
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    manifest = load_manifest(config["manifest"])
    problems = verify_manifest(manifest, config.get("data_root", "data"))
    if problems:
        raise RuntimeError("dataset manifest problems:\n- " + "\n- ".join(problems[:10]))

    device = select_device(config.get("device", "auto"))
    image_size = int(config.get("image_size", 224))
    batch_size = auto_batch_size(device, image_size, int(config.get("batch_size", 0)))
    grad_accum = int(config.get("grad_accum_steps", 0) or auto_grad_accum(device, batch_size))
    workers = int(config.get("workers", 2))

    train_loader = make_loader(
        manifest,
        "train",
        config.get("data_root", "data"),
        image_size,
        train=True,
        batch_size=batch_size,
        workers=workers,
        seed=seed,
    )
    val_loader = make_loader(
        manifest,
        "val",
        config.get("data_root", "data"),
        image_size,
        train=False,
        batch_size=batch_size,
        workers=workers,
        seed=seed,
    )

    model = build_spatial_model(
        architecture=config.get("architecture", "mobilenet_v3_small"),
        num_classes=len(CLASS_NAMES),
        dropout=float(config.get("dropout", 0.2)),
        pretrained=bool(config.get("pretrained", True)),
    ).to(device)

    weights = class_weights(manifest, "train").to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(config.get("label_smoothing", 0.05)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.get("learning_rate", 8e-4)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
    )
    epochs = int(config.get("epochs", 12))
    warmup = int(config.get("warmup_epochs", 1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda epoch: min(1.0, (epoch + 1) / max(1, warmup))
        * 0.5
        * (1 + np.cos(np.pi * max(0, epoch - warmup) / max(1, epochs - warmup))),
    )
    scaler = torch.amp.GradScaler("cuda") if supports_amp(device) else None

    reports_dir = Path(config.get("reports_dir", "storage/logs/training/spatial"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    log_path = reports_dir / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    best_metric = -1.0
    best_epoch = -1
    stale = 0
    patience = int(config.get("patience", 4))
    history = []
    output = Path(config.get("output", "models/accident_spatial.pt"))

    print(
        f"device={describe_device(device)} batch={batch_size} grad_accum={grad_accum} "
        f"train={len(train_loader.dataset)} val={len(val_loader.dataset)}"
    )

    for epoch in range(1, epochs + 1):
        started = time.time()
        train_stats = _train_epoch(model, train_loader, criterion, optimizer, device, scaler, grad_accum)
        scheduler.step()
        validation = evaluate_loader(model, val_loader, device)
        elapsed = time.time() - started
        record = {
            "epoch": epoch,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "seconds": round(elapsed, 2),
            "lr": optimizer.param_groups[0]["lr"],
            "train": train_stats,
            "val_frame": validation["frame"],
            "val_source": validation["source"],
        }
        history.append(record)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        metric = validation["source"]["macro_f1"]
        improved = metric > best_metric
        if improved:
            best_metric = metric
            best_epoch = epoch
            stale = 0
            # Re-evaluate best on validation to keep the checkpoint metadata consistent
            save_spatial_checkpoint(
                reports_dir / "best.pt",
                model,
                {
                    "architecture": config.get("architecture", "mobilenet_v3_small"),
                    "num_classes": len(CLASS_NAMES),
                    "class_names": list(CLASS_NAMES),
                    "image_size": image_size,
                    "dropout": float(config.get("dropout", 0.2)),
                    "training_config": config,
                    "epoch": epoch,
                    "val_metrics": validation,
                    "dataset_fingerprint": manifest.get("fingerprint"),
                    "seed": seed,
                    "device": describe_device(device),
                },
            )
        else:
            stale += 1

        print(
            f"epoch {epoch:02d}/{epochs} loss={train_stats['loss']:.4f} "
            f"train_acc={train_stats['accuracy']:.3f} "
            f"val_acc={validation['frame']['accuracy']:.4f} "
            f"val_f1={validation['frame']['macro_f1']:.4f} "
            f"source_f1={validation['source']['macro_f1']:.4f} "
            f"({elapsed:.1f}s)"
        )
        print("  " + format_metrics(validation["frame"]).replace("\n", "\n  "))
        if stale >= patience:
            print(f"early stopping after {stale} epochs without improvement")
            break

    # Load the best validation state before writing the final artifacts.
    final_metadata = {
        "architecture": config.get("architecture", "mobilenet_v3_small"),
        "num_classes": len(CLASS_NAMES),
        "class_names": list(CLASS_NAMES),
        "image_size": image_size,
        "dropout": float(config.get("dropout", 0.2)),
        "training_config": config,
        "epoch": best_epoch,
        "history": history,
        "dataset_fingerprint": manifest.get("fingerprint"),
        "seed": seed,
        "device": describe_device(device),
        "best_val_source_macro_f1": best_metric,
        "measured": True,
    }
    best_path = reports_dir / "best.pt"
    if best_path.exists():
        from .spatial_model import load_spatial_checkpoint

        best_model, best_meta = load_spatial_checkpoint(best_path, device=str(device))
        save_spatial_checkpoint(output, best_model, {**best_meta, **final_metadata})
    else:
        save_spatial_checkpoint(output, model, final_metadata)

    summary = {
        "output": str(output),
        "best_epoch": best_epoch,
        "best_val_source_macro_f1": best_metric,
        "history": history,
    }
    write_metrics(reports_dir / "training_summary.json", summary)
    print(f"best checkpoint: {output} (epoch {best_epoch}, source macro-F1 {best_metric:.4f})")
    return summary


def _flatten_config(raw: dict) -> dict:
    config = {}
    for section in ("model", "training"):
        config.update(raw.get(section, {}) or {})
    for key in ("manifest", "data_root", "output", "reports_dir", "device", "seed"):
        if key in raw:
            config[key] = raw[key]
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the NexGuard spatial accident classifier")
    parser.add_argument("--config", default="configs/spatial.yaml")
    parser.add_argument("--manifest")
    parser.add_argument("--data-root")
    parser.add_argument("--output")
    parser.add_argument("--reports-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args(argv)

    config = _flatten_config(_load_yaml(args.config))
    overrides = {
        "manifest": args.manifest,
        "data_root": args.data_root,
        "output": args.output,
        "reports_dir": args.reports_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "device": args.device,
        "seed": args.seed,
    }
    config.update({k: v for k, v in overrides.items() if v is not None})
    if args.no_pretrained:
        config["pretrained"] = False
    train(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
