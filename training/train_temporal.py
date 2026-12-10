"""Train the temporal GRU accident classifier over cached spatial embeddings."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from training.metrics import compute_binary_metrics, select_best_threshold
from training.runtime import seed_everything, select_training_runtime
from training.spatial_model import load_spatial_checkpoint
from training.temporal_dataset import TemporalSequenceDataset, build_embedding_cache
from training.temporal_model import TemporalAccidentGRU, save_temporal_checkpoint


@torch.no_grad()
def predict_temporal_loader(model: nn.Module, loader: DataLoader[Any], device: str) -> tuple[list[int], list[float]]:
    model.eval()
    labels: list[int] = []
    probs: list[float] = []
    for seqs, targets, _ in loader:
        logits = model(seqs.to(device))
        p = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
        probs.extend(float(x) for x in p)
        labels.extend(int(y) for y in targets.tolist())
    return labels, probs


def train_temporal(
    config: dict[str, Any],
    epochs_override: int | None = None,
    batch_override: int | None = None,
    device_override: str | None = None,
    build_cache: bool = True,
    resume_path: str | Path | None = None,
) -> dict[str, Any]:
    t_cfg = config["training"]
    m_cfg = config["model"]

    seed_everything(int(t_cfg.get("seed", 42)))
    req_device = device_override or str(config.get("device", "auto"))
    req_batch = batch_override if batch_override is not None else int(t_cfg.get("batch_size", 32))
    runtime = select_training_runtime(req_device, req_batch)

    sequences_path = Path(config["sequences"])
    cache_file = Path(config.get("cache_dir", "data/processed/embeddings")) / "spatial_embeddings.pt"
    if build_cache or not cache_file.exists():
        spatial_model, spatial_ckpt = load_spatial_checkpoint(config["spatial_checkpoint"], device=runtime.device)
        img_size = int(spatial_ckpt.get("meta", {}).get("image_size", 224))
        embeddings = build_embedding_cache(
            sequences_path=sequences_path,
            spatial_model=spatial_model,
            cache_path=cache_file,
            image_size=img_size,
            device=runtime.device,
        )
    else:
        embeddings = torch.load(cache_file, map_location="cpu", weights_only=False)

    train_ds = TemporalSequenceDataset(sequences_path, embeddings, split="train")
    val_ds = TemporalSequenceDataset(sequences_path, embeddings, split="val")
    train_loader = DataLoader(train_ds, batch_size=runtime.recommended_batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=runtime.recommended_batch_size, shuffle=False)

    model = TemporalAccidentGRU(
        input_dim=int(m_cfg.get("input_dim", 576)),
        hidden_dim=int(m_cfg.get("hidden_dim", 128)),
        num_layers=int(m_cfg.get("num_layers", 1)),
        dropout=float(m_cfg.get("dropout", 0.25)),
        bidirectional=bool(m_cfg.get("bidirectional", False)),
    ).to(runtime.device)

    criterion = nn.CrossEntropyLoss(
        weight=train_ds.class_weights().to(runtime.device),
        label_smoothing=float(t_cfg.get("label_smoothing", 0.05)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg.get("learning_rate", 1e-3)),
        weight_decay=float(t_cfg.get("weight_decay", 2e-4)),
    )
    epochs = int(epochs_override if epochs_override is not None else t_cfg.get("epochs", 25))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    output_path = Path(config["output"])
    reports_dir = Path(config["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 1
    best_score = (-1.0, -1.0)
    best_epoch = 1
    best_threshold = 0.5
    stale = 0
    patience = int(t_cfg.get("patience", 6))
    history: list[dict[str, Any]] = []

    if resume_path is not None and Path(resume_path).exists():
        ckpt = torch.load(Path(resume_path), map_location=runtime.device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        meta = ckpt.get("meta", {})
        start_epoch = int(meta.get("epoch", 0)) + 1
        best_score = tuple(meta.get("best_score", (-1.0, -1.0)))  # type: ignore[assignment]
        best_epoch = int(meta.get("best_epoch", 1))
        best_threshold = float(meta.get("calibrated_threshold", 0.5))

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.monotonic()
        model.train()
        running_loss = 0.0
        total = 0
        correct = 0

        for seqs, targets, _ in train_loader:
            seqs = seqs.to(runtime.device)
            targets = targets.to(runtime.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(seqs)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * len(targets)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += len(targets)

        scheduler.step()
        val_labels, val_probs = predict_temporal_loader(model, val_loader, runtime.device)
        cal_thr, val_cal_metrics = select_best_threshold(val_labels, val_probs)

        history.append(
            {
                "epoch": epoch,
                "seconds": round(time.monotonic() - t0, 3),
                "train_loss": running_loss / max(total, 1),
                "train_acc": correct / max(total, 1),
                "val_calibrated": val_cal_metrics,
            }
        )

        score = (float(val_cal_metrics["macro_f1"]), float(val_cal_metrics["roc_auc"] or 0.0))
        meta = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_score": list(best_score),
            "window": int(m_cfg.get("window", 12)),
            "calibrated_threshold": cal_thr,
            "val_metrics": val_cal_metrics,
        }

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_threshold = cal_thr
            stale = 0
            meta["best_epoch"] = best_epoch
            meta["best_score"] = list(best_score)
            save_temporal_checkpoint(output_path, model, meta, optimizer_state=optimizer.state_dict())
            save_temporal_checkpoint(reports_dir / "best.pt", model, meta, optimizer_state=optimizer.state_dict())
        else:
            stale += 1

        save_temporal_checkpoint(reports_dir / "last.pt", model, meta, optimizer_state=optimizer.state_dict())
        if stale >= patience:
            break

    summary = {
        "output": str(output_path),
        "device": runtime.device,
        "best_epoch": best_epoch,
        "best_calibrated_threshold": best_threshold,
        "best_val_macro_f1": best_score[0],
        "best_val_roc_auc": best_score[1],
        "history": history,
    }
    (reports_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train NexGuard temporal GRU accident model")
    parser.add_argument("--config", default="configs/temporal.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-cache-rebuild", action="store_true")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    summary = train_temporal(
        cfg,
        epochs_override=args.epochs,
        batch_override=args.batch_size,
        device_override=args.device,
        build_cache=not args.no_cache_rebuild,
        resume_path=args.resume,
    )
    print(
        json.dumps(
            {
                "output": summary["output"],
                "device": summary["device"],
                "best_epoch": summary["best_epoch"],
                "best_val_macro_f1": summary["best_val_macro_f1"],
                "best_val_roc_auc": summary["best_val_roc_auc"],
                "best_calibrated_threshold": summary["best_calibrated_threshold"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
