"""Train the spatial MobileNetV3 accident classifier with checkpoint recovery."""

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
from training.spatial_dataset import SpatialFrameDataset
from training.spatial_model import SpatialAccidentNet, save_spatial_checkpoint


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader[Any], device: str) -> tuple[list[int], list[float]]:
    model.eval()
    labels: list[int] = []
    probs: list[float] = []
    for images, targets, _ in loader:
        images = images.to(device)
        logits = model(images)
        p = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
        probs.extend(float(x) for x in p)
        labels.extend(int(y) for y in targets.tolist())
    return labels, probs


def train_spatial(
    config: dict[str, Any],
    epochs_override: int | None = None,
    batch_override: int | None = None,
    device_override: str | None = None,
    resume_path: str | Path | None = None,
) -> dict[str, Any]:
    t_cfg = config["training"]
    m_cfg = config["model"]

    seed = int(t_cfg.get("seed", 42))
    seed_everything(seed)

    req_device = device_override or str(config.get("device", "auto"))
    req_batch = batch_override if batch_override is not None else int(t_cfg.get("batch_size", 0))
    runtime = select_training_runtime(req_device, req_batch)

    manifest_path = Path(config["manifest"])
    output_path = Path(config["output"])
    reports_dir = Path(config["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    image_size = int(m_cfg.get("image_size", 224))
    train_ds = SpatialFrameDataset(manifest_path, split="train", image_size=image_size, train=True)
    val_ds = SpatialFrameDataset(manifest_path, split="val", image_size=image_size, train=False)

    num_workers = int(t_cfg.get("workers", 0)) if runtime.device == "cuda" else 0
    train_loader = DataLoader(
        train_ds, batch_size=runtime.recommended_batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=runtime.recommended_batch_size, shuffle=False, num_workers=num_workers
    )

    model = SpatialAccidentNet(
        num_classes=int(m_cfg.get("num_classes", 2)),
        dropout=float(m_cfg.get("dropout", 0.25)),
        pretrained=bool(m_cfg.get("pretrained", True)),
    ).to(runtime.device)

    class_weights = train_ds.class_weights().to(runtime.device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights, label_smoothing=float(t_cfg.get("label_smoothing", 0.05))
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg.get("learning_rate", 5e-4)),
        weight_decay=float(t_cfg.get("weight_decay", 2e-4)),
    )

    epochs = int(epochs_override if epochs_override is not None else t_cfg.get("epochs", 15))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=runtime.use_amp)

    start_epoch = 1
    best_score = (-1.0, -1.0)
    best_epoch = 1
    best_threshold = 0.5
    history: list[dict[str, Any]] = []
    stale_epochs = 0
    patience = int(t_cfg.get("patience", 5))
    grad_accum = max(int(t_cfg.get("grad_accum_steps", 1)), runtime.recommended_grad_accum)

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
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        correct = 0
        total = 0

        for step, (images, targets, _) in enumerate(train_loader, start=1):
            images = images.to(runtime.device)
            targets = targets.to(runtime.device)

            with torch.amp.autocast("cuda", enabled=runtime.use_amp):
                logits = model(images)
                loss = criterion(logits, targets) / grad_accum

            scaler.scale(loss).backward()
            if step % grad_accum == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss.item()) * grad_accum * len(targets)
            preds = logits.argmax(dim=1)
            correct += int((preds == targets).sum().item())
            total += len(targets)

        scheduler.step()

        val_labels, val_probs = predict_loader(model, val_loader, runtime.device)
        cal_thr, val_cal_metrics = select_best_threshold(val_labels, val_probs)
        val_default_metrics = compute_binary_metrics(val_labels, val_probs, threshold=0.5)

        epoch_record = {
            "epoch": epoch,
            "seconds": round(time.monotonic() - t0, 2),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": running_loss / max(total, 1),
            "train_acc": correct / max(total, 1),
            "val_default": val_default_metrics,
            "val_calibrated": val_cal_metrics,
        }
        history.append(epoch_record)

        score = (
            float(val_cal_metrics["macro_f1"]),
            float(val_cal_metrics["roc_auc"] or 0.0),
        )
        common_meta = {
            "epoch": epoch,
            "best_epoch": best_epoch,
            "best_score": list(best_score),
            "image_size": image_size,
            "dropout": float(m_cfg.get("dropout", 0.25)),
            "calibrated_threshold": cal_thr,
            "val_metrics": val_cal_metrics,
            "device_trained_on": runtime.device,
        }

        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_threshold = cal_thr
            stale_epochs = 0
            common_meta["best_epoch"] = best_epoch
            common_meta["best_score"] = list(best_score)
            save_spatial_checkpoint(output_path, model, common_meta, optimizer_state=optimizer.state_dict())
            save_spatial_checkpoint(reports_dir / "best.pt", model, common_meta, optimizer_state=optimizer.state_dict())
        else:
            stale_epochs += 1

        save_spatial_checkpoint(reports_dir / "last.pt", model, common_meta, optimizer_state=optimizer.state_dict())

        if stale_epochs >= patience:
            break

    summary = {
        "output": str(output_path),
        "device": runtime.device,
        "batch_size": runtime.recommended_batch_size,
        "grad_accum_steps": grad_accum,
        "best_epoch": best_epoch,
        "best_calibrated_threshold": best_threshold,
        "best_val_macro_f1": best_score[0],
        "best_val_roc_auc": best_score[1],
        "history": history,
    }
    (reports_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train NexGuard spatial accident model")
    parser.add_argument("--config", default="configs/spatial.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--resume", default=None, help="Path to checkpoint for recovery")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    summary = train_spatial(
        cfg,
        epochs_override=args.epochs,
        batch_override=args.batch_size,
        device_override=args.device,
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
