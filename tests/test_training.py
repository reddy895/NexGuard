"""Tests for spatial/temporal models, metrics, low-VRAM sizing, and checkpoint recovery."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from training.metrics import compute_binary_metrics, select_best_threshold
from training.runtime import select_training_runtime
from training.spatial_model import SpatialAccidentNet, load_spatial_checkpoint, save_spatial_checkpoint
from training.temporal_model import TemporalAccidentGRU, load_temporal_checkpoint, save_temporal_checkpoint
from training.train import train_spatial


def test_runtime_low_vram_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="RTX 2050", total_memory=4096 * 1024 * 1024),
    )
    prof = select_training_runtime("auto", 0)
    assert prof.device == "cuda"
    assert prof.recommended_batch_size == 16
    assert prof.recommended_grad_accum == 2

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu_prof = select_training_runtime("cuda", 0)
    assert cpu_prof.device == "cpu"
    assert cpu_prof.use_amp is False


def test_spatial_and_temporal_checkpoint_roundtrip(tmp_path: Path) -> None:
    spatial = SpatialAccidentNet(pretrained=False)
    spatial.eval()
    x = torch.randn(2, 3, 224, 224)
    emb = spatial.extract_features(x)
    assert emb.shape == (2, 576)
    logits = spatial(x)
    assert logits.shape == (2, 2)

    sp_path = save_spatial_checkpoint(tmp_path / "sp.pt", spatial, {"epoch": 3, "dropout": 0.25})
    loaded_sp, ckpt = load_spatial_checkpoint(sp_path, device="cpu")
    assert ckpt["meta"]["epoch"] == 3
    assert torch.allclose(loaded_sp(x), logits, atol=1e-5)

    temporal = TemporalAccidentGRU(input_dim=576, hidden_dim=32)
    temporal.eval()
    seq = torch.randn(2, 6, 576)
    t_logits = temporal(seq)
    assert t_logits.shape == (2, 2)

    tm_path = save_temporal_checkpoint(tmp_path / "tm.pt", temporal, {"epoch": 5})
    loaded_tm, t_ckpt = load_temporal_checkpoint(tm_path, device="cpu")
    assert t_ckpt["meta"]["epoch"] == 5
    assert torch.allclose(loaded_tm(seq), t_logits, atol=1e-5)


def test_metrics_and_threshold_calibration() -> None:
    labels = [0, 0, 0, 1, 1, 1]
    probs = [0.1, 0.2, 0.35, 0.70, 0.85, 0.92]
    thr, metrics = select_best_threshold(labels, probs)
    assert 0.35 <= thr <= 0.70
    assert metrics["macro_f1"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert compute_binary_metrics(labels, probs, threshold=0.5)["accuracy"] == 1.0


def test_spatial_train_and_checkpoint_recovery(tmp_path: Path) -> None:
    records = {"train": [], "val": []}
    for split in ("train", "val"):
        for idx in range(4):
            lbl = idx % 2
            img_path = tmp_path / f"{split}_{idx}.jpg"
            arr = np.full((64, 64, 3), 200 if lbl == 1 else 30, dtype=np.uint8)
            Image.fromarray(arr).save(img_path)
            records[split].append(
                {
                    "abs_path": str(img_path),
                    "rel_path": img_path.name,
                    "source_id": f"{split}_src_{idx}",
                    "frame_index": idx,
                    "label": lbl,
                    "label_name": "Accident" if lbl else "Non Accident",
                }
            )
    manifest = tmp_path / "splits.json"
    manifest.write_text(json.dumps({"splits": records}), encoding="utf-8")

    cfg = {
        "manifest": str(manifest),
        "output": str(tmp_path / "accident_spatial.pt"),
        "reports_dir": str(tmp_path / "reports"),
        "device": "cpu",
        "model": {"pretrained": False, "image_size": 64, "num_classes": 2, "dropout": 0.1},
        "training": {"epochs": 1, "batch_size": 2, "learning_rate": 1e-3, "patience": 3, "seed": 42},
    }
    s1 = train_spatial(cfg)
    assert Path(s1["output"]).exists()
    last_pt = Path(cfg["reports_dir"]) / "last.pt"
    assert last_pt.exists()

    s2 = train_spatial(cfg, epochs_override=2, resume_path=last_pt)
    assert len(s2["history"]) == 1
    assert s2["history"][0]["epoch"] == 2
