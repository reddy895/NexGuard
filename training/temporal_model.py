"""Attention-pooled GRU temporal accident classifier and checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class TemporalAccidentGRU(nn.Module):
    """Classifies ordered frame embedding sequences [B, T, D] into Non-Accident vs Accident."""

    def __init__(
        self,
        input_dim: int = 576,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.25,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.bidirectional = bidirectional

        self.norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        feat_dim = hidden_dim * (2 if bidirectional else 1)
        self.attn = nn.Linear(feat_dim, 1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(64, 2),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        x = self.norm(seq)
        out, _ = self.gru(x)  # [B, T, feat_dim]
        weights = torch.softmax(self.attn(out), dim=1)  # [B, T, 1]
        attn_pooled = torch.sum(out * weights, dim=1)
        last_step = out[:, -1, :]
        fused = torch.cat([attn_pooled, last_step], dim=1)
        return self.classifier(fused)


def save_temporal_checkpoint(
    path: str | Path,
    model: TemporalAccidentGRU,
    meta: dict[str, Any],
    optimizer_state: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint_version": 2,
        "architecture": "temporal_attention_gru",
        "model_config": {
            "input_dim": model.input_dim,
            "hidden_dim": model.hidden_dim,
            "num_layers": model.num_layers,
            "dropout": model.dropout_rate,
            "bidirectional": model.bidirectional,
        },
        "class_names": ["Non Accident", "Accident"],
        "state_dict": model.state_dict(),
        "meta": meta,
    }
    if optimizer_state is not None:
        payload["optimizer_state_dict"] = optimizer_state
    torch.save(payload, out)
    return out


def load_temporal_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> tuple[TemporalAccidentGRU, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    model = TemporalAccidentGRU(
        input_dim=int(cfg["input_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        num_layers=int(cfg["num_layers"]),
        dropout=float(cfg["dropout"]),
        bidirectional=bool(cfg["bidirectional"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
