"""Temporal accident classifier: attention-pooled GRU over frame embeddings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

CHECKPOINT_VERSION = 1


class TemporalAccidentNet(nn.Module):
    def __init__(
        self,
        input_dim: int = 576,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.2,
        num_classes: int = 2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        directions = 2 if bidirectional else 1
        self.input_norm = nn.LayerNorm(input_dim)
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.attention = nn.Linear(hidden_dim * directions, 1)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * directions, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.dim() != 3:
            raise ValueError(f"expected (batch, window, dim) features, got {tuple(features.shape)}")
        x = self.input_norm(features)
        sequence, _ = self.gru(x)
        weights = torch.softmax(self.attention(sequence), dim=1)
        pooled = torch.sum(sequence * weights, dim=1)
        return self.classifier(pooled)


def build_temporal_model(
    input_dim: int = 576,
    hidden_dim: int = 128,
    num_layers: int = 1,
    dropout: float = 0.2,
    num_classes: int = 2,
    bidirectional: bool = False,
) -> TemporalAccidentNet:
    return TemporalAccidentNet(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        num_classes=num_classes,
        bidirectional=bidirectional,
    )


def save_temporal_checkpoint(path: str | Path, model: nn.Module, metadata: dict[str, Any]) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "input_dim": int(getattr(model, "input_dim", metadata.get("input_dim", 576))),
        "window": int(metadata.get("window", 12)),
        "class_names": list(metadata.get("class_names", ["Non Accident", "Accident"])),
        "metadata": metadata,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, destination)
    return destination


def load_temporal_checkpoint(
    path: str | Path,
    device: str = "cpu",
    input_dim: int | None = None,
) -> tuple[TemporalAccidentNet, dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"temporal checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"failed to read temporal checkpoint {checkpoint_path}: {exc}") from exc
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise RuntimeError(f"{checkpoint_path} is not a NexGuard temporal checkpoint")
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise RuntimeError(f"unsupported temporal checkpoint version {payload.get('checkpoint_version')!r}")
    metadata = dict(payload.get("metadata") or {})
    stored_dim = int(payload.get("input_dim", metadata.get("input_dim", 576)))
    if input_dim is not None and int(input_dim) != stored_dim:
        raise RuntimeError(
            f"temporal model expects {stored_dim}-d embeddings but spatial backbone produced {input_dim}-d"
        )
    model = build_temporal_model(
        input_dim=stored_dim,
        hidden_dim=int(metadata.get("hidden_dim", 128)),
        num_layers=int(metadata.get("num_layers", 1)),
        dropout=float(metadata.get("dropout", 0.2)),
        num_classes=int(metadata.get("num_classes", 2)),
        bidirectional=bool(metadata.get("bidirectional", False)),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    model.eval()
    metadata.setdefault("window", int(payload.get("window", 12)))
    metadata.setdefault("class_names", payload.get("class_names", ["Non Accident", "Accident"]))
    metadata["input_dim"] = stored_dim
    return model, metadata
