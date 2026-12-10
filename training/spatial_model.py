"""MobileNetV3-Small spatial accident classifier and versioned checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class SpatialAccidentNet(nn.Module):
    """Spatial frame accident classifier outputting 2-class logits and 576-d embeddings."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.25, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        try:
            backbone = mobilenet_v3_small(weights=weights)
        except Exception:
            # Offline fallback if pretrained weights cannot be fetched
            backbone = mobilenet_v3_small(weights=None)

        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.embedding_dim = 576
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.embedding_dim, 128),
            nn.Hardswish(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.extract_features(x)
        return self.head(emb)


def save_spatial_checkpoint(
    path: str | Path,
    model: SpatialAccidentNet,
    meta: dict[str, Any],
    optimizer_state: dict[str, Any] | None = None,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "checkpoint_version": 2,
        "architecture": "mobilenet_v3_small",
        "embedding_dim": model.embedding_dim,
        "class_names": ["Non Accident", "Accident"],
        "state_dict": model.state_dict(),
        "meta": meta,
    }
    if optimizer_state is not None:
        payload["optimizer_state_dict"] = optimizer_state
    torch.save(payload, out)
    return out


def load_spatial_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> tuple[SpatialAccidentNet, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    meta = ckpt.get("meta", {})
    dropout = float(meta.get("dropout", 0.25))
    model = SpatialAccidentNet(num_classes=2, dropout=dropout, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
