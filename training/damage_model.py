"""MobileNetV3-Small vehicle crop damage classifier and checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

DAMAGE_CLASSES: tuple[str, ...] = (
    "No visible damage",
    "Minor visible damage",
    "Major visible damage",
    "Severe visible damage",
    "Uncertain damage",
)


class VehicleDamageNet(nn.Module):
    """5-class vehicle crop damage severity classifier."""

    def __init__(self, num_classes: int = len(DAMAGE_CLASSES), dropout: float = 0.25, pretrained: bool = True) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        try:
            backbone = mobilenet_v3_small(weights=weights)
        except Exception:
            backbone = mobilenet_v3_small(weights=None)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(576, 128),
            nn.Hardswish(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


def save_damage_checkpoint(path: str | Path, model: VehicleDamageNet, meta: dict[str, Any] | None = None) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "checkpoint_version": 1,
            "architecture": "mobilenet_v3_small_damage",
            "class_names": list(DAMAGE_CLASSES),
            "state_dict": model.state_dict(),
            "meta": meta or {"image_size": 224, "dropout": 0.25},
        },
        out,
    )
    return out


def load_damage_checkpoint(path: str | Path, device: str = "cpu") -> tuple[VehicleDamageNet, dict[str, Any]]:
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    meta = ckpt.get("meta", {})
    class_names = ckpt.get("class_names", list(DAMAGE_CLASSES))
    model = VehicleDamageNet(
        num_classes=len(class_names),
        dropout=float(meta.get("dropout", 0.25)),
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt
