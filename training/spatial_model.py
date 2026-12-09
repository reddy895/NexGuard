"""Spatial accident classifier built on a fine-tuned MobileNetV3 backbone."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .spatial_dataset import CLASS_NAMES

CHECKPOINT_VERSION = 1
SUPPORTED_ARCHITECTURES = ("mobilenet_v3_small",)


class AccidentSpatialNet(nn.Module):
    def __init__(self, num_classes: int = 2, dropout: float = 0.2, pretrained: bool = False) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        feature_dim = backbone.classifier[0].in_features
        self.feature_dim = feature_dim
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x))


def build_spatial_model(
    architecture: str = "mobilenet_v3_small",
    num_classes: int = 2,
    dropout: float = 0.2,
    pretrained: bool = False,
) -> AccidentSpatialNet:
    if architecture not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"unsupported architecture {architecture!r}; choose from {SUPPORTED_ARCHITECTURES}"
        )
    return AccidentSpatialNet(num_classes=num_classes, dropout=dropout, pretrained=pretrained)


def inference_transform(image_size: int = 224):
    from .spatial_dataset import build_transforms

    return build_transforms(image_size, train=False)


def save_spatial_checkpoint(
    path: str | Path,
    model: nn.Module,
    metadata: dict[str, Any],
) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "architecture": metadata.get("architecture", "mobilenet_v3_small"),
        "num_classes": metadata.get("num_classes", len(CLASS_NAMES)),
        "class_names": list(metadata.get("class_names", CLASS_NAMES)),
        "image_size": metadata.get("image_size", 224),
        "metadata": metadata,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    torch.save(payload, destination)
    return destination


def load_spatial_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> tuple[AccidentSpatialNet, dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"spatial checkpoint not found: {checkpoint_path}")
    try:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"failed to read spatial checkpoint {checkpoint_path}: {exc}") from exc
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise RuntimeError(f"{checkpoint_path} is not a NexGuard spatial checkpoint")
    if payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise RuntimeError(
            f"unsupported checkpoint version {payload.get('checkpoint_version')!r} "
            f"(expected {CHECKPOINT_VERSION})"
        )
    metadata = payload.get("metadata") or {}
    model = build_spatial_model(
        architecture=payload.get("architecture", "mobilenet_v3_small"),
        num_classes=int(payload.get("num_classes", 2)),
        dropout=float(metadata.get("dropout", 0.2)),
        pretrained=False,
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device)
    model.eval()
    metadata = dict(metadata)
    metadata.setdefault("class_names", payload.get("class_names", list(CLASS_NAMES)))
    metadata.setdefault("image_size", payload.get("image_size", 224))
    return model, metadata
