"""PyTorch Dataset and transforms for spatial CCTV accident classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(image_size: int = 224, train: bool = False) -> transforms.Compose:
    if train:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
                transforms.RandomAffine(degrees=6, translate=(0.04, 0.04), scale=(0.95, 1.05)),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class SpatialFrameDataset(Dataset[tuple[torch.Tensor, int, str]]):
    """Frame dataset loaded from a source-grouped splits.json manifest."""

    def __init__(
        self,
        manifest_path: str | Path,
        split: str = "train",
        image_size: int = 224,
        train: bool | None = None,
    ) -> None:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        if split not in manifest["splits"]:
            raise ValueError(f"Split {split!r} not found in {manifest_path}")
        self.records: list[dict[str, Any]] = manifest["splits"][split]
        is_train = (split == "train") if train is None else train
        self.transform = build_transforms(image_size=image_size, train=is_train)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        rec = self.records[idx]
        with Image.open(rec["abs_path"]) as img:
            rgb = img.convert("RGB")
            tensor = self.transform(rgb)
        return tensor, int(rec["label"]), str(rec["source_id"])

    def class_weights(self) -> torch.Tensor:
        counts = [0, 0]
        for rec in self.records:
            counts[int(rec["label"])] += 1
        total = max(sum(counts), 1)
        weights = [total / (2.0 * max(c, 1)) for c in counts]
        return torch.tensor(weights, dtype=torch.float32)
