"""Spatial frame dataset and transforms for real CCTV accident frames."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ("Non Accident", "Accident")


def build_transforms(image_size: int = 224, train: bool = False) -> Callable:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.03),
                transforms.RandomRotation(degrees=4),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class SpatialFrameDataset(Dataset):
    def __init__(
        self,
        manifest: dict,
        split: str,
        data_root: str | Path,
        image_size: int = 224,
        train: bool = False,
    ) -> None:
        if split not in manifest.get("records", {}):
            raise KeyError(f"split {split!r} missing from manifest")
        self.records = manifest["records"][split]
        self.data_root = Path(data_root)
        self.transform = build_transforms(image_size, train=train)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        path = self.data_root / record["path"]
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
        except Exception as exc:
            raise RuntimeError(f"failed to load frame {path}: {exc}") from exc
        return {
            "image": self.transform(rgb),
            "label": torch.tensor(int(record["label"]), dtype=torch.long),
            "source": record["source"],
            "path": record["path"],
            "frame_index": record.get("frame_index"),
        }


def class_counts(manifest: dict, split: str = "train") -> Counter:
    counts: Counter = Counter()
    for record in manifest["records"][split]:
        counts[int(record["label"])] += 1
    return counts


def class_weights(manifest: dict, split: str = "train") -> torch.Tensor:
    counts = class_counts(manifest, split)
    total = sum(counts.values()) or 1
    weights = []
    for label in range(len(CLASS_NAMES)):
        count = counts.get(label, 0)
        weights.append(total / (len(CLASS_NAMES) * count) if count else 0.0)
    return torch.tensor(weights, dtype=torch.float32)


def make_loader(
    manifest: dict,
    split: str,
    data_root: str | Path,
    image_size: int = 224,
    train: bool = False,
    batch_size: int = 32,
    workers: int = 2,
    seed: int = 42,
) -> DataLoader:
    dataset = SpatialFrameDataset(manifest, split, data_root, image_size, train=train)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        persistent_workers=workers > 0,
        generator=generator,
    )
