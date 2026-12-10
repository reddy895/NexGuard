"""Temporal sequence dataset and spatial embedding cache builder."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset

from training.spatial_dataset import build_transforms
from training.spatial_model import SpatialAccidentNet


@torch.no_grad()
def build_embedding_cache(
    sequences_path: str | Path,
    spatial_model: SpatialAccidentNet,
    cache_path: str | Path,
    image_size: int = 224,
    device: str = "cpu",
    batch_size: int = 32,
) -> dict[str, torch.Tensor]:
    """Extract and cache 576-d spatial embeddings for every unique frame in sequences.jsonl."""
    spatial_model.eval()
    spatial_model.to(device)
    transform = build_transforms(image_size=image_size, train=False)

    unique_paths: list[str] = []
    seen: set[str] = set()
    for line in Path(sequences_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        for p in rec["paths"]:
            if p not in seen:
                seen.add(p)
                unique_paths.append(p)

    embeddings: dict[str, torch.Tensor] = {}
    for start in range(0, len(unique_paths), batch_size):
        batch_paths = unique_paths[start : start + batch_size]
        tensors = []
        for p in batch_paths:
            with Image.open(p) as img:
                tensors.append(transform(img.convert("RGB")))
        batch_tensor = torch.stack(tensors, dim=0).to(device)
        feats = spatial_model.extract_features(batch_tensor).cpu()
        for p, feat in zip(batch_paths, feats):
            embeddings[p] = feat

    out = Path(cache_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, out)
    return embeddings


class TemporalSequenceDataset(Dataset[tuple[torch.Tensor, int, str]]):
    """Dataset of [T, D] spatial embedding sequences grouped by split."""

    def __init__(
        self,
        sequences_path: str | Path,
        embeddings: dict[str, torch.Tensor],
        split: str = "train",
    ) -> None:
        self.records: list[dict[str, Any]] = []
        for line in Path(sequences_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["split"] == split:
                self.records.append(rec)
        if not self.records:
            raise ValueError(f"No temporal sequences found for split {split!r}")
        self.embeddings = embeddings

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        rec = self.records[idx]
        seq = torch.stack([self.embeddings[p] for p in rec["paths"]], dim=0)
        return seq.float(), int(rec["label"]), str(rec["source_id"])

    def class_weights(self) -> torch.Tensor:
        counts = [0, 0]
        for rec in self.records:
            counts[int(rec["label"])] += 1
        total = max(sum(counts), 1)
        return torch.tensor([total / (2.0 * max(c, 1)) for c in counts], dtype=torch.float32)
