"""Temporal sequence dataset and embedding cache for the GRU classifier.

Embeddings are produced by the *trained spatial backbone* over each ordered
window, then cached to disk. This keeps temporal training fast while still using
real consecutive CCTV frames.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .runtime import seed_everything
from .spatial_dataset import build_transforms
from .spatial_model import load_spatial_checkpoint


def _checkpoint_fingerprint(path: str | Path) -> str:
    path = Path(path)
    stat = path.stat()
    return hashlib.sha256(f"{path.resolve()}:{stat.st_size}:{int(stat.st_mtime)}".encode()).hexdigest()[:16]


def cache_path_for(cache_dir: str | Path, split: str, window: int, checkpoint: str | Path) -> Path:
    return Path(cache_dir) / f"{split}_w{window}_{_checkpoint_fingerprint(checkpoint)}.npz"


def build_embedding_cache(
    sequences: Sequence[dict],
    data_root: str | Path,
    spatial_checkpoint: str | Path,
    output: str | Path,
    split: str | None = None,
    batch_size: int = 16,
    device: str = "cpu",
    image_size: int | None = None,
) -> Path:
    selected = [s for s in sequences if split is None or s["split"] == split]
    if not selected:
        raise ValueError(f"no sequences to embed for split {split!r}")
    windows = {len(s["frames"]) for s in selected}
    if len(windows) != 1:
        raise ValueError(f"all sequences must share one window length, found {sorted(windows)}")
    window = windows.pop()

    model, metadata = load_spatial_checkpoint(spatial_checkpoint, device=device)
    model.eval()
    transform = build_transforms(int(image_size or metadata.get("image_size", 224)), train=False)
    data_root = Path(data_root)

    embeddings: list[np.ndarray] = []
    labels: list[int] = []
    sources: list[str] = []
    centers: list[int] = []
    paths: list[str] = []

    with torch.no_grad():
        for start in range(0, len(selected), batch_size):
            chunk = selected[start : start + batch_size]
            tensors = []
            for sequence in chunk:
                frame_tensors = []
                for relative in sequence["frames"]:
                    image_path = data_root / relative
                    try:
                        with Image.open(image_path) as image:
                            frame_tensors.append(transform(image.convert("RGB")))
                    except Exception as exc:
                        raise RuntimeError(f"failed to load {image_path}: {exc}") from exc
                tensors.append(torch.stack(frame_tensors))
            batch = torch.stack(tensors).to(device)
            flat = batch.reshape(-1, 3, batch.shape[-2], batch.shape[-1])
            features = model.forward_features(flat).reshape(len(chunk), window, -1).float().cpu().numpy()
            embeddings.append(features)
            for sequence in chunk:
                labels.append(int(sequence["label"]))
                sources.append(sequence["source"])
                centers.append(int(sequence["center_index_in_source"]))
                paths.append(sequence["center_path"])

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        X=np.concatenate(embeddings, axis=0).astype(np.float32),
        y=np.asarray(labels, dtype=np.int64),
        sources=np.asarray(sources, dtype=object),
        centers=np.asarray(centers, dtype=np.int64),
        paths=np.asarray(paths, dtype=object),
        meta=np.asarray(
            [
                json.dumps(
                    {
                        "window": window,
                        "split": split,
                        "count": len(labels),
                        "spatial_checkpoint": str(spatial_checkpoint),
                        "spatial_fingerprint": _checkpoint_fingerprint(spatial_checkpoint),
                    }
                )
            ],
            dtype=object,
        ),
    )
    return output


class TemporalFeatureDataset(Dataset):
    def __init__(self, cache_file: str | Path) -> None:
        payload = np.load(cache_file, allow_pickle=True)
        self.X = payload["X"].astype(np.float32)
        self.y = payload["y"].astype(np.int64)
        self.sources = payload["sources"].astype(str)
        self.centers = payload["centers"].astype(np.int64)
        self.paths = payload["paths"].astype(str)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, index: int) -> dict:
        return {
            "features": torch.from_numpy(self.X[index]),
            "label": torch.tensor(int(self.y[index]), dtype=torch.long),
            "source": str(self.sources[index]),
            "path": str(self.paths[index]),
        }


def make_temporal_loader(
    cache_file: str | Path,
    batch_size: int = 32,
    train: bool = False,
    seed: int = 42,
) -> DataLoader:
    dataset = TemporalFeatureDataset(cache_file)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=0,
        generator=generator,
    )


def load_cache_metadata(cache_file: str | Path) -> dict:
    payload = np.load(cache_file, allow_pickle=True)
    return json.loads(str(payload["meta"][0]))


def class_weights_from_cache(cache_file: str | Path) -> torch.Tensor:
    payload = np.load(cache_file, allow_pickle=True)
    labels = payload["y"].astype(int)
    counts = np.bincount(labels, minlength=2)
    total = counts.sum()
    weights = [total / (2 * c) if c else 0.0 for c in counts]
    return torch.tensor(weights, dtype=torch.float32)
