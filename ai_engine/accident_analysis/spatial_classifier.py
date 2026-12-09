"""Local inference wrapper for the trained spatial accident classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image

from training.spatial_dataset import build_transforms
from training.spatial_model import load_spatial_checkpoint


class ModelUnavailableError(RuntimeError):
    """Raised when a real model cannot be loaded; never silently ignored."""


class SpatialAccidentClassifier:
    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cpu",
        threshold: float = 0.65,
        image_size: int | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        self.threshold = float(threshold)
        try:
            self.model, self.metadata = load_spatial_checkpoint(self.checkpoint, device=str(self.device))
        except Exception as exc:
            raise ModelUnavailableError(str(exc)) from exc
        self.image_size = int(image_size or self.metadata.get("image_size", 224))
        self.transform = build_transforms(self.image_size, train=False)
        self.class_names = list(self.metadata.get("class_names", ["Non Accident", "Accident"]))
        self.loaded = True

    def status(self) -> dict:
        return {
            "loaded": self.loaded,
            "checkpoint": str(self.checkpoint),
            "device": str(self.device),
            "architecture": self.metadata.get("architecture", "unknown"),
            "image_size": self.image_size,
            "checkpoint_epoch": self.metadata.get("epoch"),
            "threshold": self.threshold,
            "class_names": self.class_names,
        }

    def _tensor(self, frame_bgr: np.ndarray) -> torch.Tensor:
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("empty frame passed to spatial classifier")
        rgb = frame_bgr[:, :, ::-1]
        image = Image.fromarray(rgb)
        return self.transform(image)

    @torch.no_grad()
    def predict(self, frame_bgr: np.ndarray) -> dict:
        tensor = self._tensor(frame_bgr).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probabilities = torch.softmax(logits.float(), dim=1)[0].cpu().tolist()
        accident_probability = float(probabilities[1])
        return {
            "accident_probability": accident_probability,
            "normal_probability": float(probabilities[0]),
            "label": int(accident_probability >= self.threshold),
            "probabilities": probabilities,
        }

    @torch.no_grad()
    def predict_batch(self, frames: Iterable[np.ndarray]) -> list[dict]:
        tensors = [self._tensor(frame) for frame in frames]
        if not tensors:
            return []
        batch = torch.stack(tensors).to(self.device)
        logits = self.model(batch)
        probabilities = torch.softmax(logits.float(), dim=1).cpu()
        results = []
        for row in probabilities:
            accident_probability = float(row[1])
            results.append(
                {
                    "accident_probability": accident_probability,
                    "normal_probability": float(row[0]),
                    "label": int(accident_probability >= self.threshold),
                    "probabilities": row.tolist(),
                }
            )
        return results


    @torch.no_grad()
    def analyze(self, frame_bgr: np.ndarray) -> dict:
        """Single forward pass returning probabilities plus the backbone embedding."""
        tensor = self._tensor(frame_bgr).unsqueeze(0).to(self.device)
        features = self.model.forward_features(tensor)
        logits = self.model.classifier(features)
        probabilities = torch.softmax(logits.float(), dim=1)[0].cpu().tolist()
        accident_probability = float(probabilities[1])
        return {
            "accident_probability": accident_probability,
            "normal_probability": float(probabilities[0]),
            "label": int(accident_probability >= self.threshold),
            "probabilities": probabilities,
            "embedding": features.float().cpu().numpy()[0],
        }

    @torch.no_grad()
    def embed(self, frame_bgr: np.ndarray) -> np.ndarray:
        tensor = self._tensor(frame_bgr).unsqueeze(0).to(self.device)
        features = self.model.forward_features(tensor)
        return features.float().cpu().numpy()[0]

    @torch.no_grad()
    def embed_batch(self, frames: Iterable[np.ndarray]) -> np.ndarray:
        tensors = [self._tensor(frame) for frame in frames]
        if not tensors:
            return np.zeros((0, int(self.model.feature_dim)), dtype=np.float32)
        batch = torch.stack(tensors).to(self.device)
        features = self.model.forward_features(batch)
        return features.float().cpu().numpy()
