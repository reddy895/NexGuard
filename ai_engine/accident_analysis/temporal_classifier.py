"""Runtime wrapper for the trained temporal GRU accident classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from training.temporal_model import load_temporal_checkpoint

from .spatial_classifier import ModelUnavailableError, SpatialAccidentClassifier


class TemporalAccidentClassifier:
    def __init__(
        self,
        spatial: SpatialAccidentClassifier,
        checkpoint: str | Path,
        device: str = "cpu",
        threshold: float = 0.65,
        window: int = 12,
    ) -> None:
        self.spatial = spatial
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        self.threshold = float(threshold)
        try:
            self.model, self.metadata = load_temporal_checkpoint(
                self.checkpoint,
                device=str(self.device),
                input_dim=int(spatial.model.feature_dim),
            )
        except Exception as exc:
            raise ModelUnavailableError(str(exc)) from exc
        self.window = int(self.metadata.get("window", window))
        if self.window < 2:
            raise ModelUnavailableError(f"invalid temporal window {self.window}")
        self.loaded = True

    def status(self) -> dict:
        return {
            "loaded": self.loaded,
            "checkpoint": str(self.checkpoint),
            "device": str(self.device),
            "window": self.window,
            "input_dim": int(self.model.input_dim),
            "hidden_dim": int(self.model.hidden_dim),
            "checkpoint_epoch": self.metadata.get("epoch"),
            "threshold": self.threshold,
            "best_val_source_macro_f1": self.metadata.get("best_val_source_macro_f1"),
        }

    def _fit_window(self, frames: Sequence[np.ndarray]) -> list[np.ndarray]:
        frames = list(frames)
        if not frames:
            raise ValueError("temporal classifier received no frames")
        if len(frames) >= self.window:
            return frames[-self.window :]
        padded = [frames[0]] * (self.window - len(frames)) + frames
        return padded

    @torch.no_grad()
    def predict(self, frames_bgr: Sequence[np.ndarray]) -> dict:
        window_frames = self._fit_window(frames_bgr)
        embeddings = self.spatial.embed_batch(window_frames)
        return self.predict_embeddings(embeddings)

    @torch.no_grad()
    def predict_embeddings(self, embeddings: np.ndarray) -> dict:
        array = np.asarray(embeddings, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"expected (window, dim) embeddings, got {array.shape}")
        if array.shape[0] < self.window:
            pad = np.repeat(array[:1], self.window - array.shape[0], axis=0)
            array = np.concatenate([pad, array], axis=0)
        array = array[-self.window :]
        tensor = torch.from_numpy(array).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        probabilities = torch.softmax(logits.float(), dim=1)[0].cpu().tolist()
        accident_probability = float(probabilities[1])
        return {
            "accident_probability": accident_probability,
            "normal_probability": float(probabilities[0]),
            "label": int(accident_probability >= self.threshold),
            "probabilities": probabilities,
            "window": self.window,
        }
