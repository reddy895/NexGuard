"""Per-track vehicle damage assessment with crop caching and honest UNKNOWN fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from ai_engine.config import resolve_device
from training.damage_model import DAMAGE_CLASSES, VehicleDamageNet, load_damage_checkpoint
from training.spatial_dataset import IMAGENET_MEAN, IMAGENET_STD

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DamageResult:
    """Damage classification result for a single tracked vehicle."""

    assessment: str  # One of DAMAGE_CLASSES or "UNKNOWN"
    confidence: float
    overlay_status: str  # DETECTED | NONE | UNDER REVIEW
    model_available: bool


class DamageAssessor:
    """Classifies cropped accident-involved vehicles using an optional trained damage model.

    If no trained damage checkpoint is present, explicitly reports `UNKNOWN` (overlay `UNDER REVIEW`)
    rather than fabricating a severity classification from collision cues.
    """

    def __init__(
        self,
        model_path: str | Path | None = "models/vehicle_damage.pt",
        device: str = "auto",
        assess_interval_frames: int = 10,
        uncertainty_threshold: float = 0.45,
        model: VehicleDamageNet | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.device = resolve_device(device)
        self.assess_interval_frames = max(1, assess_interval_frames)
        self.uncertainty_threshold = uncertainty_threshold
        self._model: VehicleDamageNet | None = model
        self._class_names: list[str] = list(DAMAGE_CLASSES)
        self._image_size = 224
        self._loaded_attempted = model is not None
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)

        # Per-track cache: track_id -> (frame_idx, DamageResult)
        self._cache: dict[int, tuple[int, DamageResult]] = {}

    @property
    def is_model_available(self) -> bool:
        return self._model is not None

    def load(self) -> bool:
        if self._loaded_attempted:
            return self._model is not None
        self._loaded_attempted = True
        if self.model_path is None or not self.model_path.exists():
            logger.info(
                "No trained vehicle damage checkpoint found at %s; damage assessment will report UNKNOWN.",
                self.model_path,
            )
            return False
        try:
            model, ckpt = load_damage_checkpoint(self.model_path, device=self.device)
            self._model = model
            self._class_names = list(ckpt.get("class_names", DAMAGE_CLASSES))
            self._image_size = int(ckpt.get("meta", {}).get("image_size", 224))
            return True
        except Exception as exc:
            logger.warning("Failed to load damage checkpoint %s: %s; falling back to UNKNOWN", self.model_path, exc)
            self._model = None
            return False

    def reset(self) -> None:
        self._cache.clear()

    def clear_track(self, track_id: int) -> None:
        self._cache.pop(track_id, None)

    @staticmethod
    def _to_overlay_status(assessment: str) -> str:
        if assessment in {"Minor visible damage", "Major visible damage", "Severe visible damage"}:
            return "DETECTED"
        if assessment == "No visible damage":
            return "NONE"
        return "UNDER REVIEW"

    @torch.inference_mode()
    def assess_crop(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[float, float, float, float],
        track_id: int,
        frame_index: int,
        force: bool = False,
    ) -> DamageResult:
        """Assess damage on a single vehicle crop, using per-track frame throttling."""
        if not self._loaded_attempted:
            self.load()

        cached = self._cache.get(track_id)
        if not force and cached is not None:
            last_frame, last_result = cached
            if (frame_index - last_frame) < self.assess_interval_frames:
                return last_result

        if self._model is None:
            res = DamageResult(
                assessment="UNKNOWN",
                confidence=0.0,
                overlay_status="UNDER REVIEW",
                model_available=False,
            )
            self._cache[track_id] = (frame_index, res)
            return res

        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 1, int(round(bbox[0]))))
        y1 = max(0, min(h - 1, int(round(bbox[1]))))
        x2 = max(0, min(w, int(round(bbox[2]))))
        y2 = max(0, min(h, int(round(bbox[3]))))
        if (x2 - x1) < 16 or (y2 - y1) < 16:
            res = DamageResult(
                assessment="Uncertain damage",
                confidence=0.0,
                overlay_status="UNDER REVIEW",
                model_available=True,
            )
            self._cache[track_id] = (frame_index, res)
            return res

        crop = frame_bgr[y1:y2, x1:x2]
        if crop.size == 0:
            res = DamageResult(
                assessment="Uncertain damage",
                confidence=0.0,
                overlay_status="UNDER REVIEW",
                model_available=True,
            )
            self._cache[track_id] = (frame_index, res)
            return res
        resized = cv2.resize(crop, (self._image_size, self._image_size), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        tensor = (
            torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device=self.device, dtype=torch.float32).div_(255.0)
        )
        tensor = (tensor - self._mean).div_(self._std)

        try:
            probs = torch.softmax(self._model(tensor), dim=1)[0]
        except RuntimeError as exc:
            if str(self.device).startswith("cuda"):
                logger.warning("Damage assessor CUDA failure (%s); falling back to CPU.", exc)
                self.device = "cpu"
                self._model = self._model.to("cpu")
                self._mean = self._mean.to("cpu")
                self._std = self._std.to("cpu")
                probs = torch.softmax(self._model(tensor.to("cpu")), dim=1)[0]
            else:
                raise
        best_idx = int(torch.argmax(probs).item())
        best_prob = float(probs[best_idx].item())
        label = self._class_names[best_idx] if best_idx < len(self._class_names) else "Uncertain damage"
        if best_prob < self.uncertainty_threshold:
            label = "Uncertain damage"

        res = DamageResult(
            assessment=label,
            confidence=round(best_prob, 4),
            overlay_status=self._to_overlay_status(label),
            model_available=True,
        )
        self._cache[track_id] = (frame_index, res)
        return res

    def describe_damage_source(self) -> str:
        """Report transparently whether damage classification uses a trained model or UNKNOWN fallback."""
        if self._model is not None and self.model_path is not None:
            return f"trained_model:{self.model_path.name}"
        return "UNKNOWN (no trained vehicle_damage checkpoint loaded)"
