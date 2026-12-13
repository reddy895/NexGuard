"""Local YOLO vehicle detector with configurable resolution and CPU/CUDA fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai_engine.config import resolve_device

logger = logging.getLogger(__name__)

DEFAULT_CLASS_NAMES: dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


class DetectorUnavailableError(RuntimeError):
    """Raised when YOLO model weights or ultralytics runtime cannot be loaded."""


@dataclass(frozen=True)
class Detection:
    """Single detected road vehicle bounding box."""

    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def compute_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0.0 else 0.0


class VehicleDetector:
    """Wraps local Ultralytics YOLO inference for vehicle detection."""

    def __init__(
        self,
        weights: str | Path = "models/weights/yolov8n.pt",
        device: str = "auto",
        confidence: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        classes: tuple[int, ...] = (2, 3, 5, 7),
        model_loader: Any = None,
        tracking_low_confidence: float | None = None,
    ) -> None:
        self.weights = Path(weights)
        self.requested_device = device
        self.device = resolve_device(device)
        self.confidence = confidence
        self.tracking_low_confidence = tracking_low_confidence
        self.iou = iou
        self.imgsz = imgsz
        self.classes = list(classes)
        self._model_loader = model_loader
        self._model: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.weights.exists():
            raise DetectorUnavailableError(f"YOLO weights not found: {self.weights}")
        self.device = resolve_device(self.requested_device)
        try:
            if self._model_loader is not None:
                self._model = self._model_loader(str(self.weights))
            else:
                from ultralytics import YOLO

                self._model = YOLO(str(self.weights))
        except Exception as exc:
            raise DetectorUnavailableError(f"Failed to load YOLO weights {self.weights}: {exc}") from exc

    def warmup(self) -> None:
        """Run a tiny dummy forward pass so the first live frame avoids cold-start latency."""
        if self._model is None:
            self.load()
        try:
            dummy = np.zeros((256, 256, 3), dtype=np.uint8)
            self.detect(dummy)
        except Exception as exc:
            logger.debug("Detector warmup skipped: %s", exc)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        if frame is None or frame.size == 0:
            return []
        if self._model is None:
            self.load()

        infer_conf = min(self.confidence, self.tracking_low_confidence) if self.tracking_low_confidence is not None else self.confidence
        try:
            results = self._model.predict(
                source=frame,
                conf=infer_conf,
                iou=self.iou,
                imgsz=self.imgsz,
                classes=self.classes,
                device=self.device,
                verbose=False,
            )
        except RuntimeError as exc:
            if str(self.device).startswith("cuda"):
                logger.warning("CUDA inference error (%s); falling back to CPU.", exc)
                self.device = "cpu"
                results = self._model.predict(
                    source=frame,
                    conf=infer_conf,
                    iou=self.iou,
                    imgsz=self.imgsz,
                    classes=self.classes,
                    device=self.device,
                    verbose=False,
                )
            else:
                raise
        if not results:
            return []
        res = results[0]
        boxes = getattr(res, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        fh, fw = frame.shape[:2]
        names = getattr(res, "names", None) or DEFAULT_CLASS_NAMES
        detections: list[Detection] = []
        xyxy_list = boxes.xyxy.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()

        for coords, conf, cls_raw in zip(xyxy_list, conf_list, cls_list):
            x1 = max(0.0, min(float(fw), float(coords[0])))
            y1 = max(0.0, min(float(fh), float(coords[1])))
            x2 = max(0.0, min(float(fw), float(coords[2])))
            y2 = max(0.0, min(float(fh), float(coords[3])))
            if not (np.isfinite([x1, y1, x2, y2]).all()):
                continue
            if (x2 - x1) < 4.0 or (y2 - y1) < 4.0:
                continue
            cid = int(cls_raw)
            cname = str(names.get(cid, DEFAULT_CLASS_NAMES.get(cid, f"class_{cid}"))) if isinstance(names, dict) else DEFAULT_CLASS_NAMES.get(cid, f"class_{cid}")
            detections.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(conf),
                    class_id=cid,
                    class_name=cname,
                )
            )
        return detections

