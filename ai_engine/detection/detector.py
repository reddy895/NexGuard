"""YOLO vehicle detector wrapper used strictly for localisation and tracking."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .types import COCO_VEHICLE_LABELS, Detection, filter_detections


class DetectorUnavailableError(RuntimeError):
    pass


class DetectorError(RuntimeError):
    pass


class VehicleDetector:
    def __init__(
        self,
        weights: str | Path = "models/weights/yolov8n.pt",
        device: str = "auto",
        confidence: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        classes: tuple[int, ...] = (2, 3, 5, 7),
        max_detections: int = 60,
    ) -> None:
        self.weights = Path(weights)
        self.requested_device = device
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.classes = tuple(int(c) for c in classes)
        self.max_detections = int(max_detections)
        self.device = "cpu"
        self.model = None
        self.loaded = False
        self.last_error: str | None = None
        self.last_latency_ms: float | None = None
        self.frames_processed = 0
        self.detections_total = 0

    def load(self) -> None:
        if self.loaded:
            return
        if not self.weights.exists():
            raise DetectorUnavailableError(
                f"detector weights not found: {self.weights}. "
                "Run scripts/install.sh or download a YOLO vehicle weight file."
            )
        try:
            from ultralytics import YOLO

            self.device = self._resolve_device()
            self.model = YOLO(str(self.weights))
            self.loaded = True
            self.last_error = None
        except Exception as exc:
            self.loaded = False
            self.last_error = str(exc)
            raise DetectorUnavailableError(f"failed to load detector {self.weights}: {exc}") from exc

    def _resolve_device(self) -> str:
        requested = (self.requested_device or "auto").lower()
        if requested == "cpu":
            return "cpu"
        try:
            import torch

            if requested in {"auto", "cuda"} and torch.cuda.is_available():
                return "0"
        except Exception:
            pass
        if requested == "cuda":
            raise DetectorUnavailableError("CUDA requested for detector but torch cannot use CUDA")
        return "cpu"

    def detect(self, frame_bgr: np.ndarray, min_area_ratio: float = 0.0005) -> list[Detection]:
        if not self.loaded or self.model is None:
            raise DetectorUnavailableError("detector is not loaded")
        if frame_bgr is None or frame_bgr.size == 0:
            raise DetectorError("empty frame passed to detector")
        started = time.perf_counter()
        try:
            results = self.model.predict(
                frame_bgr,
                conf=self.confidence,
                iou=self.iou,
                imgsz=self.imgsz,
                classes=list(self.classes),
                max_det=self.max_detections,
                device=self.device,
                verbose=False,
            )
        except Exception as exc:
            self.last_error = str(exc)
            raise DetectorError(f"detector inference failed: {exc}") from exc
        self.last_latency_ms = (time.perf_counter() - started) * 1000.0
        self.frames_processed += 1
        self.last_error = None

        detections: list[Detection] = []
        if not results:
            return detections
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections
        xyxy = boxes.xyxy.cpu().numpy()
        confidences = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        height, width = frame_bgr.shape[:2]
        for (x1, y1, x2, y2), confidence, class_id in zip(xyxy, confidences, class_ids):
            detections.append(
                Detection(
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=float(confidence),
                    class_id=int(class_id),
                    label=COCO_VEHICLE_LABELS.get(int(class_id), str(class_id)),
                )
            )
        detections = filter_detections(detections, width, height, min_area_ratio=min_area_ratio)
        self.detections_total += len(detections)
        return detections

    def status(self) -> dict:
        return {
            "loaded": self.loaded,
            "weights": str(self.weights),
            "device": self.device,
            "classes": list(self.classes),
            "confidence": self.confidence,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "frames_processed": self.frames_processed,
            "detections_total": self.detections_total,
            "last_latency_ms": round(self.last_latency_ms, 2) if self.last_latency_ms else None,
            "last_error": self.last_error,
        }
