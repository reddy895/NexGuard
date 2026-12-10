"""Tests for YOLO vehicle detector wrapper and CPU/CUDA fallback."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ai_engine.detector import DetectorUnavailableError, VehicleDetector, compute_iou


class _FakeTensor:
    def __init__(self, data: list[Any]) -> None:
        self._data = data

    def cpu(self) -> "_FakeTensor":
        return self

    def tolist(self) -> list[Any]:
        return self._data


class _FakeBoxes:
    def __init__(self, xyxy: list[list[float]], conf: list[float], cls: list[float]) -> None:
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self) -> int:
        return len(self.conf._data)


class _FakeYOLO:
    def __init__(self, boxes: _FakeBoxes) -> None:
        self._boxes = boxes

    def predict(self, **_: object) -> list[SimpleNamespace]:
        return [SimpleNamespace(boxes=self._boxes, names={2: "car", 7: "truck"})]


def test_detector_missing_weights_raises_explicit_error(tmp_path: Path) -> None:
    det = VehicleDetector(weights=tmp_path / "missing.pt", device="cpu")
    with pytest.raises(DetectorUnavailableError, match="not found"):
        det.load()


def test_detector_handles_empty_frame_and_valid_detections(tmp_path: Path) -> None:
    weights = tmp_path / "yolov8n.pt"
    weights.write_bytes(b"weights")
    fake_boxes = _FakeBoxes([[10, 20, 110, 120], [200, 100, 300, 250]], [0.91, 0.78], [2.0, 7.0])
    det = VehicleDetector(weights=weights, device="cpu", model_loader=lambda _: _FakeYOLO(fake_boxes))

    assert det.detect(np.empty((0, 0, 3), dtype=np.uint8)) == []

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = det.detect(frame)
    assert len(out) == 2
    assert out[0].class_name == "car"
    assert out[1].class_name == "truck"
    assert out[0].confidence == pytest.approx(0.91)


def test_detector_cuda_fallback_to_cpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    weights = tmp_path / "yolov8n.pt"
    weights.write_bytes(b"weights")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    det = VehicleDetector(weights=weights, device="cuda", model_loader=lambda _: _FakeYOLO(_FakeBoxes([], [], [])))
    det.load()
    assert det.device == "cpu"


def test_compute_iou_matches_overlap() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert compute_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1.0 / 3.0)

