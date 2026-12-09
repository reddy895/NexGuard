"""Detection data types and geometry helpers."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable, Sequence

COCO_VEHICLE_LABELS = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    label: str

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def as_dict(self) -> dict:
        return asdict(self)


def clip_box(box: Sequence[float], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return (
        max(0.0, min(float(x1), width)),
        max(0.0, min(float(y1), height)),
        max(0.0, min(float(x2), width)),
        max(0.0, min(float(y2), height)),
    )


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    intersection = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def iou_matrix(first: Iterable[Sequence[float]], second: Iterable[Sequence[float]]) -> list[list[float]]:
    second = list(second)
    return [[box_iou(a, b) for b in second] for a in first]


def filter_detections(
    detections: Iterable[Detection],
    frame_width: int,
    frame_height: int,
    min_area_ratio: float = 0.0005,
    roi: Sequence[tuple[float, float]] | None = None,
) -> list[Detection]:
    """Drop tiny detections and boxes whose centre falls outside an optional ROI."""
    minimum_area = max(1.0, frame_width * frame_height * min_area_ratio)
    kept = []
    for detection in detections:
        if detection.area < minimum_area:
            continue
        if roi:
            cx, cy = detection.center
            if not _point_in_polygon(cx, cy, roi):
                continue
        kept.append(detection)
    return kept


def _point_in_polygon(x: float, y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    inside = False
    count = len(polygon)
    if count < 3:
        return True
    j = count - 1
    for i in range(count):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def nms(detections: Iterable[Detection], iou_threshold: float = 0.5) -> list[Detection]:
    ordered = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[Detection] = []
    while ordered:
        best = ordered.pop(0)
        kept.append(best)
        ordered = [d for d in ordered if box_iou(best.xyxy, d.xyxy) <= iou_threshold]
    return kept
