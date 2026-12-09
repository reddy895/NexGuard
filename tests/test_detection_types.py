import pytest

from ai_engine.detection.types import (
    Detection,
    box_iou,
    clip_box,
    filter_detections,
    iou_matrix,
    nms,
)


def det(x1, y1, x2, y2, conf=0.9, label="car"):
    return Detection(x1, y1, x2, y2, conf, 2, label)


def test_iou_and_matrix():
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    matrix = iou_matrix([(0, 0, 10, 10)], [(0, 0, 10, 10), (20, 20, 30, 30)])
    assert matrix[0][0] == pytest.approx(1.0)
    assert matrix[0][1] == 0.0


def test_clip_and_properties():
    assert clip_box((-5, -5, 50, 50), 20, 30) == (0.0, 0.0, 20.0, 30.0)
    d = det(10, 10, 30, 50)
    assert d.center == (20.0, 30.0)
    assert d.area == 800.0


def test_filter_tiny_and_roi():
    detections = [det(0, 0, 2, 2), det(10, 10, 40, 40), det(90, 90, 100, 100)]
    kept = filter_detections(detections, 100, 100, min_area_ratio=0.001)
    assert len(kept) == 2
    roi_kept = filter_detections(detections, 100, 100, min_area_ratio=0.0, roi=[(0, 0), (50, 0), (50, 50), (0, 50)])
    assert all(d.center[0] <= 50 and d.center[1] <= 50 for d in roi_kept)


def test_nms_removes_overlaps_keeps_best():
    detections = [
        det(0, 0, 10, 10, conf=0.6),
        det(1, 1, 11, 11, conf=0.95),
        det(50, 50, 60, 60, conf=0.8),
    ]
    kept = nms(detections, iou_threshold=0.5)
    assert len(kept) == 2
    assert kept[0].confidence == 0.95
