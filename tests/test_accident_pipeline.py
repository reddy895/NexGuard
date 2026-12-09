import numpy as np
import pytest

from ai_engine.accident_analysis.pipeline import AccidentPipeline
from ai_engine.accident_analysis.verifier import AccidentVerifier
from ai_engine.detection.types import Detection
from ai_engine.tracking.tracker import MultiObjectTracker


class FakeDetector:
    def __init__(self, boxes=None, fail=False):
        self.boxes = boxes or []
        self.fail = fail
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        if self.fail:
            raise RuntimeError("detector offline")
        return list(self.boxes)


class FakeSpatial:
    window = 4

    def analyze(self, frame):
        return {"accident_probability": 0.99, "embedding": np.zeros(576, dtype=np.float32)}


class FakeTemporal:
    window = 4

    def predict_embeddings(self, embeddings):
        return {"accident_probability": 0.99}


def det(x1, y1, x2, y2):
    return Detection(x1, y1, x2, y2, 0.9, 2, "car")


def test_pipeline_reports_degraded_without_model():
    pipeline = AccidentPipeline(
        detector=FakeDetector([det(0, 0, 20, 20)]),
        tracker=MultiObjectTracker(),
        spatial=None,
        temporal=None,
        verifier=AccidentVerifier(),
    )
    analysis = pipeline.process(np.zeros((120, 160, 3), dtype=np.uint8), 0.0)
    assert analysis.degraded_reason == "spatial_model_unavailable"
    assert analysis.verification.confirmed is False
    assert analysis.detections == 1


def test_pipeline_confirms_only_after_persistence():
    pipeline = AccidentPipeline(
        detector=FakeDetector([det(0, 0, 20, 20)]),
        tracker=MultiObjectTracker(),
        spatial=FakeSpatial(),
        temporal=None,
        verifier=AccidentVerifier(threshold=0.5, confirm_frames=3, cooldown_seconds=60),
    )
    results = []
    for index in range(3):
        results.append(pipeline.process(np.zeros((120, 160, 3), dtype=np.uint8), index * 0.1))
    assert results[0].verification.confirmed is False
    assert results[-1].verification.confirmed is True
    assert pipeline.status()["frames_processed"] == 3


def test_pipeline_uses_temporal_evidence():
    pipeline = AccidentPipeline(
        detector=FakeDetector([]),
        tracker=MultiObjectTracker(),
        spatial=FakeSpatial(),
        temporal=FakeTemporal(),
        verifier=AccidentVerifier(threshold=0.5, confirm_frames=2),
        embedding_window=4,
    )
    results = []
    for index in range(4):
        results.append(pipeline.process(np.zeros((60, 80, 3), dtype=np.uint8), index * 0.1))
    assert results[-1].temporal_probability == pytest.approx(0.99)
    assert any(result.verification.confirmed for result in results)


def test_detector_failure_propagates():
    pipeline = AccidentPipeline(
        detector=FakeDetector(fail=True),
        tracker=MultiObjectTracker(),
        spatial=FakeSpatial(),
        temporal=None,
        verifier=AccidentVerifier(),
    )
    with pytest.raises(RuntimeError):
        pipeline.process(np.zeros((60, 80, 3), dtype=np.uint8), 0.0)
