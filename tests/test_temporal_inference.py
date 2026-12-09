import numpy as np
import pytest

from ai_engine.accident_analysis.spatial_classifier import (
    ModelUnavailableError,
    SpatialAccidentClassifier,
)
from ai_engine.accident_analysis.temporal_classifier import TemporalAccidentClassifier
from training.spatial_model import build_spatial_model, save_spatial_checkpoint
from training.temporal_model import build_temporal_model, save_temporal_checkpoint


@pytest.fixture
def models(tmp_path):
    spatial_path = tmp_path / "spatial.pt"
    save_spatial_checkpoint(
        spatial_path,
        build_spatial_model(pretrained=False),
        {"image_size": 224, "class_names": ["Non Accident", "Accident"]},
    )
    temporal_path = tmp_path / "temporal.pt"
    save_temporal_checkpoint(
        temporal_path,
        build_temporal_model(input_dim=576),
        {"window": 4, "hidden_dim": 128, "epoch": 2},
    )
    spatial = SpatialAccidentClassifier(spatial_path)
    return spatial, temporal_path


def test_temporal_predict_pads_short_window(models):
    spatial, temporal_path = models
    classifier = TemporalAccidentClassifier(spatial, temporal_path, window=4)
    frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(2)]
    result = classifier.predict(frames)
    assert 0.0 <= result["accident_probability"] <= 1.0
    assert result["window"] == 4
    assert classifier.status()["input_dim"] == 576


def test_temporal_predict_uses_last_window(models):
    spatial, temporal_path = models
    classifier = TemporalAccidentClassifier(spatial, temporal_path, window=4)
    frames = [np.full((64, 64, 3), i * 10, dtype=np.uint8) for i in range(8)]
    result = classifier.predict(frames)
    assert result["label"] in (0, 1)


def test_temporal_dimension_mismatch_is_explicit(tmp_path):
    spatial_path = tmp_path / "spatial.pt"
    save_spatial_checkpoint(spatial_path, build_spatial_model(pretrained=False), {"image_size": 224})
    temporal_path = tmp_path / "temporal.pt"
    save_temporal_checkpoint(temporal_path, build_temporal_model(input_dim=128), {"window": 4})
    spatial = SpatialAccidentClassifier(spatial_path)
    with pytest.raises(ModelUnavailableError):
        TemporalAccidentClassifier(spatial, temporal_path)
