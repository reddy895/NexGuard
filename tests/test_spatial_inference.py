import numpy as np
import pytest

from ai_engine.accident_analysis.spatial_classifier import (
    ModelUnavailableError,
    SpatialAccidentClassifier,
)
from training.spatial_model import build_spatial_model, save_spatial_checkpoint


@pytest.fixture
def checkpoint(tmp_path):
    model = build_spatial_model(pretrained=False)
    path = tmp_path / "spatial.pt"
    save_spatial_checkpoint(
        path,
        model,
        {
            "architecture": "mobilenet_v3_small",
            "num_classes": 2,
            "class_names": ["Non Accident", "Accident"],
            "image_size": 224,
            "epoch": 1,
        },
    )
    return path


def test_missing_checkpoint_is_explicit(tmp_path):
    with pytest.raises(ModelUnavailableError):
        SpatialAccidentClassifier(tmp_path / "nope.pt")


def test_predict_and_embed(checkpoint):
    classifier = SpatialAccidentClassifier(checkpoint, device="cpu")
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    result = classifier.predict(frame)
    assert 0.0 <= result["accident_probability"] <= 1.0
    assert result["label"] in (0, 1)
    assert classifier.embed(frame).shape == (576,)

    batch = classifier.predict_batch([frame, frame + 1])
    assert len(batch) == 2
    assert classifier.embed_batch([frame, frame, frame]).shape == (3, 576)
    assert classifier.status()["loaded"] is True


def test_empty_frame_rejected(checkpoint):
    classifier = SpatialAccidentClassifier(checkpoint)
    with pytest.raises(ValueError):
        classifier.predict(np.zeros((0, 0, 3), dtype=np.uint8))
