import numpy as np
import pytest
import torch

from training.temporal_dataset import (
    TemporalFeatureDataset,
    build_embedding_cache,
    class_weights_from_cache,
    load_cache_metadata,
    make_temporal_loader,
)
from training.temporal_model import (
    build_temporal_model,
    load_temporal_checkpoint,
    save_temporal_checkpoint,
)


def test_temporal_forward():
    model = build_temporal_model()
    features = torch.randn(3, 8, 576)
    assert model(features).shape == (3, 2)
    with pytest.raises(ValueError):
        model(torch.randn(3, 576))


def test_temporal_checkpoint_roundtrip(tmp_path):
    model = build_temporal_model()
    path = tmp_path / "temporal.pt"
    save_temporal_checkpoint(path, model, {"window": 8, "hidden_dim": 128})
    loaded, metadata = load_temporal_checkpoint(path)
    assert metadata["window"] == 8
    model.eval()
    features = torch.randn(2, 8, 576)
    with torch.no_grad():
        assert torch.allclose(model(features), loaded(features))
    with pytest.raises(RuntimeError):
        load_temporal_checkpoint(path, input_dim=256)


@pytest.fixture
def tiny_sequences(tmp_path):
    import cv2

    data_root = tmp_path / "data"
    sequences = []
    for split in ("train", "val", "test"):
        for source in ("a", "b"):
            for index in range(4):
                relative = f"raw/{split}/Accident/{source}_{index}.jpg"
                path = data_root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(path), np.full((32, 32, 3), 40 + index, dtype=np.uint8))
            frames = [f"raw/{split}/Accident/{source}_{i}.jpg" for i in range(4)]
            sequences.append(
                {
                    "split": split,
                    "source": source,
                    "window": 3,
                    "center_index_in_source": 1,
                    "center_frame": 1,
                    "center_path": frames[1],
                    "label": 1 if source == "b" else 0,
                    "labels": [0, 1 if source == "b" else 0, 0],
                    "frames": [frames[0], frames[1], frames[2]],
                    "pad_left": 0,
                    "pad_right": 1,
                }
            )
    return data_root, sequences


def test_embedding_cache_and_loader(tiny_sequences, tmp_path):
    from training.spatial_model import build_spatial_model, save_spatial_checkpoint

    data_root, sequences = tiny_sequences
    checkpoint = tmp_path / "spatial.pt"
    save_spatial_checkpoint(checkpoint, build_spatial_model(pretrained=False), {"image_size": 224})
    cache = tmp_path / "train.npz"
    build_embedding_cache(sequences, data_root, checkpoint, cache, split="train", batch_size=2)
    metadata = load_cache_metadata(cache)
    assert metadata["window"] == 3
    dataset = TemporalFeatureDataset(cache)
    assert len(dataset) == 2
    assert dataset[0]["features"].shape == (3, 576)
    loader = make_temporal_loader(cache, batch_size=2)
    batch = next(iter(loader))
    assert batch["features"].shape == (2, 3, 576)
    weights = class_weights_from_cache(cache)
    assert weights.shape == (2,)
