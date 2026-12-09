import json

import numpy as np
import pytest
import torch

from training.metrics import binary_metrics, source_level_metrics
from training.runtime import auto_batch_size, seed_everything, select_device
from training.spatial_dataset import SpatialFrameDataset, build_transforms, class_weights, make_loader
from training.spatial_model import (
    build_spatial_model,
    load_spatial_checkpoint,
    save_spatial_checkpoint,
)
from training.train import evaluate_loader


def _image(path, value):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((32, 32, 3), value, dtype=np.uint8))


@pytest.fixture
def manifest(tmp_path):
    records = {"train": [], "val": [], "test": []}
    for split in records:
        for label, name in [(0, "Non Accident"), (1, "Accident")]:
            for index in range(2):
                relative = f"raw/{split}/{name}/s{label}_{index}.jpg"
                _image(tmp_path / "data" / relative, 40 + label)
                records[split].append(
                    {
                        "path": relative,
                        "label": label,
                        "label_name": name,
                        "split_hint": split,
                        "source": f"s{label}",
                        "frame_index": index,
                        "usable_for_sequence": True,
                    }
                )
    return {"records": records, "fingerprint": "test"}


def test_spatial_model_forward_and_embedding():
    model = build_spatial_model(pretrained=False)
    batch = torch.randn(2, 3, 224, 224)
    assert model(batch).shape == (2, 2)
    assert model.forward_features(batch).shape == (2, 576)


def test_checkpoint_roundtrip_and_missing(tmp_path):
    model = build_spatial_model(pretrained=False)
    path = tmp_path / "model.pt"
    save_spatial_checkpoint(path, model, {"image_size": 224, "class_names": ["Non Accident", "Accident"]})
    loaded, metadata = load_spatial_checkpoint(path)
    assert metadata["image_size"] == 224
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x), atol=1e-5)
    with pytest.raises(FileNotFoundError):
        load_spatial_checkpoint(tmp_path / "missing.pt")


def test_dataset_and_loader(manifest, tmp_path):
    dataset = SpatialFrameDataset(manifest, "train", tmp_path / "data", image_size=224, train=True)
    item = dataset[0]
    assert item["image"].shape == (3, 224, 224)
    assert item["label"].dtype == torch.long
    loader = make_loader(manifest, "train", tmp_path / "data", batch_size=2, workers=0)
    batch = next(iter(loader))
    assert batch["image"].shape[0] == 2


def test_class_weights_balance(manifest):
    weights = class_weights(manifest, "train")
    assert weights.shape == (2,)
    assert float(weights[0]) == pytest.approx(1.0)


def test_metrics_and_source_aggregation():
    metrics = binary_metrics([0, 1, 1, 0], [0, 1, 0, 0], [0.1, 0.9, 0.4, 0.2])
    assert metrics["false_negatives"] == 1
    assert metrics["accuracy"] == pytest.approx(0.75)
    source = source_level_metrics(["a", "a", "b", "b"], [0, 1, 0, 0], [1, 1, 0, 0], [0.7, 0.8, 0.2, 0.1])
    assert source["support"] == 2
    assert source["recall"]["accident"] == 1.0


def test_runtime_cpu_defaults():
    device = select_device("auto")
    assert device.type in {"cpu", "cuda", "mps"}
    assert auto_batch_size(torch.device("cpu")) == 16


def test_seed_reproducibility():
    seed_everything(123)
    a = torch.randn(4)
    seed_everything(123)
    b = torch.randn(4)
    assert torch.equal(a, b)


def test_evaluate_loader_runs(manifest, tmp_path):
    model = build_spatial_model(pretrained=False)
    loader = make_loader(manifest, "val", tmp_path / "data", batch_size=2, workers=0)
    result = evaluate_loader(model, loader, torch.device("cpu"))
    assert result["frame"]["support"] == 4
    assert 0.0 <= result["frame"]["accuracy"] <= 1.0
