"""``data="coco128"`` and friends: dataset-hub names in train, evaluate and preview_batch."""

from __future__ import annotations

import json

import pytest
import yaml

torch = pytest.importorskip("torch")

from lofop import LOFOP  # noqa: E402
from lofop.core.exceptions import DataError  # noqa: E402
from lofop.data import save_dataset  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402

SIZE = 64
TINY = {
    "model": {
        "type": "model/LofopDetect",
        "score_threshold": 0.01,
        "backbone": {"type": "backbone/RidgeNetV2", "base_width": 8, "depths": [1, 1, 1, 1]},
        "neck": {"type": "neck/DeltaFusionV2", "in_channels": [16, 32, 64], "width": 16},
        "head": {"type": "head/ApexHead", "num_classes": 2, "width": 16, "num_convs": 1,
                 "reg_max": 8},
    }
}


@pytest.fixture
def hub_root(tmp_path, monkeypatch):
    """A datasets directory with a prepared ``coco128`` (shapes stand in for COCO)."""
    root = tmp_path / "datasets"
    monkeypatch.setenv("LOFOP_DATASETS_DIR", str(root))
    dest = root / "coco128"
    dataset = generate_shapes_dataset(dest / "images", num_images=4, image_size=SIZE, seed=5)
    save_dataset(dataset, "coco", dest / "lofop" / "train.json")
    (dest / "lofop.yaml").write_text(yaml.safe_dump({
        "name": "coco128", "format": "coco", "splits": {
            split: {"annotations": "lofop/train.json", "images": "images"}
            for split in ("train", "val")
        },
    }))
    return root


def tiny():
    return LOFOP(TINY, image_size=SIZE, device="cpu")


def test_train_on_a_hub_dataset_by_name(hub_root, tmp_path):
    model = tiny()
    metrics = model.train(data="coco128", epochs=1, batch=2, workers=0, amp=False,
                          project=tmp_path / "run")
    assert metrics is not None  # coco128's val split was used
    assert model.class_names == ["box", "disc"]


def test_a_data_mapping_can_name_the_dataset(hub_root, tmp_path):
    model = tiny()
    model.train(data={"dataset": "coco128", "image_size": SIZE}, epochs=1, batch=2,
                workers=0, amp=False, project=tmp_path / "run")
    assert model.image_size == SIZE


def test_evaluate_by_name(hub_root):
    metrics = tiny().evaluate("coco128", batch_size=2)
    assert 0.0 <= metrics.map50 <= 1.0
    with pytest.raises(DataError, match=r"has splits \['train', 'val'\]; got \['test'\]"):
        tiny().evaluate("coco128", split="test")


def test_preview_batch_by_name(hub_root, tmp_path):
    out = tiny().preview_batch(data="coco128", batch_size=2, output_path=tmp_path / "a.png")
    assert out.is_file()
    out = tiny().preview_batch(source="coco128", batch_size=2, output_path=tmp_path / "b.png")
    assert out.is_file()


def test_large_datasets_must_be_downloaded_first(hub_root):
    with pytest.raises(DataError, match="lofop dataset download --name coco"):
        tiny().train(data="coco", epochs=1)


def test_a_file_named_like_a_dataset_is_still_a_file(hub_root, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shapes = generate_shapes_dataset(tmp_path / "imgs", num_images=2, image_size=SIZE, seed=1)
    save_dataset(shapes, "coco", tmp_path / "ann.json")
    (tmp_path / "coco").write_text(yaml.safe_dump({
        "format": "coco", "train_source": str(tmp_path / "ann.json"),
        "image_root": str(tmp_path / "imgs"),
    }))
    model = tiny()
    assert model.train(data="coco", epochs=1, batch=2, workers=0, amp=False,
                       project=tmp_path / "run") is None  # no val split in the file


def test_cli_train_and_evaluate_with_a_hub_dataset(hub_root, tmp_path, capsys):
    from lofop.cli import main

    config = {
        **TINY,
        "data": {"dataset": "coco128", "image_size": SIZE},
        "training": {"epochs": 1, "batch_size": 2, "workers": 0, "amp": False,
                     "device": "cpu", "checkpoint_dir": str(tmp_path / "run")},
    }
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(config))
    assert main(["train", "--config", str(path)]) == 0
    capsys.readouterr()

    config_path = tmp_path / "model.yaml"
    config_path.write_text(yaml.safe_dump(TINY))
    assert main(["evaluate", "--config", str(config_path), "--num-classes", "2",
                 "--checkpoint", str(tmp_path / "run" / "last.pt"), "--data", "coco128",
                 "--size", str(SIZE), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert 0.0 <= result["map50"] <= 1.0
    assert main(["evaluate", "--config", str(config_path)]) == 2
    assert "needs --data, or --format with --source" in capsys.readouterr().err


def test_the_coco_recipe_names_the_hub_dataset():
    from pathlib import Path

    from lofop.core.config import Config

    recipe = Config.load(Path(__file__).parents[2] / "configs" / "train" / "coco.yaml")
    assert recipe.data.dataset == "coco"
