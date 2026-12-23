"""Wrong input ends in one LofopError that says what to do, never a raw traceback."""

import json
import random

import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("numpy")

from lofop import LOFOP, Detector  # noqa: E402
from lofop.cli import main  # noqa: E402
from lofop.core.device import resolve_device  # noqa: E402
from lofop.core.exceptions import LofopError, ModelError  # noqa: E402
from lofop.data import save_dataset  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402

SIZE = 64


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    root = tmp_path_factory.mktemp("shapes")
    dataset = generate_shapes_dataset(root / "images", num_images=4, image_size=SIZE)
    save_dataset(dataset, "coco", root / "ann.json")
    return {"format": "coco", "train_source": str(root / "ann.json"),
            "val_source": str(root / "ann.json"), "image_root": str(root / "images"),
            "image_size": SIZE}


@pytest.fixture(scope="module")
def tiny():
    return Detector("lofop-n", num_classes=2, image_size=SIZE, device="cpu")


def one_error(capsys):
    """The single ``error:`` line a failed command prints."""
    [line] = [row for row in capsys.readouterr().err.splitlines() if row.startswith("error: ")]
    return line


# -- lofop train --config (audit A39) --------------------------------------------------


def train_config(tmp_path, data, **training):
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump({
        "extends": [str(_variant("n"))], "num_classes": 2, "data": data,
        "training": {"epochs": 1, "batch_size": 2, "workers": 0, "device": "cpu",
                     "checkpoint_dir": str(tmp_path / "run"), **training},
    }))
    return path


def _variant(stem):
    from lofop.zoo import CONFIG_DIR

    return CONFIG_DIR / f"{stem}.yaml"


def test_cli_config_takes_a_recipe(shapes, tmp_path, capsys):
    path = train_config(tmp_path, shapes, recipe="finetune",
                        recipe_options={"mosaic_probability": 0.25})
    assert main(["train", "--config", str(path)]) == 0
    assert "final: mAP50 " in capsys.readouterr().out
    saved = torch.load(tmp_path / "run" / "last.pt", weights_only=True)
    recipe = saved["extra"]["lofop"]["recipe"]
    assert recipe["recipe"] == "finetune" and recipe["mosaic_probability"] == 0.25
    assert saved["optimizer"]["param_groups"][0]["momentum"] == 0.937
    model = LOFOP(tmp_path / "run" / "last.pt", device="cpu")
    assert model.image_size == SIZE and len(model.class_names) == 2

    # The same config, continued: one more epoch from last.pt.
    config = yaml.safe_load(path.read_text())
    config["training"]["epochs"] = 2
    path.write_text(yaml.safe_dump(config))
    assert main(["train", "--config", str(path), "--resume"]) == 0
    assert torch.load(tmp_path / "run" / "last.pt", weights_only=True)["epoch"] == 1


def test_cli_config_trains_as_the_sdk_does(shapes, tmp_path):
    options = {"epochs": 1, "batch_size": 2, "workers": 0, "device": "cpu", "seed": 3}
    path = train_config(tmp_path, shapes, seed=3)
    random.seed(0)
    torch.manual_seed(0)
    assert main(["train", "--config", str(path)]) == 0
    random.seed(0)
    torch.manual_seed(0)
    model = Detector("lofop-n", num_classes=2, device="cpu")
    model.train(data=shapes, checkpoint_dir=tmp_path / "sdk", **options)
    first, second = (torch.load(tmp_path / name / "last.pt", weights_only=True)["model"]
                     for name in ("run", "sdk"))
    assert first.keys() == second.keys()
    assert all(torch.equal(first[key], second[key]) for key in first)


@pytest.mark.parametrize("training, message", [
    ({"recipe": "imagenet"}, "Unknown training recipe"),
    ({"epoch": 5}, "Unknown train() option(s): epoch; did you mean epochs?"),
    ({"eval_interval": 0}, "eval_interval must be >= 1"),
], ids=["recipe", "typo", "value"])
def test_cli_names_a_wrong_training_option(shapes, tmp_path, capsys, training, message):
    assert main(["train", "--config", str(train_config(tmp_path, shapes, **training))]) == 2
    assert message in one_error(capsys)


def test_cli_config_without_data(tmp_path, capsys):
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump({"extends": [str(_variant("n"))]}))
    assert main(["train", "--config", str(path)]) == 2
    assert "no data: section" in one_error(capsys)


# -- the SDK (audit A42) ----------------------------------------------------------------


def test_train_takes_the_data_first(shapes, tmp_path, tiny):
    metrics = tiny.train(shapes, epochs=1, batch_size=2, workers=0, checkpoint_dir=tmp_path)
    assert metrics is not None and (tmp_path / "last.pt").is_file()
    with pytest.raises(LofopError, match="data twice"):
        tiny.train(shapes, data=shapes)


def test_fewer_classes_than_the_head_keep_their_names(shapes, tmp_path):
    model = Detector("lofop-n", num_classes=4, device="cpu")
    model.train(shapes, epochs=1, batch_size=2, workers=0, checkpoint_dir=tmp_path)
    assert model.class_names[2:] == ["class_2", "class_3"]
    assert not any(name.startswith("class_") for name in model.class_names[:2])
    assert LOFOP(tmp_path / "last.pt", device="cpu").class_names == model.class_names


def test_an_unknown_train_option_is_named_before_the_data_loads(tiny):
    with pytest.raises(LofopError, match=r"batchsize; did you mean batch_size\?"):
        tiny.train(data="no-such-file.yaml", batchsize=4)


@pytest.mark.parametrize("content", [None, b"not a checkpoint", b""],
                         ids=["missing", "damaged", "empty"])
def test_an_unreadable_checkpoint(tmp_path, capsys, content):
    path = tmp_path / "weights.pt"
    if content is not None:
        path.write_bytes(content)
    message = "Checkpoint not found" if content is None else "Cannot read this checkpoint"
    with pytest.raises(ModelError, match=message):
        LOFOP(path)
    with pytest.raises(ModelError, match=message):
        LOFOP("lofop-n", checkpoint=path)
    assert main(["predict", "--model", str(path), "--source", "a.jpg"]) == 2
    assert message in one_error(capsys)
    for command in (["export", "-o", str(tmp_path / "x.onnx")], ["benchmark"]):
        assert main([*command, "--config", str(_variant("n")), "--checkpoint", str(path)]) == 2
        assert message in one_error(capsys)


def test_a_checkpoint_with_code_is_refused(tmp_path):
    class Payload:
        def __reduce__(self):
            return (print, ("this must never run",))

    torch.save({"model": Payload()}, tmp_path / "evil.pt")
    with pytest.raises(ModelError, match="objects other than tensors"):
        LOFOP(tmp_path / "evil.pt")


@pytest.mark.parametrize("size", [(64, 96), -32, 64.5, "big"])
def test_image_size_must_be_one_number(size):
    with pytest.raises(ModelError, match="one positive whole number"):
        Detector("lofop-n", num_classes=2, image_size=size, device="cpu")


def test_a_size_the_model_cannot_run_at_is_named(shapes, tmp_path):
    from PIL import Image

    model = Detector("lofop-n", num_classes=2, image_size=100, device="cpu")
    expected = "image_size=100; use a multiple of 32, such as 96"
    with pytest.raises(ModelError, match=expected):
        model.predict(Image.new("RGB", (50, 40)))
    with pytest.raises(ModelError, match=expected):
        model.evaluate(shapes)
    with pytest.raises(ModelError, match=expected):
        model.train({**shapes, "image_size": 100}, epochs=1, batch_size=2, workers=0,
                    checkpoint_dir=tmp_path)
    # Families that pad their feature maps run at any size, and still may.
    free = Detector("lf-detr-n", num_classes=2, image_size=100, device="cpu")
    assert free.predict(Image.new("RGB", (50, 40))) is not None


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without a CUDA GPU")
def test_a_missing_gpu_is_named(capsys):
    with pytest.raises(LofopError, match="CUDA is not available"):
        LOFOP("lofop-n", device="cuda")
    assert main(["predict", "--model", "lofop-n", "--source", "a.jpg", "--device", "cuda"]) == 2
    assert "CUDA is not available" in one_error(capsys)


def test_devices():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device(torch.device("cpu")).type == "cpu"
    assert resolve_device().type == ("cuda" if torch.cuda.is_available() else "cpu")
    with pytest.raises(LofopError, match="Unknown device 'gpu'"):
        resolve_device("gpu")


def test_cli_evaluates_a_native_model_by_name_or_file(shapes, tmp_path, tiny, capsys):
    data = tmp_path / "data.yaml"
    data.write_text(yaml.safe_dump(shapes))
    tiny.save(tmp_path / "tiny.pt")
    capsys.readouterr()
    runs = (["--model", str(tmp_path / "tiny.pt")],
            ["--model", "lofop-n", "--weights", str(tmp_path / "tiny.pt"), "--num-classes", "2",
             "--size", str(SIZE)],
            ["--config", "lofop-n", "--checkpoint", str(tmp_path / "tiny.pt"), "--num-classes",
             "2", "--size", str(SIZE)])
    results = []
    for options in runs:
        assert main(["evaluate", *options, "--data", str(data), "--json"]) == 0
        results.append(json.loads(capsys.readouterr().out))
    assert results[0] == results[1] == results[2]
    assert main(["evaluate", "--data", str(data)]) == 2
    assert "needs --model" in one_error(capsys)
