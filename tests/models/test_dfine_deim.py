"""D-FINE behind LOFOP(...), the refused DEIMv2 and DINOv3 families, and the
lifecycle every family shares.

Tiny randomly initialised ``transformers`` models stand in for the published
checkpoints, so nothing is downloaded.
"""

import json
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
np = pytest.importorskip("numpy")

from lofop import LOFOP, list_models  # noqa: E402
from lofop.api import OnnxModel  # noqa: E402
from lofop.core.exceptions import LofopError, ModelError  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.models.adapters import DFINEModel, RTDETRModel  # noqa: E402
from lofop.training import DetectionMetrics  # noqa: E402
from lofop.zoo import ADAPTER_MODELS, adapter_spec  # noqa: E402

NAMES = ("cat", "box", "car")


def tiny(kind, names=NAMES):
    """A tiny D-FINE (or DEIMv2, to check it is refused) with an HGNetv2 backbone,
    weights jittered so the query top-k has no ties (as in any trained model)."""
    backbone = transformers.HGNetV2Config(
        stem_channels=[3, 8, 8], stage_in_channels=[8, 16, 32, 64],
        stage_mid_channels=[8, 8, 16, 16], stage_out_channels=[16, 32, 64, 128],
        stage_num_blocks=[1, 1, 1, 1], stage_numb_of_layers=[1, 1, 1, 1],
        stage_downsample=[False, True, True, True], stage_light_block=[False, False, True, True],
        stage_kernel_size=[3, 3, 5, 5], hidden_sizes=[16, 32, 64, 128], depths=[1, 1, 1, 1],
        out_features=["stage2", "stage3", "stage4"])
    common = dict(
        backbone_config=backbone, encoder_in_channels=[32, 64, 128], encoder_hidden_dim=32,
        d_model=32, encoder_ffn_dim=64, decoder_ffn_dim=64, decoder_layers=2, num_queries=20,
        num_labels=len(names), id2label=dict(enumerate(names)),
        label2id={n: i for i, n in enumerate(names)}, num_denoising=4,
        decoder_in_channels=[32, 32, 32], encoder_attention_heads=2, decoder_attention_heads=2,
        hidden_expansion=0.5)
    torch.manual_seed(0)
    if kind == "dfine":
        model = transformers.DFineForObjectDetection(transformers.DFineConfig(**common))
    else:
        model = transformers.Deimv2ForObjectDetection(transformers.Deimv2Config(**common))
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn_like(parameter) * 0.2)
    return model


def adapter(name, kind):
    processor = transformers.RTDetrImageProcessor(size={"height": 64, "width": 64})
    return LOFOP(name, hf_model=tiny(kind), processor=processor, device="cpu")


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    root = tmp_path_factory.mktemp("shapes")
    train = generate_shapes_dataset(root / "train", num_images=8, image_size=64)
    val = generate_shapes_dataset(root / "val", num_images=4, image_size=64, seed=1)
    return train, val


# -- names and the licence guardrail --------------------------------------------------


@pytest.mark.parametrize("name, expected", [
    ("dfine-n", "dfine-n"), ("D-FINE-x", "dfine-x"), ("dfine_large", "dfine-l"),
    ("rfdetr-seg-xl", "rfdetr-seg-xlarge"),
])
def test_names_and_aliases(name, expected):
    assert adapter_spec(name).name == expected


def test_new_families_are_listed_and_apache():
    models = list_models()
    assert models["dfine"] == ["dfine-n", "dfine-s", "dfine-m", "dfine-l", "dfine-x"]
    assert not {"deim", "lf-backv3"} & set(models)
    assert "rfdetr-seg-2xlarge" in models["rfdetr"]
    assert {spec.license for spec in ADAPTER_MODELS.values()} == {"Apache-2.0"}


@pytest.mark.parametrize("name", ["deim-n", "deim-nano", "deim-s", "deim-x", "DEIMv2-L"])
def test_deimv2_is_refused(name):
    with pytest.raises(ModelError, match="non-commercial use only"):
        LOFOP(name)


@pytest.mark.parametrize("name", ["lf-backv3-t", "LF-BACKV3-s", "lfbackv3-t"])
def test_dinov3_models_are_refused(name):
    with pytest.raises(ModelError, match="DINOv3 License"):
        LOFOP(name)


def test_a_dinov3_checkpoint_config_says_why_it_cannot_load():
    config = {"model": {"type": "model/LofopDetect", "backbone": {"type": "backbone/LFBackV3"}}}
    with pytest.raises(ModelError, match="LOFOP 1.3.2 still opens"):
        LOFOP(config, num_classes=3, device="cpu")


def test_every_model_offered_is_apache_or_mit():
    from lofop.ocr import OCR_MODELS
    from lofop.zoo import is_permissive_license

    specs = [*ADAPTER_MODELS.values(), *OCR_MODELS.values()]
    assert all(is_permissive_license(spec.license) for spec in specs)


def test_the_guardrail_runs_before_any_model_library_loads():
    script = (
        "import sys\n"
        "from lofop import LOFOP\n"
        "from lofop.core.exceptions import ModelError\n"
        "for name in ('deim-n', 'deim-x', 'lf-backv3-t'):\n"
        "    try:\n"
        "        LOFOP(name)\n"
        "    except ModelError:\n"
        "        pass\n"
        "    else:\n"
        "        raise SystemExit(name + ' was not refused')\n"
        "heavy = [m for m in ('torch', 'transformers') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr


def test_each_family_loads_only_its_own_checkpoints():
    with pytest.raises(ModelError, match="RT-DETR adapter loads RT-DETR checkpoints only"):
        LOFOP("rtdetr-l", hf_model=tiny("dfine"), device="cpu")
    with pytest.raises(ModelError, match="D-FINE adapter loads D-FINE checkpoints only"):
        LOFOP("dfine-n", hf_model=tiny("deim"), device="cpu")


# -- the lifecycle ---------------------------------------------------------------------


@pytest.mark.parametrize("name, kind, cls", [("dfine-n", "dfine", DFINEModel)])
def test_full_lifecycle(name, kind, cls, shapes, tmp_path):
    train, val = shapes
    model = adapter(name, kind)
    assert isinstance(model, cls) and isinstance(model, RTDETRModel)
    assert model.class_names == list(NAMES)
    image = str(val.image_path(val.samples[0]))

    [result] = model.predict(image, conf=0.0)
    assert len(result) > 0 and set(result.names) <= set(NAMES)
    tracked = list(model.track([image, image], conf=0.0))
    assert len(tracked) == 2

    metrics = model.evaluate(data=val, batch_size=4, verbose=False)
    assert isinstance(metrics, DetectionMetrics) and 0.0 <= metrics.map50 <= 1.0

    trained = model.train(train_data=train, val_data=val, epochs=1, imgsz=64, batch=4,
                          workers=0, device="cpu", output_dir=tmp_path / "run")
    assert trained is not None and model.class_names == ["box", "disc"]
    reloaded = LOFOP(name, weights=tmp_path / "run" / "best", device="cpu")
    assert isinstance(reloaded, cls) and reloaded.class_names == ["box", "disc"]

    onnx_path = model.export(tmp_path / f"{name}.onnx")
    exported = LOFOP(str(onnx_path))
    assert isinstance(exported, OnnxModel)
    [torch_result] = model.predict(image, conf=0.0)
    [onnx_result] = exported.predict(image, conf=0.0)
    assert len(onnx_result) == len(torch_result)
    assert np.allclose(onnx_result.boxes[:5], torch_result.boxes[:5], atol=0.05)

    if not hasattr(torch.jit, "trace"):  # PyTorch 2.16 cannot write TorchScript
        return
    script_path = model.export(tmp_path / f"{name}.torchscript")
    extra = {"lofop.json": ""}
    torch.jit.load(str(script_path), _extra_files=extra)
    assert json.loads(extra["lofop.json"])["output_format"] == "query"


def test_adapter_train_validates_imgsz_with_the_family_name(shapes):
    train, _ = shapes
    model = adapter("dfine-s", "dfine")
    with pytest.raises(LofopError, match="multiple of 32 for D-FINE"):
        model.train(train_data=train, epochs=1, imgsz=70, device="cpu")
    with pytest.raises(LofopError, match="Unknown train"):
        model.train(train_data=train, epochs=1, device="cpu", mosaic=True)
    with pytest.raises(LofopError, match="at least 1"):
        model.train(train_data=train, epochs=1, batch=0, device="cpu")


def test_native_evaluate_takes_data_too(shapes):
    _, val = shapes
    model = LOFOP("lofop-n", num_classes=2, device="cpu", image_size=64)
    metrics = model.evaluate(data=val, batch_size=2)
    assert isinstance(metrics, DetectionMetrics)
    assert model.evaluate(val, batch_size=2).map50 == metrics.map50  # positional still works
    with pytest.raises(LofopError, match="needs data"):
        model.evaluate()
