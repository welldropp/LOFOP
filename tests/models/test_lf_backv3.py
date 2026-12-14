"""LF-BACKV3: the DINOv3 backbone family (lf-backv3-t, lf-backv3-s).

Runs offline: Meta's DINOv3 weights are gated on the Hugging Face Hub, so
every test either builds the backbone from random weights or replaces the
download (``load_dinov3``) with a randomly initialized network of the
published architecture.
"""

from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers", minversion="4.56")

from PIL import Image  # noqa: E402

import lofop.models.lf_backv3 as lf_backv3  # noqa: E402
from lofop import LOFOP, list_models  # noqa: E402
from lofop.core.exceptions import LofopError, ModelError  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.models.lf_backv3 import LFBackV3, skip_pretrained  # noqa: E402
from lofop.runtime import Detector as RuntimeDetector  # noqa: E402
from lofop.zoo import CONFIG_DIR, NATIVE_MODELS, native_variant  # noqa: E402

TINY_CONVNEXT = {"hidden_sizes": [8, 16, 32, 64], "depths": [1, 1, 1, 1]}
TINY_VIT = {"hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 2,
            "intermediate_size": 64, "num_register_tokens": 4}


def tiny(variant: str, **kwargs) -> LFBackV3:
    config = TINY_CONVNEXT if variant.startswith("convnext") else TINY_VIT
    return LFBackV3(variant, pretrained=False, hf_config=config, **kwargs)


def random_weights(source, family):
    """Stand-in for the gated download: the published architecture, random weights."""
    config_class, model_class = lf_backv3._hf_classes(family)
    return model_class(config_class())


def _flat(output):
    if torch.is_tensor(output):
        return output.flatten()
    if isinstance(output, dict):
        output = list(output.values())
    return torch.cat([_flat(part) for part in output if part is not None])


@pytest.fixture
def offline_weights(monkeypatch):
    monkeypatch.setattr(lf_backv3, "load_dinov3", random_weights)
    monkeypatch.setattr(lf_backv3, "_notice_shown", False)


@pytest.fixture
def notices(caplog):
    caplog.set_level(logging.WARNING, logger="lofop")
    return lambda: [r.getMessage() for r in caplog.records if "Built with DINOv3" in r.getMessage()]


# -- the backbone -------------------------------------------------------------------------


@pytest.mark.parametrize("variant,channels", [
    ("convnext-tiny", [16, 32, 64]),
    ("vit-small", [16, 32, 32]),
])
def test_pyramid_is_strides_8_16_32_for_any_shape(variant, channels):
    backbone = tiny(variant).eval()
    with torch.no_grad():
        features = backbone(torch.rand(2, 3, 128, 96))
    assert backbone.out_channels == channels
    assert [tuple(f.shape) for f in features] == [
        (2, channels[0], 16, 12), (2, channels[1], 8, 6), (2, channels[2], 4, 3)]


def test_vit_takes_layers_from_each_third_and_skips_cls_and_register_tokens():
    backbone = tiny("vit-small")
    assert backbone.layers == (1, 2, 3)
    assert backbone.prefix_tokens == 1 + TINY_VIT["num_register_tokens"]
    assert tiny("vit-small", layers=[1, 1, 3]).layers == (1, 1, 3)
    with pytest.raises(ModelError, match="three transformer layers"):
        tiny("vit-small", layers=[1, 4, 5])


def test_images_are_normalized_inside_with_imagenet_statistics():
    backbone = tiny("convnext-tiny").eval()
    images = torch.rand(1, 3, 64, 64)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with torch.no_grad():
        direct = backbone.model(pixel_values=(images - mean) / std,
                                output_hidden_states=True).hidden_states[-1]
        assert torch.allclose(backbone(images)[-1], direct)


def test_freeze_backbone_fixes_dinov3_and_keeps_it_in_eval_mode():
    backbone = tiny("vit-small", freeze_backbone=True).train()
    assert not any(p.requires_grad for p in backbone.model.parameters())
    assert all(p.requires_grad for p in backbone.up.parameters())  # the adapters still learn
    assert backbone.training and not backbone.model.training
    assert tiny("convnext-tiny").train().model.training  # unfrozen: trains normally


def test_unknown_variant_is_refused():
    with pytest.raises(ModelError, match="Unknown LF-BACKV3 variant"):
        LFBackV3("resnet-50", pretrained=False)


# -- weights, licence notice ----------------------------------------------------------------


def test_pretrained_weights_show_the_dinov3_notice_once(offline_weights, notices):
    LFBackV3("convnext-tiny")
    LFBackV3("convnext-tiny")
    [message] = notices()
    assert "DINOv3 License" in message and "not Apache-2.0" in message


def test_random_weights_show_no_notice(monkeypatch, notices):
    monkeypatch.setattr(lf_backv3, "_notice_shown", False)
    tiny("convnext-tiny")
    assert notices() == []


def test_a_failed_download_explains_the_gated_licence(monkeypatch):
    _, model_class = lf_backv3._hf_classes("convnext")

    def refuse(*args, **kwargs):
        raise OSError("401 gated repo")

    monkeypatch.setattr(model_class, "from_pretrained", refuse)
    with pytest.raises(LofopError, match="accept the DINOv3 License") as caught:
        LFBackV3("convnext-tiny")
    assert "pretrained: false" in str(caught.value)


def test_skip_pretrained_builds_without_downloading(monkeypatch):
    def refuse(*args):
        raise AssertionError("downloaded")

    monkeypatch.setattr(lf_backv3, "load_dinov3", refuse)
    with skip_pretrained():
        backbone = LFBackV3("convnext-tiny", hf_config=TINY_CONVNEXT)
    assert not backbone.dinov3_weights


# -- the zoo -------------------------------------------------------------------------------


@pytest.mark.parametrize("name,stem", [
    ("lf-backv3-t", "lf-backv3-t"), ("lf-backv3-s", "lf-backv3-s"),
    ("LF-BACKV3-T", "lf-backv3-t"), ("lfbackv3-s", "lf-backv3-s"),
    ("lf-backv3-tiny", "lf-backv3-t"), ("lf-backv3-small.pt", "lf-backv3-s"),
])
def test_names_resolve(name, stem):
    assert native_variant(name) == stem
    assert (CONFIG_DIR / f"{stem}.yaml").is_file()


def test_listed_as_their_own_family():
    models = list_models()
    assert models["lf-backv3"] == ["lf-backv3-t", "lf-backv3-s"]
    assert not any(n.startswith("lf-backv3") for n in models["lofop"])
    assert {"lf-backv3-t", "lf-backv3-s"} <= set(NATIVE_MODELS)


# -- the whole lifecycle through LOFOP(...) --------------------------------------------------


@pytest.mark.parametrize("name,variant", [("lf-backv3-t", "convnext-tiny"),
                                          ("lf-backv3-s", "vit-small")])
def test_lofop_name_predicts_summarizes_saves_and_reloads_offline(
        offline_weights, monkeypatch, tmp_path, name, variant):
    torch.manual_seed(0)
    model = LOFOP(name, class_names=["cat", "dog"], image_size=64, device="cpu")
    backbone = model.model.backbone
    assert isinstance(backbone, LFBackV3) and backbone.variant == variant
    assert model.model.head.nms_free and model.model.nms_mode == "one_to_one"
    [result] = model.predict(Image.new("RGB", (80, 64), (90, 140, 200)), conf=0.0)
    assert result.class_names == ["cat", "dog"]
    assert "lf-backv3" in str(model.summary())

    path = model.save(tmp_path / f"{name}.pt")
    recorded = torch.load(path, weights_only=True)["lofop"]["config"]["model"]["backbone"]
    assert recorded["pretrained"] is False and recorded["dinov3_weights"] is True
    assert recorded["hf_config"]  # the exact architecture, for an offline rebuild

    monkeypatch.setattr(lf_backv3, "load_dinov3", None)  # any download would fail
    reloaded = LOFOP(path, device="cpu")
    images = torch.rand(1, 3, 64, 64)
    model.model.eval()
    reloaded.model.eval()
    with torch.no_grad():
        assert torch.equal(_flat(model.model(images)), _flat(reloaded.model(images)))


@pytest.mark.parametrize("name", ["lf-backv3-t", "lf-backv3-s"])
def test_onnx_export_is_nms_free_dynamic_and_matches_pytorch(offline_weights, tmp_path, name):
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    model = LOFOP(name, num_classes=3, image_size=96, device="cpu")
    path = model.export(tmp_path / f"{name}.onnx", dynamic=True)
    runtime = RuntimeDetector(path)
    assert runtime.output_format == "query" and runtime.metadata["nms_free"] is True
    exported = LOFOP(path)
    image = Image.new("RGB", (130, 70), (30, 200, 90))
    want = model.predict(image, conf=0.0)[0]
    got = exported.predict(image, conf=0.0)[0]
    assert len(want) == len(got) > 0
    assert want.scores == pytest.approx(got.scores, abs=1e-4)
    numpy = pytest.importorskip("numpy")
    numpy.testing.assert_allclose(numpy.asarray(want.boxes), numpy.asarray(got.boxes), atol=1e-2)


def test_trains_evaluates_and_freezes_on_cpu(offline_weights, tmp_path):
    data = generate_shapes_dataset(tmp_path / "data", num_images=2, image_size=64, seed=0)
    config = tmp_path / "frozen.yaml"
    config.write_text(f"extends: [{CONFIG_DIR / 'lf-backv3-t.yaml'}]\n"
                      "model:\n  backbone:\n    freeze_backbone: true\n")
    model = LOFOP(config, class_names=["box", "disc"], image_size=64, device="cpu")
    frozen = {k: v.clone() for k, v in model.model.backbone.model.state_dict().items()}
    model.train(train_data=data, epochs=1, batch_size=2, workers=0, device="cpu",
                checkpoint_dir=tmp_path / "run")
    after = model.model.backbone.model.state_dict()
    assert all(torch.equal(frozen[k], after[k]) for k in frozen)
    metrics = model.evaluate(data, batch_size=2)
    assert 0.0 <= metrics.map50 <= 1.0
