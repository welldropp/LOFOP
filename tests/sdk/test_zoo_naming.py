"""Two-pillar model naming: lofop-n/s/m/ex, lofop-seg, lofop-pos, legacy
aliases, and names with .pt / .onnx suffixes."""

import pytest

torch = pytest.importorskip("torch")

from lofop import LOFOP, Detector, list_models  # noqa: E402
from lofop.api import OnnxModel, _model_class  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.models import LofopDetect, LofopPose, LofopSegment  # noqa: E402
from lofop.zoo import NATIVE_MODELS, native_variant  # noqa: E402


@pytest.mark.parametrize("name, stem", [
    ("lofop-n", "n"), ("lofop-s", "s"), ("lofop-m", "m"), ("lofop-ex", "ex"),
    ("lofop-seg", "n-seg"), ("lofop-n-seg", "n-seg"), ("lofop-s-seg", "s-seg"),
    ("lofop-ex-seg", "ex-seg"),
    ("lofop-pos", "n-pose"), ("lofop-pose", "n-pose"), ("lofop-n-pose", "n-pose"),
    ("lofop-s-pose", "s-pose"), ("lofop-s-pos", "s-pose"), ("lofop-ex-pose", "ex-pose"),
    ("lofop-mb-n", "mb-n"), ("lofop-q-n", "q-n"), ("lofop-s-v1", "s-v1"),
    ("LOFOP-N", "n"), ("lofop_s", "s"),
])
def test_canonical_names_resolve(name, stem):
    assert native_variant(name) == stem


@pytest.mark.parametrize("legacy, stem", [
    ("lofop-detect-s", "s"), ("lofop-detect-mb-n", "mb-n"), ("lofop-detect-n-seg", "n-seg"),
    ("lofop-detect-ex-pose", "ex-pose"), ("lofop-detect-s-v1", "s-v1"), ("s", "s"),
    ("n-pose", "n-pose"),
])
def test_legacy_names_stay_valid(legacy, stem):
    assert native_variant(legacy) == stem


@pytest.mark.parametrize("name", ["lofop-z", "lofop-seg-x", "rtdetr-l", "foo", "", "lofop-n.txt"])
def test_non_variants(name):
    assert native_variant(name) is None


def test_every_canonical_name_has_a_config():
    for name in NATIVE_MODELS:
        assert native_variant(name) is not None, name


@pytest.mark.parametrize("name, model_type", [
    ("lofop-n", LofopDetect), ("lofop-seg", LofopSegment), ("lofop-pos", LofopPose),
])
def test_names_build_their_task_models(name, model_type):
    model = LOFOP(name, num_classes=2, image_size=64, device="cpu")
    assert isinstance(model, Detector) and type(model.model) is model_type


def test_lofop_m_and_legacy_build_the_same_architecture():
    torch.manual_seed(0)
    new = LOFOP("lofop-m", num_classes=2, device="cpu")
    torch.manual_seed(0)
    old = LOFOP("lofop-detect-m", num_classes=2, device="cpu")
    assert new.model_config == old.model_config


def test_missing_pt_with_variant_name_goes_to_the_hub(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOFOP_WEIGHTS_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LOFOP_HUB_URL", "http://127.0.0.1:9")  # nothing listens here
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    with pytest.raises(LofopError, match="Cannot reach the LOFOP hub"):
        LOFOP("lofop-n.pt", device="cpu")
    # The bare name still builds the architecture with untrained weights.
    assert isinstance(LOFOP("lofop-n", num_classes=2, image_size=64, device="cpu"), Detector)


def test_existing_pt_named_like_a_variant_loads_the_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    saved = LOFOP("lofop-n", class_names=["a", "b"], image_size=64, device="cpu")
    saved.save(tmp_path / "lofop-n.pt")
    loaded = LOFOP("lofop-n.pt", device="cpu")
    assert loaded.class_names == ["a", "b"]
    first = next(iter(saved.model.state_dict().values()))
    assert torch.equal(first, next(iter(loaded.model.state_dict().values())))


def test_onnx_suffix_dispatch(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Every .onnx opens on the runtime: a variant name is fetched from the hub,
    # any other missing name is reported missing.
    assert _model_class("lofop-n.onnx") is OnnxModel
    assert _model_class("other.onnx") is OnnxModel
    with pytest.raises(LofopError, match="not found"):
        LOFOP("other.onnx")
    # An existing file always opens on the runtime.
    exported = LOFOP("lofop-n", num_classes=2, image_size=64, device="cpu").export(
        tmp_path / "lofop-n.onnx")
    assert isinstance(LOFOP(exported), OnnxModel)
    assert isinstance(LOFOP("lofop-n.onnx"), OnnxModel)


def test_unknown_name_lists_new_names():
    with pytest.raises(LofopError, match="lofop-seg"):
        LOFOP("lofop-zz", device="cpu")


def test_default_model_is_lofop_s():
    model = LOFOP(num_classes=2, device="cpu")
    assert model.model_config == LOFOP("lofop-detect-s", num_classes=2, device="cpu").model_config


def test_list_models():
    models = list_models()
    assert {"lofop-n", "lofop-seg", "lofop-pos", "lofop-ex-pose"} <= set(models["lofop"])
    assert "rtdetr-l" in models["rtdetr"] and "rfdetr-seg-large" in models["rfdetr"]
    assert not any(n in models["rfdetr"] for n in ("rfdetr-pico", "rfdetr-xl", "rfdetr-2xl"))
    assert all("-v1" in n for n in models["lofop-v1"])


@pytest.mark.parametrize("alias", ["lf-detr", "LF-DETR", "lfdetr", "lf-detr.pt", "lf-detr.onnx"])
def test_lf_detr_alias_is_the_nano_model(alias):
    assert native_variant(alias) == "lf-detr-n"


def test_lf_detr_alias_builds_lf_detr_n():
    alias, canonical = LOFOP("lf-detr").model, LOFOP("lf-detr-n").model
    assert type(alias).__name__ == "LFDETR"
    assert alias.state_dict().keys() == canonical.state_dict().keys()
