"""RT-DETR / RF-DETR adapters behind LOFOP(...), and the Apache-2.0 guardrail.

Pretrained weights are never downloaded here: RT-DETR runs a tiny randomly
initialised ``transformers`` model (or a stub), and RF-DETR a stand-in object
with rfdetr's prediction interface.
"""

import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")

from PIL import Image  # noqa: E402

from lofop import LOFOP, Results  # noqa: E402
from lofop.api import OnnxModel  # noqa: E402
from lofop.core.exceptions import LofopError, ModelError  # noqa: E402
from lofop.hub_revisions import HUB_REVISIONS  # noqa: E402
from lofop.models.adapters import RFDETRModel, RTDETRModel  # noqa: E402
from lofop.zoo import (  # noqa: E402
    ADAPTER_MODELS,
    PERMISSIVE_LICENSES,
    adapter_spec,
    is_permissive_license,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLUS_MODELS = ["rfdetr-atto", "rfdetr-femto", "rfdetr-pico", "rfdetr-xl", "rfdetr-2xl"]


def picture(height=80, width=120):
    rng = numpy.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=numpy.uint8))


# -- licence guardrail ----------------------------------------------------------


@pytest.mark.parametrize("name", PLUS_MODELS + ["RF-DETR-Pico", "rfdetr-xlarge", "rfdetr_2xl"])
def test_plus_models_are_refused(name):
    with pytest.raises(ModelError, match="Apache-2.0") as caught:
        LOFOP(name)
    assert "Platform Model License" in str(caught.value)
    assert "rfdetr-nano" in str(caught.value)  # points at the allowed models


def test_guardrail_runs_before_any_model_library_loads():
    script = (
        "import sys\n"
        "from lofop import LOFOP\n"
        "from lofop.core.exceptions import ModelError\n"
        "for name in ('rfdetr-atto', 'rfdetr-femto', 'rfdetr-pico', 'rfdetr-xl', 'rfdetr-2xl'):\n"
        "    try:\n"
        "        LOFOP(name)\n"
        "    except ModelError:\n"
        "        pass\n"
        "    else:\n"
        "        raise SystemExit(name + ' was not refused')\n"
        "heavy = [m for m in ('torch', 'transformers', 'rfdetr') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "print('ok')\n"
    )
    run = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "ok"


def test_unknown_adapter_names_list_known_models():
    with pytest.raises(ModelError, match="rtdetr-l"):
        LOFOP("rtdetr-zz")
    with pytest.raises(ModelError, match="rfdetr-small"):
        LOFOP("rfdetr-huge")


def test_every_offered_adapter_is_apache():
    assert all(spec.license == "Apache-2.0" for spec in ADAPTER_MODELS.values())
    assert all(is_permissive_license(spec.license) for spec in ADAPTER_MODELS.values())
    assert {"rtdetr-l", "rtdetr-x", "rtdetr-v2-s", "rtdetr-v2-m", "rtdetr-v2-l",
            "rfdetr-nano", "rfdetr-small", "rfdetr-medium", "rfdetr-large",
            "rfdetr-seg-nano", "rfdetr-seg-small", "rfdetr-seg-medium",
            "rfdetr-seg-large"} <= set(ADAPTER_MODELS)


def test_rfdetr_model_reporting_another_licence_is_refused():
    stand_in = FakeRF(licence="PML-1.0")
    with pytest.raises(ModelError, match="not Apache-2.0 or MIT"):
        LOFOP("rfdetr-nano", rf_model=stand_in, device="cpu")


@pytest.mark.parametrize("licence", ["MIT", "mit", "MIT License", "Apache-2.0",
                                     "Apache 2.0"])
def test_rfdetr_model_reporting_a_permissive_licence_loads(licence):
    model = LOFOP("rfdetr-nano", rf_model=FakeRF(licence=licence), device="cpu")
    assert model.rf_model.model_config.license == licence


@pytest.mark.parametrize("licence", ["PML-1.0", "GPL-3.0", "AGPL-3.0", "DINOv3 License",
                                     "CC-BY-NC-4.0", "", "None"])
def test_non_permissive_licences_are_refused(licence):
    assert not is_permissive_license(licence)
    with pytest.raises(ModelError, match="not Apache-2.0 or MIT"):
        LOFOP("rfdetr-nano", rf_model=FakeRF(licence=licence), device="cpu")


def test_permissive_licence_set_is_apache_and_mit():
    assert PERMISSIVE_LICENSES == {"Apache-2.0", "MIT"}


def test_rfdetr_plus_class_is_refused_even_when_passed_in():
    plus = type("RFDETRPico", (FakeRF,), {})(licence="MIT")
    with pytest.raises(ModelError, match="not Apache-2.0 or MIT"):
        LOFOP("rfdetr-nano", rf_model=plus, device="cpu")


def test_name_aliases():
    assert adapter_spec("RT-DETR-L").source == "PekingU/rtdetr_r50vd"
    assert adapter_spec("rtdetrv2-s").source == "PekingU/rtdetr_v2_r18vd"
    assert adapter_spec("rf-detr-seg-small").source == "RFDETRSegSmall"


# -- RF-DETR -------------------------------------------------------------------


class FakeRF:
    """Stand-in with rfdetr's predict()/export() interface."""

    def __init__(self, licence="Apache-2.0", segment=False):
        self.model_config = types.SimpleNamespace(
            license=licence, resolution=64, num_select=7, means=None, stds=None)
        self.class_names = ["person", "car"]
        self.segment = segment
        self.exports = []

    def predict(self, image, threshold=0.5, include_source_image=True):
        boxes = numpy.array([[1, 2, 30, 40], [10, 10, 60, 50], [5, 5, 9, 9]], dtype=float)
        confidence = numpy.array([0.3, 0.9, 0.1])
        keep = confidence > threshold
        found = types.SimpleNamespace(
            xyxy=boxes[keep], confidence=confidence[keep],
            class_id=numpy.array([0, 1, 0])[keep], mask=None)
        if self.segment:
            mask = numpy.zeros((3, image.height, image.width), dtype=bool)
            mask[1, 10:50, 10:60] = True
            found.mask = mask[keep]
        return found

    def export(self, **options):
        self.exports.append(options)
        target = Path(options["output_dir"]) / f"{options['output_name']}.{options['format']}"
        if options["format"] == "onnx":
            _query_onnx(target, segment=self.segment)
        else:
            target.write_bytes(b"")
        return target


def _query_onnx(path, *, segment):
    """A tiny graph with rfdetr's output names: dets (cxcywh), labels (logits)."""

    class Graph(torch.nn.Module):
        def forward(self, images):
            level = images.mean(dim=(1, 2, 3))
            dets = torch.tensor([[[0.5, 0.5, 0.5, 0.5], [0.2, 0.2, 0.1, 0.1]]]) + 0 * level
            labels = torch.tensor([[[3.0, -3.0], [-3.0, -3.0]]]) + 0 * level
            if not segment:
                return dets, labels
            masks = torch.full((1, 2, 16, 16), -4.0) + 0 * level
            masks[:, 0, 4:12, 4:12] = 4.0
            return dets, labels, masks

    names = ["dets", "labels"] + (["masks"] if segment else [])
    torch.onnx.export(Graph(), (torch.rand(1, 3, 64, 64),), str(path), input_names=["input"],
                      output_names=names, opset_version=17, dynamo=False)


def test_rfdetr_predict_maps_to_results():
    model = LOFOP("rfdetr-small", rf_model=FakeRF(), device="cpu")
    assert isinstance(model, RFDETRModel) and isinstance(model, LOFOP)
    [result] = model.predict(picture(), conf=0.2)
    assert isinstance(result, Results)
    assert result.scores == pytest.approx([0.9, 0.3])  # sorted, threshold applied
    assert result.names == ["car", "person"] and result.orig_shape == (80, 120)
    assert set(result.speed) == {"preprocess_ms", "inference_ms", "postprocess_ms"}
    assert model.image_size == 64 and model.task == "detect"


def test_rfdetr_per_class_conf_track_plot_and_supervision(tmp_path):
    model = LOFOP("rfdetr-small", rf_model=FakeRF(), device="cpu")
    [only_cars] = model.predict(picture(), conf={"person": 0.95}, score_threshold=0.2)
    assert only_cars.names == ["car"]
    frames = list(model.track([picture()] * 4, score_threshold=0.2))
    assert len(frames) == 4 and frames[-1].tracker_ids
    [result] = model.predict(picture(), conf=0.2, save=True, save_dir=tmp_path)
    assert result.save_path.is_file()
    pytest.importorskip("supervision")
    assert len(result.to_supervision()) == 2


def test_rfdetr_segmentation_masks():
    model = LOFOP("rfdetr-seg-small", rf_model=FakeRF(segment=True), device="cpu")
    assert model.task == "segment"
    [result] = model.predict(picture(), conf=0.2)
    assert result.masks.shape == (2, 80, 120) and result.masks[0].sum() == 40 * 50
    assert result.plot().size == (120, 80)


def test_rfdetr_export_records_contract_and_runs_torch_free(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    stand_in = FakeRF(segment=True)
    model = LOFOP("rfdetr-seg-nano", rf_model=stand_in, device="cpu")
    path = model.export(tmp_path / "rf.onnx")
    options = stand_in.exports[-1]
    assert options["format"] == "onnx" and options["output_name"] == "rf"
    assert options["shape"] == (64, 64)
    deployed = LOFOP(path)
    assert isinstance(deployed, OnnxModel)
    runtime = deployed.runtime
    assert runtime.output_format == "query" and runtime.task == "segment"
    assert runtime.max_detections == 7  # rfdetr's num_select
    assert runtime.metadata["preprocess"]["mean"] == [0.485, 0.456, 0.406]
    [result] = deployed.predict(picture(), conf=0.5)
    assert result.names == ["person"]
    assert numpy.allclose(result.boxes[0], [30, 20, 90, 60])
    assert result.masks.shape == (1, 80, 120) and result.masks[0, 40, 60]
    assert not result.masks[0, 2, 2]


@pytest.mark.parametrize("fmt, rf_format, extra", [
    ("openvino", "openvino", {"openvino_precision": "float16"}),
    ("litert", "litert", {}),
    ("tflite", "litert", {}),
])
def test_rfdetr_edge_formats_map_to_rfdetr(tmp_path, fmt, rf_format, extra):
    stand_in = FakeRF()
    model = LOFOP("rfdetr-nano", rf_model=stand_in, device="cpu")
    model.export(tmp_path / "m", format=fmt, half=fmt == "openvino")
    options = stand_in.exports[-1]
    assert options["format"] == rf_format
    for key, value in extra.items():
        assert options[key] == value


@pytest.mark.torchscript
def test_rfdetr_torchscript_traces_a_copy_of_the_network(tmp_path):
    class Network(torch.nn.Module):
        """rfdetr's network interface: export() mode and query outputs."""

        def __init__(self):
            super().__init__()
            self.project = torch.nn.Conv2d(3, 4, 1)
            self.export_mode = False

        def export(self):
            self.export_mode = True

        def forward(self, images):
            pooled = self.project(images).mean(dim=(2, 3))
            return {"pred_boxes": pooled.sigmoid().unsqueeze(1).repeat(1, 5, 1),
                    "pred_logits": pooled[:, :2].unsqueeze(1).repeat(1, 5, 1)}

    rf = FakeRF()
    rf.model = types.SimpleNamespace(model=Network(), device="cpu")
    model = LOFOP("rfdetr-nano", rf_model=rf, device="cpu")
    path = model.export(tmp_path / "m.torchscript")
    extra = {"lofop.json": ""}
    loaded = torch.jit.load(str(path), _extra_files=extra)
    contract = json.loads(extra["lofop.json"])
    assert contract["output_format"] == "query" and contract["score_kind"] == "logits"
    assert contract["image_size"] == 64 and contract["max_detections"] == 7
    assert contract["class_names"] == ["person", "car"]
    boxes, logits = loaded(torch.rand(1, 3, 64, 64))
    assert boxes.shape == (1, 5, 4) and logits.shape == (1, 5, 2)
    assert not rf.model.model.export_mode  # export() ran on a copy, not the live model


@pytest.mark.torchscript
def test_rfdetr_torchscript_needs_a_network(tmp_path):
    model = LOFOP("rfdetr-nano", rf_model=FakeRF(), device="cpu")
    with pytest.raises(LofopError, match="no network to trace"):
        model.export(tmp_path / "m.torchscript")


def test_rfdetr_constructs_the_named_class(monkeypatch):
    built = {}

    class RFDETRMedium(FakeRF):
        def __init__(self, **kwargs):
            super().__init__()
            built.update(kwargs)

    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace(RFDETRMedium=RFDETRMedium))
    model = LOFOP("rfdetr-medium", weights="ckpt.pth", device="cpu")
    assert isinstance(model.rf_model, RFDETRMedium)
    assert built == {"pretrain_weights": "ckpt.pth", "device": "cpu"}


def test_rfdetr_too_old_for_the_variant(monkeypatch):
    monkeypatch.setitem(sys.modules, "rfdetr", types.SimpleNamespace())
    with pytest.raises(ModelError, match="upgrade"):
        LOFOP("rfdetr-seg-large", device="cpu")


def test_adapters_train_needs_data():
    model = LOFOP("rfdetr-nano", rf_model=FakeRF(), device="cpu")
    with pytest.raises(LofopError, match="needs data="):
        model.train(device="cpu")


# -- RT-DETR -------------------------------------------------------------------


def test_rtdetr_loads_the_mapped_checkpoint(monkeypatch):
    transformers = pytest.importorskip("transformers")
    loaded = {}
    # Resolve the real classes before transformers is swapped for the stub.
    tiny_model = transformers.RTDetrForObjectDetection(_tiny_rtdetr_config(transformers))
    processor = transformers.RTDetrImageProcessor(size={"height": 64, "width": 64})

    def tiny_from(source, **options):
        loaded.update(source=source, options=options)
        return tiny_model

    def processor_from(source, **options):
        loaded["processor"] = (source, options)
        return processor

    fake = types.SimpleNamespace(
        AutoModelForObjectDetection=types.SimpleNamespace(from_pretrained=tiny_from),
        AutoImageProcessor=types.SimpleNamespace(from_pretrained=processor_from),
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    model = LOFOP("rtdetr-x", device="cpu")
    assert loaded["source"] == "PekingU/rtdetr_r101vd"
    assert isinstance(model, RTDETRModel) and model.image_size == 64
    LOFOP("rtdetr-v2-m", device="cpu")
    assert loaded["source"] == "PekingU/rtdetr_v2_r34vd"
    # Audit A45: published models load at a fixed commit, the processor too.
    pinned = {"revision": HUB_REVISIONS["PekingU/rtdetr_v2_r34vd"]}
    assert loaded["options"] == pinned
    assert loaded["processor"] == ("PekingU/rtdetr_v2_r34vd", pinned)
    LOFOP("rtdetr-l", device="cpu", revision="main")
    assert loaded["options"] == {"revision": "main"} == loaded["processor"][1]
    LOFOP("rtdetr-l", weights="my/finetuned", device="cpu")
    assert loaded["source"] == "my/finetuned" and loaded["options"] == {}


def test_every_published_hub_model_has_a_pinned_commit():
    from lofop.ocr import OCR_MODELS
    from lofop.zoo import ADAPTER_MODELS

    sources = {s.source for s in ADAPTER_MODELS.values() if s.family != "rfdetr"}
    sources |= {s.source for s in OCR_MODELS.values() if s.family == "trocr"}
    assert sources == set(HUB_REVISIONS)
    assert all(re.fullmatch(r"[0-9a-f]{40}", commit) for commit in HUB_REVISIONS.values())


def test_rtdetr_refuses_other_architectures():
    other = types.SimpleNamespace(config=types.SimpleNamespace(model_type="detr"))
    with pytest.raises(ModelError, match="RT-DETR checkpoints only"):
        LOFOP("rtdetr-l", hf_model=other, device="cpu")


def _tiny_rtdetr_config(transformers, cls_name="RTDetrConfig"):
    return getattr(transformers, cls_name)(
        num_labels=3, decoder_layers=2, encoder_layers=1, num_queries=20,
        use_pretrained_backbone=False,
        id2label={0: "cat", 1: "dog", 2: "car"}, label2id={"cat": 0, "dog": 1, "car": 2},
    )


@pytest.fixture(scope="module")
def rtdetr():
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    hf_model = transformers.RTDetrForObjectDetection(_tiny_rtdetr_config(transformers))
    processor = transformers.RTDetrImageProcessor(size={"height": 64, "width": 64})
    return LOFOP("rtdetr-l", hf_model=hf_model, processor=processor, device="cpu")


def test_rtdetr_predict_matches_its_own_postprocess(rtdetr):
    from lofop.deploy.postprocess import postprocess_query
    from lofop.runtime.detector import stretch_image

    [result] = rtdetr.predict(picture(), conf=0.0)
    assert isinstance(result, Results) and 0 < len(result) <= 60
    assert set(result.names) <= {"cat", "dog", "car"}
    pixels = torch.from_numpy(stretch_image(picture(), 64))[None]
    with torch.no_grad():
        output = rtdetr.hf_model(pixel_values=pixels)
    expected = postprocess_query(
        output.pred_boxes[0].numpy(), output.logits[0].sigmoid().numpy(),
        image_size=(80, 120), score_threshold=0.0, score_kind="probabilities")
    assert numpy.allclose(result.scores, expected.scores, atol=1e-5)
    assert numpy.allclose(result.boxes, expected.boxes, atol=1e-3)


def test_rtdetr_track_and_names(rtdetr):
    frames = list(rtdetr.track([picture()] * 2, score_threshold=0.0))
    assert len(frames) == 2 and rtdetr.names == {0: "cat", 1: "dog", 2: "car"}


def test_rtdetr_onnx_export_contract(rtdetr, tmp_path):
    onnxruntime = pytest.importorskip("onnxruntime")
    # A randomly initialised RT-DETR scores many anchors identically, so the
    # encoder's top-k picks differ between runtimes on ties; numerical
    # verification needs real weights. The graph contract is checked here.
    path = rtdetr.export(tmp_path / "rt.onnx", verify=False)
    session = onnxruntime.InferenceSession(str(path))
    assert [o.name for o in session.get_outputs()] == ["boxes", "scores"]
    meta = {k: json.loads(v) for k, v in session.get_modelmeta().custom_metadata_map.items()}
    assert meta["lofop.output_format"] == "query" and meta["lofop.class_names"] == [
        "cat", "dog", "car"]
    assert meta["lofop.preprocess"] == {"resize": "stretch"}
    assert meta["lofop.model_name"] == "rtdetr-l"
    deployed = LOFOP(path)
    [result] = deployed.predict(picture(), conf=0.0)
    assert set(result.names) <= {"cat", "dog", "car"} and result.orig_shape == (80, 120)
    raw_boxes, raw_scores = session.run(None, {"images": stretch_input(picture())})
    from lofop.deploy.postprocess import postprocess_query

    expected = postprocess_query(raw_boxes[0], raw_scores[0], image_size=(80, 120),
                                 score_threshold=0.0, score_kind="probabilities")
    assert numpy.allclose(result.scores, expected.scores, atol=1e-6)


def stretch_input(image):
    from lofop.runtime.detector import stretch_image

    return stretch_image(image, 64)[None]


def test_rtdetr_export_rejects_other_resolutions(rtdetr, tmp_path):
    with pytest.raises(LofopError, match="resolution"):
        rtdetr.export(tmp_path / "rt.onnx", image_size=128)


@pytest.mark.torchscript
def test_rtdetr_torchscript(rtdetr, tmp_path):
    path = rtdetr.export(tmp_path / "rt.torchscript", verify=False)
    extra = {"lofop.json": ""}
    loaded = torch.jit.load(str(path), _extra_files=extra)
    assert json.loads(extra["lofop.json"])["output_format"] == "query"
    boxes, scores = loaded(torch.rand(1, 3, 64, 64))
    assert boxes.shape == (1, 20, 4) and scores.shape == (1, 20, 3)


def test_rtdetr_v2(tmp_path):
    transformers = pytest.importorskip("transformers")
    hf_model = transformers.RTDetrV2ForObjectDetection(
        _tiny_rtdetr_config(transformers, "RTDetrV2Config"))
    model = LOFOP("rtdetr-v2-s", hf_model=hf_model,
                  processor=transformers.RTDetrImageProcessor(size={"height": 64, "width": 64}),
                  device="cpu")
    [result] = model.predict(picture(), conf=0.0)
    assert len(result) > 0 and "RTDetrV2" in model.summary()


# -- lazy imports ----------------------------------------------------------------


def test_onnx_path_never_imports_heavy_libraries(tmp_path):
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    path = LOFOP("lofop-n", num_classes=2, image_size=64, device="cpu").export(tmp_path / "m.onnx")
    image = tmp_path / "img.png"
    picture().save(image)
    script = (
        "import sys\n"
        "import lofop\n"
        "from lofop import LOFOP\n"
        f"[result] = LOFOP({str(path)!r}).predict({str(image)!r})\n"
        "heavy = [m for m in ('torch', 'torchvision', 'transformers', 'rfdetr', 'cv2')\n"
        "         if m in sys.modules]\n"
        "assert not heavy, heavy\n"
        "print('ok')\n"
    )
    run = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == "ok"
