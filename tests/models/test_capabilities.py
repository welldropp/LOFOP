"""The capability table: every claim in it is run on a small random model.

Training, run tracking and the exported file of the trainable families are
covered by ``test_pipelines.py``; resuming and multi-GPU training by the tests
that :data:`TESTED_ELSEWHERE` names.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
transformers = pytest.importorskip("transformers")

import families  # noqa: E402
import test_pipelines  # noqa: E402
from PIL import Image  # noqa: E402

from lofop import LOFOP, Detector  # noqa: E402
from lofop.capabilities import (  # noqa: E402
    COLUMNS,
    FAMILIES,
    capability_table,
    check_training,
    family_of,
)
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.data.dataset import Category  # noqa: E402
from lofop.deploy.onnx_export import as_export_module  # noqa: E402
from lofop.ocr import OCR_MODELS  # noqa: E402
from lofop.zoo import ADAPTER_MODELS, NATIVE_MODELS  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
EACH = pytest.mark.parametrize("family", FAMILIES, ids=lambda family: family.name)
#: What a refusal must offer: another model, another call, or another way to start.
ALTERNATIVE = r"LOFOP\('|predict\(|torchrun|exports to|train a LOFOP detector|CTC model"
CONVERTERS = {"onnx": "onnx", "openvino": "openvino", "litert": "litert_torch",
              "torch_export": "torch", "torchscript": "torch"}
TESTED_ELSEWHERE = {
    ("LOFOP", "resume"): "training/test_stop_resume.py::test_detector_stop_training_and_resume",
    ("LF-DETR", "resume"): "training/test_stop_resume.py::test_detector_stop_training_and_resume",
    ("RF-DETR", "resume"): "models/test_rfdetr_events.py::test_a_stopped_rfdetr_run_resumes",
    ("LOFOP", "multi_gpu"): "training/test_scaling.py::test_two_process_ddp_keeps_ranks_in_sync",
    ("LF-DETR", "multi_gpu"):
        "training/test_scaling.py::test_batches_without_objects_do_not_stop_training",
    ("RF-DETR", "multi_gpu"):
        "models/test_rfdetr_events.py::test_rfdetr_trains_in_two_processes_and_reports_once",
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Each family's model, built once."""
    models = {}

    def get(family):
        if family.name not in models:
            root = tmp_path_factory.mktemp("model")
            models[family.name] = families.BUILDERS[family.name](root)
        return models[family.name]

    return get


# -- the table itself ----------------------------------------------------------------


def test_the_docs_show_the_table():
    script = ROOT / "scripts" / "generate_capability_table.py"
    done = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    table = capability_table()
    assert table.count("\n| **") == len(FAMILIES) == len(families.BUILDERS)
    assert all(table.count(note) == 1 for family in FAMILIES for note in family.notes.values())


def test_every_model_belongs_to_the_family_that_serves_it(built):
    for name in (*NATIVE_MODELS, *ADAPTER_MODELS, *OCR_MODELS):
        assert family_of(name) in FAMILIES
    for family in FAMILIES:
        assert all(column in COLUMNS.values() for column in family.notes)
        model = built(family)
        assert family_of(model.name) is family
    assert family_of("LF-DETR-n").name == "LF-DETR" and family_of("lofop-q-n").name == "LF-DETR"
    with pytest.raises(LofopError, match="No model family"):
        family_of("resnet50")


def test_yes_cells_are_tested_somewhere():
    trainable = {family.name for family in FAMILIES if family.train}
    assert trainable == set(test_pipelines.TRAINABLE)
    for family in FAMILIES:
        assert family.runtime == ("onnx" in family.export)
        if not family.train:
            assert not (family.run_tracking or family.resume or family.multi_gpu)
        for column in ("resume", "multi_gpu"):
            if getattr(family, column):
                module, name = TESTED_ELSEWHERE[family.name, column].split("::")
                assert f"def {name}(" in (ROOT / "tests" / module).read_text()


# -- what works ----------------------------------------------------------------------


@EACH
def test_predict_evaluate_and_track(family, built, tmp_path):
    model = built(family)
    data = families.write_data(tmp_path, family.name, images=2)
    if family.name == "RF-DETR":  # untrained, it has COCO's class names
        data.categories = [Category(0, "person"), Category(1, "car")]
    picture = data.image_path(data.samples[0])
    [result] = model.predict(str(picture), conf=0.0)
    assert result.orig_shape == (data.samples[0].height, data.samples[0].width)
    assert 0.0 <= model.evaluate(data, verbose=False).map50_95 <= 1.0
    frames = [Image.open(picture).convert("RGB")] * 2
    if family.track:
        assert len(list(model.track(frames, conf=0.0))) == 2
    else:
        with pytest.raises(LofopError, match=r"predict\(\)"):
            model.track(frames)


@pytest.mark.parametrize("fmt", CONVERTERS)
@EACH
def test_export_formats(family, fmt, built, tmp_path):
    """Listed formats convert with the real tools; others are refused with a way out."""
    if fmt in family.export and importlib.util.find_spec(CONVERTERS[fmt]) is None:
        pytest.skip(f"{CONVERTERS[fmt]} is not installed")
    if fmt == "torchscript" and not hasattr(torch.jit, "trace"):
        pytest.skip(f"PyTorch {torch.__version__} has no torch.jit.trace")
    model = built(family)
    suffix = {"onnx": ".onnx", "openvino": ".xml", "litert": ".tflite",
              "torch_export": ".pt2", "torchscript": ".torchscript"}[fmt]
    options = {"image_size": 128} if family.name == "docTR" else {}
    if fmt not in family.export:
        with pytest.raises(LofopError, match=ALTERNATIVE):
            model.export(tmp_path / f"model{suffix}", format=fmt)
        return
    path = model.export(tmp_path / f"model{suffix}", format=fmt, **options)
    assert path.stat().st_size > 1000 and path.suffix == suffix
    if fmt == "onnx":
        picture = Image.new("RGB", (90, 70), (120, 80, 40))
        assert LOFOP(str(path)).predict(picture)[0].orig_shape == (70, 90)
    if fmt == "litert":
        graph = model.export_module() if hasattr(model, "export_module") else None
        if isinstance(model, Detector):
            graph = as_export_module(model.model)
        for file in sorted(tmp_path.glob("*.tflite")):  # a text model has two
            run_litert(file, graph)


def run_litert(path, graph=None):
    """Run a LiteRT file, and compare it with the PyTorch graph it came from."""
    interpreter = pytest.importorskip("ai_edge_litert.interpreter").Interpreter(str(path))
    interpreter.allocate_tensors()
    [inputs] = interpreter.get_input_details()
    images = torch.rand(*inputs["shape"].tolist(), generator=torch.Generator().manual_seed(0))
    interpreter.set_tensor(inputs["index"], images.numpy())
    interpreter.invoke()
    found = [interpreter.get_tensor(o["index"]) for o in interpreter.get_output_details()]
    assert found and all(np.isfinite(output).all() for output in found)
    if graph is None:
        return
    with torch.no_grad():
        expected = {tuple(output.shape): output.numpy() for output in graph(images)}
    assert {output.shape for output in found} == set(expected)
    for output in found:
        np.testing.assert_allclose(output, expected[output.shape], atol=5e-3, rtol=1e-3)


@EACH
def test_the_cpp_sdk_runs_or_refuses_the_export(family, built, tmp_path):
    binary = os.environ.get("LOFOP_CPP_PARITY_DUMP")
    if not binary or not family.runtime:
        pytest.skip("needs LOFOP_CPP_PARITY_DUMP and an ONNX export")
    options = {"image_size": 128} if family.name == "docTR" else {}
    path = built(family).export(tmp_path / "model.onnx", format="onnx", **options)
    image = tmp_path / "image.ppm"
    Image.new("RGB", (90, 70), (120, 80, 40)).save(image)
    done = subprocess.run([binary, str(path), str(image), "0.25", "10"], capture_output=True,
                          text=True)
    if family.cpp:
        assert done.returncode == 0, done.stderr
    else:
        assert done.returncode != 0
        assert "LOFOP(" in done.stderr + done.stdout and "Python" in done.stderr + done.stdout


# -- what does not, and says so --------------------------------------------------------


@EACH
def test_missing_training_actions_name_an_alternative(family, built, tmp_path, monkeypatch):
    model = built(family)
    data = families.write_data(tmp_path, family.name, images=1)
    started = []
    model.add_callback("train.start", started.append)

    def refused(match=ALTERNATIVE, **options):
        with pytest.raises(LofopError, match=match):
            model.train(train_data=data, val_data=data, epochs=1, **{"device": "cpu", **options})

    if not family.train:
        refused()
        return
    if not family.resume:
        refused(r"last weights instead: LOFOP\('", resume=True)
    if not family.multi_gpu:
        refused("one GPU.*RF-DETR models train on several", devices=2)
        refused("one GPU", device=[0, 1])
        monkeypatch.setenv("WORLD_SIZE", "2")  # torchrun: two copies of the same run
        refused("one GPU")
    elif family.name != "RF-DETR":
        refused("torchrun", devices=2)
    refused("devices=2, strategy|torchrun", device="0,1")
    assert not started


def test_one_device_is_no_multi_gpu_run(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    for family in FAMILIES:
        for device in (None, "cpu", "cuda:1", 0, [0]):
            check_training(family.name, {"devices": 1, "resume": None}, device)
    monkeypatch.setenv("WORLD_SIZE", "2")  # these start one process per GPU
    for name in ("LOFOP", "LF-DETR", "RF-DETR"):
        check_training(name, {"resume": True}, "cuda")
