"""``format="torch_export"`` (.pt2) and what happens where TorchScript is gone."""

import json

import pytest

torch = pytest.importorskip("torch")

from lofop import LOFOP, __version__  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.deploy import exporters  # noqa: E402
from lofop.deploy.onnx_export import as_export_module  # noqa: E402

SIZE = 64


def build(name):
    torch.manual_seed(0)
    return LOFOP(name, num_classes=3, image_size=SIZE, class_names=["a", "b", "c"], device="cpu")


@pytest.fixture
def without_torchscript(monkeypatch):
    """This PyTorch as 2.16 is: no torch.jit.trace, save or load."""
    for name in ("trace", "save", "load", "script"):
        monkeypatch.delattr(torch.jit, name, raising=False)


@pytest.mark.parametrize("name, task, layout", [
    ("lofop-n", "detect", "dense"), ("lofop-seg", "segment", "dense"),
    ("lofop-pos", "pose", "dense"), ("lf-detr-n", "detect", "query")])
def test_a_pt2_file_keeps_the_outputs_and_the_contract(tmp_path, without_torchscript, name, task,
                                                       layout):
    model = build(name)
    path = model.export(tmp_path / "model.pt2")  # the suffix is enough
    files = {"lofop.json": ""}
    program = torch.export.load(str(path), extra_files=files)
    contract = json.loads(files["lofop.json"])
    assert contract["task"] == task and contract["output_format"] == layout
    assert contract["class_names"] == ["a", "b", "c"] and contract["image_size"] == SIZE
    assert contract["version"] == __version__
    probe = torch.rand(1, 3, SIZE, SIZE)
    with torch.no_grad():
        expected, found = as_export_module(model.model)(probe), program.module()(probe)
    assert len(expected) == len(found)
    for want, got in zip(expected, found):
        assert torch.allclose(want.float(), got.float(), atol=1e-4)


def test_an_nms_free_request_is_kept(tmp_path):
    path = build("lofop-n").export(tmp_path / "model.pt2", nms_free=True)
    files = {"lofop.json": ""}
    torch.export.load(str(path), extra_files=files)
    contract = json.loads(files["lofop.json"])
    assert contract["output_format"] == "query" and contract["nms_free"] is True


def test_a_text_model_writes_both_parts(tmp_path, without_torchscript):
    model = LOFOP("lofop-ocr-n", device="cpu")
    path = model.export(tmp_path / "ocr.pt2", image_size=128)
    assert path.name == "ocr.pt2" and (tmp_path / "ocr.rec.pt2").exists()
    files = {"lofop.json": ""}
    detector = torch.export.load(str(path), extra_files=files).module()
    contract = json.loads(files["lofop.json"])
    assert contract["ocr"]["recognition"]["file"] == "ocr.rec.pt2"
    assert detector(torch.rand(1, 3, 128, 128)).shape[-2:] == (128, 128)


def test_a_file_that_differs_is_refused(tmp_path, monkeypatch):
    load = torch.export.load

    class Wrong(torch.nn.Module):
        def __init__(self, program):
            super().__init__()
            self.inner = program.module()

        def module(self):
            return lambda images: [output + 0.1 for output in self.inner(images)]

    monkeypatch.setattr(torch.export, "load", lambda path: Wrong(load(path)))
    model = build("lofop-n")
    with pytest.raises(LofopError, match="torch_export outputs diverge"):
        model.export(tmp_path / "model.pt2")
    assert model.export(tmp_path / "model.pt2", verify=False).exists()


def test_options_it_does_not_have_are_refused(tmp_path):
    for option in ("half", "int8", "dynamic"):
        with pytest.raises(LofopError, match=f"does not support {option}"):
            build("lofop-n").export(tmp_path / "model.pt2", **{option: True})


@pytest.mark.parametrize("name", ["lofop-n", "lofop-ocr-n"])
def test_torchscript_names_what_to_use_instead(tmp_path, without_torchscript, name):
    model = LOFOP(name, device="cpu")
    with pytest.raises(LofopError, match=r"format='torch_export'.*format='onnx'"):
        model.export(tmp_path / "model.torchscript", format="torchscript")
    assert not list(tmp_path.iterdir())
    assert not exporters.has_torchscript()


def test_rfdetr_reaches_openvino_without_torchscript(tmp_path, without_torchscript):
    openvino = pytest.importorskip("openvino")
    rfdetr = pytest.importorskip("rfdetr")
    model = LOFOP("rfdetr-nano", device="cpu", rf_model=rfdetr.RFDETRNano(
        pretrain_weights=None, num_classes=2, resolution=64, dec_layers=1, device="cpu"))
    path = model.export(tmp_path / "model.xml", half=True)
    assert path == tmp_path / "model.xml" and (tmp_path / "model.bin").exists()
    assert not list(tmp_path.glob("*.onnx"))
    network = openvino.compile_model(str(path), "CPU")
    boxes, scores = network(torch.rand(1, 3, 64, 64).numpy()).values()
    assert boxes.shape == (1, 300, 4) and scores.shape[:2] == (1, 300)
