"""ONNX export through torch.export (dynamo) with a legacy fallback (audit A15)."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from lofop import LOFOP  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.deploy import onnx_export  # noqa: E402
from lofop.deploy.onnx_export import export_onnx  # noqa: E402


def _exporter_used(caplog) -> str:
    lines = [r.getMessage() for r in caplog.records if "Exported ONNX model" in r.getMessage()]
    assert lines, "no export log line"
    return lines[-1].rsplit("exporter=", 1)[1].rstrip(")")


def _legacy_warnings(caught) -> list:
    return [w for w in caught if issubclass(w.category, DeprecationWarning)
            and "TorchScript-based ONNX export" in str(w.message)]


def test_default_export_uses_torch_export_without_deprecation(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="lofop.deploy.onnx_export")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        LOFOP("lofop-n").export(tmp_path / "m.onnx", image_size=64)

    assert _exporter_used(caplog) == "dynamo"
    assert not _legacy_warnings(caught)
    # One self-contained file: no external-data sidecar next to it.
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.onnx"]


def test_opsets_below_18_use_the_legacy_exporter(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="lofop.deploy.onnx_export")
    LOFOP("lofop-n").export(tmp_path / "m.onnx", image_size=64, opset=17)

    assert _exporter_used(caplog) == "legacy"


def test_the_legacy_exporter_can_be_chosen(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="lofop.deploy.onnx_export")
    export_onnx(LOFOP("lofop-n").model, tmp_path / "m.onnx", image_size=64, exporter="legacy")

    assert _exporter_used(caplog) == "legacy"


def test_unknown_exporters_are_refused(tmp_path):
    with pytest.raises(LofopError, match="Unknown ONNX exporter"):
        export_onnx(LOFOP("lofop-n").model, tmp_path / "m.onnx", exporter="tracing")


@pytest.mark.parametrize("name", ["lofop-n", "lofop-seg", "lf-detr-n"])
def test_dynamic_dynamo_graphs_take_any_batch_and_size(tmp_path, caplog, name):
    caplog.set_level(logging.INFO, logger="lofop.deploy.onnx_export")
    path = LOFOP(name).export(tmp_path / "m.onnx", image_size=64, dynamic=True)
    assert _exporter_used(caplog) == "dynamo"

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    batch, _, height, width = session.get_inputs()[0].shape
    assert all(isinstance(d, str) for d in (batch, height, width))  # all symbolic
    boxes = session.run(None, {"images": np.random.rand(3, 3, 96, 160).astype(np.float32)})[0]
    assert boxes.shape[0] == 3


def test_auto_falls_back_to_legacy_when_dynamo_fails(tmp_path, caplog, monkeypatch):
    real = onnx_export._export_graph

    def failing_dynamo(*args, exporter, **kwargs):
        if exporter == "dynamo":
            raise LofopError("ONNX export failed: simulated")
        return real(*args, exporter=exporter, **kwargs)

    monkeypatch.setattr(onnx_export, "_export_graph", failing_dynamo)
    caplog.set_level(logging.INFO, logger="lofop.deploy.onnx_export")
    path = LOFOP("lofop-n").export(tmp_path / "m.onnx", image_size=64)

    assert path.is_file()
    assert _exporter_used(caplog) == "legacy"
    assert any("did not succeed" in r.getMessage() for r in caplog.records)


def test_an_explicit_exporter_does_not_fall_back(tmp_path, monkeypatch):
    def failing(*args, **kwargs):
        raise LofopError("ONNX export failed: simulated")

    monkeypatch.setattr(onnx_export, "_export_graph", failing)
    with pytest.raises(LofopError, match="simulated"):
        export_onnx(LOFOP("lofop-n").model, tmp_path / "m.onnx", exporter="dynamo")
