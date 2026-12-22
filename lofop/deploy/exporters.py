"""Pluggable export targets: the ``EXPORTERS`` registry.

Every deployment format is an :class:`Exporter` registered in
:data:`lofop.registries.EXPORTERS` under its format name, so
``Detector.export(format=...)`` (and the CLI) reach any target the same way,
and a plugin adds one without touching LOFOP::

    from lofop.deploy.exporters import Exporter, ExportConfig, intermediate_onnx
    from lofop.registries import EXPORTERS

    @EXPORTERS.register(name="openvino")
    class OpenVinoExporter(Exporter):
        format = "openvino"
        suffix = ".xml"
        supports_half = True

        def export(self, model, path, config, **kwargs):
            with intermediate_onnx(path) as onnx_path:  # never touches model.onnx
                EXPORTERS.get("onnx")().export(model, onnx_path, config)
                ...  # convert with OpenVINO, write `path`
            return path

Built in:

========================  =========  ==========================================
format (aliases)          suffix     toolchain
========================  =========  ==========================================
``onnx``                  .onnx      onnx + onnxruntime (installed by default)
``openvino``              .xml       ``pip install "lofop[openvino]"``
``litert`` (``tflite``)   .tflite    ``pip install "lofop[litert]"``
``torch_export`` (``pt2``) .pt2      PyTorch (``torch.export.load``)
``torchscript``           .torchscript  PyTorch before 2.16 (LibTorch C++ loads it)
========================  =========  ==========================================

Every format records the model's contract -- task, class names, image size,
preprocessing, LOFOP version -- where the format can hold it: ONNX
``metadata_props``, OpenVINO ``rt_info``, an extra file in a ``.pt2`` or
TorchScript archive (``lofop.json``), and a ``<name>.lofop.json`` file next to a LiteRT model.

This module is torch-free; each exporter imports its toolchain inside
:meth:`Exporter.export`.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

from lofop.core.exceptions import LofopError, missing_dependency
from lofop.registries import EXPORTERS

__all__ = [
    "ExportConfig", "Exporter", "OnnxExporter", "OpenVinoExporter",
    "LiteRTExporter", "TorchExportExporter", "TorchScriptExporter", "get_exporter",
    "exporter_for_path",
]


@dataclass
class ExportConfig:
    """Options for :meth:`lofop.Detector.export`, with IDE-visible defaults.

    Attributes:
        format: Registered exporter name (``onnx``, ``openvino``, ...).
        half: Export FP16 weights/kernels, where the format supports it.
        int8: Export INT8 kernels, for plugin formats that support it; no
            built-in format does.
        dynamic: Symbolic batch/height/width axes, where supported.
        image_size: Input resolution; defaults to the detector's.
        opset: ONNX opset for ONNX-based formats.
        verify: Check the exported model numerically against PyTorch.
        nms_free: ``True`` requires an NMS-free graph (``lofop-n/s/m/ex``
            and their seg / pose variants, ``lofop-mb-n/s``, LF-DETR,
            ``lofop-q-*``, RT-DETR, RF-DETR): one box per slot that a
            runtime only thresholds and sorts, marked
            ``output_format: query``. ``False`` requires a dense graph that
            needs NMS. ``None`` (default) exports whichever the model decodes.
            The CNN models among them have both branches and decode with
            NMS by default, so either request picks one (``True``: the
            one-to-one branch, ``False``: the one-to-many branch); a request
            another model cannot meet raises :class:`LofopError` naming the
            models that can.
        extra: Format-specific options passed through to the exporter.
    """

    format: str = "onnx"
    half: bool = False
    int8: bool = False
    dynamic: bool = False
    image_size: int | None = None
    opset: int = 18
    verify: bool = True
    nms_free: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Exporter:
    """Base class for an export target.

    Subclasses set the class attributes and implement :meth:`export`;
    :meth:`check` rejects options the format cannot honour before any work
    starts.
    """

    format: ClassVar[str] = ""
    suffix: ClassVar[str] = ""
    supports_half: ClassVar[bool] = False
    supports_int8: ClassVar[bool] = False
    supports_dynamic: ClassVar[bool] = False

    def check(self, config: ExportConfig) -> None:
        """Raise :class:`LofopError` for options this format does not support."""
        unsupported = [
            option for option, wanted, supported in (
                ("half", config.half, self.supports_half),
                ("int8", config.int8, self.supports_int8),
                ("dynamic", config.dynamic, self.supports_dynamic),
            ) if wanted and not supported
        ]
        if unsupported:
            capable = sorted({
                EXPORTERS.get(name).format for name in EXPORTERS
                if all(getattr(EXPORTERS.get(name), f"supports_{o}", False) for o in unsupported)
            })
            raise LofopError(
                f"The {self.format} exporter does not support {', '.join(unsupported)}"
                + ("" if capable else "; no registered format does"),
                context={"format": self.format, "formats_that_do": capable},
            )

    def export(self, model: Any, path: Path, config: ExportConfig, **metadata: Any) -> Path:
        """Write ``model`` to ``path``; return the written path."""
        raise NotImplementedError


@EXPORTERS.register(name="onnx")
class OnnxExporter(Exporter):
    """Dense ``(boxes, scores)`` ONNX graph; NMS runs in the runtime."""

    format = "onnx"
    suffix = ".onnx"
    supports_dynamic = True

    def export(self, model: Any, path: Path, config: ExportConfig, **metadata: Any) -> Path:
        from lofop.deploy.onnx_export import export_onnx

        return export_onnx(
            model, path, image_size=config.image_size or 640, opset=config.opset,
            dynamic=config.dynamic, verify=config.verify, metadata=metadata or None,
            **config.extra,
        )


@contextlib.contextmanager
def intermediate_onnx(target: str | Path, keep: bool = False) -> Iterator[Path]:
    """The path for the ONNX file a conversion to ``target`` goes through.

    It lives in a scratch folder beside ``target``, removed afterwards, so
    exporting ``model.xml`` never overwrites or deletes a
    ``model.onnx`` exported before it. ``keep`` leaves it next to ``target``.
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if keep:
        yield target.with_suffix(".onnx")
        return
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".lofop-export-") as scratch:
        yield Path(scratch) / f"{target.stem}.onnx"


def _import(module: str, package: str, extra: str, fmt: str) -> Any:
    import importlib

    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        raise missing_dependency(package, extra, feature=f"{fmt} export") from exc


def _contract(model: Any, metadata: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """``(export module, full metadata)`` for ``model``."""
    from lofop.deploy.onnx_export import as_export_module

    module = as_export_module(model).cpu().eval()
    return module, {**module.contract(), **metadata}


@EXPORTERS.register(name="openvino")
class OpenVinoExporter(Exporter):
    """OpenVINO IR (``.xml`` + ``.bin``) for Intel CPUs, iGPUs and NPUs.

    Converted from the verified ONNX graph, so the IR has the same outputs
    and contract; ``half=True`` stores FP16 weights.
    """

    format = "openvino"
    suffix = ".xml"
    supports_half = True
    supports_dynamic = True

    def export(self, model: Any, path: Path, config: ExportConfig, **metadata: Any) -> Path:
        openvino = _import("openvino", "OpenVINO", "openvino", self.format)
        from lofop.deploy.onnx_export import export_onnx

        path = Path(path)
        _, full = _contract(model, metadata)
        extra = dict(config.extra)
        keep_onnx = bool(extra.pop("keep_onnx", False))
        with intermediate_onnx(path, keep=keep_onnx) as onnx_path:
            export_onnx(
                model, onnx_path, image_size=config.image_size or 640, opset=config.opset,
                dynamic=config.dynamic, verify=config.verify, metadata=metadata or None, **extra,
            )
            converted = openvino.convert_model(str(onnx_path))
            for key, value in full.items():
                converted.set_rt_info(json.dumps(value), ["lofop", key])
            openvino.save_model(converted, str(path), compress_to_fp16=config.half)
        return path


@contextlib.contextmanager
def _litert_operations() -> Iterator[None]:
    """Keep out of the graph two things LiteRT cannot run; both occur in D-FINE.

    transformers compares feature sizes while the model runs. An exported graph has
    fixed sizes, and the variable is transformers' documented switch. A top-k of which
    only the values are used becomes a sort, which the LiteRT runtime lacks; taken
    through its indices, the same values come from an operation it has.
    """
    import torch
    from torch.overrides import TorchFunctionMode

    class TopKByIndex(TorchFunctionMode):
        def __torch_function__(self, func: Any, types: Any, args: Any = (),
                               kwargs: Any = None) -> Any:
            result = func(*args, **(kwargs or {}))
            if func not in (torch.topk, torch.Tensor.topk):
                return result
            options = dict(zip(("input", "k", "dim"), args), **(kwargs or {}))
            values = options.get("input", options.get("self"))
            taken = values.gather(options.get("dim", -1), result.indices)
            return type(result)((taken, result.indices))

    name = "TRANSFORMERS_DISABLE_TORCH_CHECK"
    before = os.environ.get(name)
    os.environ[name] = "1"
    try:
        with TopKByIndex():
            yield
    finally:
        if before is None:
            del os.environ[name]
        else:
            os.environ[name] = before


@EXPORTERS.register(name="litert", aliases=("tflite",))
class LiteRTExporter(Exporter):
    """LiteRT (TensorFlow Lite) flatbuffer for Android, iOS and ARM NPUs.

    Converted straight from PyTorch with Google's ``litert-torch``
    (formerly ``ai-edge-torch``); the contract is written next to the model
    as ``<name>.lofop.json``, since ``.tflite`` files have no metadata slot
    LiteRT runtimes read.
    """

    format = "litert"
    suffix = ".tflite"

    def export(self, model: Any, path: Path, config: ExportConfig, **metadata: Any) -> Path:
        try:
            converter = _import("litert_torch", "litert-torch", "litert", self.format)
        except LofopError:
            converter = _import("ai_edge_torch", "litert-torch", "litert", self.format)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        module, full = _contract(model, metadata)
        example = module.example(config.image_size or 640)
        try:
            with _litert_operations():
                converter.convert(module, (example,)).export(str(path))
        except Exception as exc:
            raise LofopError(f"LiteRT conversion failed: {exc}",
                             context={"target": str(path)}) from exc
        sidecar = path.with_name(f"{path.stem}.lofop.json")
        sidecar.write_text(json.dumps(full, indent=2))
        return path


@EXPORTERS.register(name="torch_export", aliases=("pt2",))
class TorchExportExporter(Exporter):
    """PyTorch's own export format (``torch.export``), a ``.pt2`` file.

    The successor of TorchScript: ``torch.export.load(path).module()`` runs it, and
    ExecuTorch and AOTInductor take it as their input. The input size and the batch of
    one image are fixed. The contract is stored in the archive as the extra file
    ``lofop.json`` (``torch.export.load(path, extra_files={"lofop.json": ""})``).
    """

    format = "torch_export"
    suffix = ".pt2"

    def export(self, model: Any, path: Path, config: ExportConfig, **metadata: Any) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        module, full = _contract(model, metadata)
        size = config.image_size or 640
        save_torch_export(module, module.example(size), path, full)
        if config.verify:
            import torch

            _verify_outputs(module, torch.export.load(str(path)).module(), size, config,
                            "torch_export")
        return path


def save_torch_export(module: Any, example: Any, path: Path, contract: dict[str, Any]) -> None:
    """Export ``module`` with ``torch.export`` and save it with ``contract`` inside."""
    import torch

    try:
        with torch.no_grad():
            program = torch.export.export(module, (example,), strict=False)
        torch.export.save(program, str(path), extra_files={"lofop.json": json.dumps(contract)})
    except Exception as exc:
        raise LofopError(f"torch.export failed: {exc}", context={"target": str(path)}) from exc


@EXPORTERS.register(name="torchscript")
class TorchScriptExporter(Exporter):
    """TorchScript module for LibTorch (C++) and PyTorch Mobile.

    Only for PyTorch versions that still have ``torch.jit.trace``; 2.16 removed it,
    and there the error recommends ``torch_export`` or ``onnx``. Traced at a fixed
    input size and checked against the eager module; the contract is stored in the
    archive as the extra file ``lofop.json``
    (``torch::jit::load(path, device, extra_files)`` reads it).
    """

    format = "torchscript"
    suffix = ".torchscript"

    def export(self, model: Any, path: Path, config: ExportConfig, **metadata: Any) -> Path:
        require_torchscript()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        module, full = _contract(model, metadata)
        size = config.image_size or 640
        save_torchscript(module, module.example(size), path, full)
        if config.verify:
            import torch

            _verify_outputs(module, torch.jit.load(str(path)), size, config, "TorchScript")
        return path


def has_torchscript() -> bool:
    """Whether this PyTorch can still write TorchScript; 2.16 removed ``torch.jit.trace``."""
    import torch

    return hasattr(getattr(torch, "jit", None), "trace")


def require_torchscript() -> None:
    """Raise :class:`LofopError` when this PyTorch can no longer write TorchScript."""
    if not has_torchscript():
        import torch

        raise LofopError(
            f"PyTorch {torch.__version__} can no longer write TorchScript: torch.jit.trace was "
            "removed. Use format='torch_export' (a .pt2 file for PyTorch) or format='onnx' "
            "(every other runtime)")


def save_torchscript(module: Any, example: Any, path: Path, contract: dict[str, Any]) -> None:
    """Trace ``module`` and save it as TorchScript with ``contract`` inside."""
    import torch

    require_torchscript()
    try:
        with torch.no_grad():
            traced = torch.jit.trace(module, (example,), check_trace=False, strict=False)
        torch.jit.save(traced, str(path), _extra_files={"lofop.json": json.dumps(contract)})
    except Exception as exc:
        raise LofopError(f"TorchScript export failed: {exc}",
                         context={"target": str(path)}) from exc


def _verify_outputs(module: Any, loaded: Any, image_size: int, config: ExportConfig,
                    label: str) -> None:
    """Compare a reloaded export with the PyTorch module it came from, on a new input."""
    import torch

    from lofop.deploy.onnx_export import scaled_difference

    tolerance = float(config.extra.get("tolerance", module.tolerance))
    probe = module.example(image_size)
    with torch.no_grad():
        expected, actual = module(probe), loaded(probe)
    expected = expected if isinstance(expected, (tuple, list)) else (expected,)
    actual = actual if isinstance(actual, (tuple, list)) else (actual,)
    diff = max(float(scaled_difference(a, b)) for a, b in zip(expected, actual))
    if diff > tolerance:
        raise LofopError(f"{label} outputs diverge from eager outputs",
                         context={"max_diff": diff, "tolerance": tolerance})


# TensorRT names and engine suffixes: offered up to 1.3.2, refused with the
# reason since. A plugin that registers one of them takes precedence.
_TENSORRT = frozenset({"tensorrt", "engine", "plan", "trt"})
TENSORRT_REMOVED = (
    "LOFOP no longer supports TensorRT: it is under NVIDIA's proprietary licence, and every "
    "format LOFOP offers is open source. On NVIDIA GPUs, export to ONNX and run it with ONNX "
    "Runtime: LOFOP('model.onnx', device='cuda')"
)


def get_exporter(name: str) -> Exporter:
    """An instance of the exporter registered as ``name``.

    Raises:
        LofopError: For an unknown format, listing the registered ones.
    """
    key = name.lower()
    if key not in EXPORTERS and key in _TENSORRT:
        raise LofopError(TENSORRT_REMOVED, context={"known": sorted(EXPORTERS)})
    if key not in EXPORTERS:
        raise LofopError(f"Unknown export format {name!r}", context={"known": sorted(EXPORTERS)})
    return EXPORTERS.get(key)()


def prepare_export(
    path: str | Path | None,
    *,
    format: str | None = None,
    half: bool | None = None,
    int8: bool | None = None,
    dynamic: bool | None = None,
    config: ExportConfig | None = None,
    default_image_size: int | None = None,
    nms_free_graph: bool | None = None,
    **kwargs: Any,
) -> tuple[Exporter, ExportConfig, Path]:
    """Resolve ``export()`` arguments into ``(exporter, config, target path)``.

    The format comes from ``format``, else ``config.format``, else the path
    suffix, else ONNX. ``image_size``/``opset``/``verify`` keywords set the
    config fields, ``fp16`` aliases ``half``, and anything else goes to the
    exporter through ``config.extra``. Options the format cannot honour are
    rejected here, before any work.

    ``nms_free_graph`` says whether the caller's model exports an NMS-free
    graph; a ``nms_free`` request it cannot meet is rejected.
    """
    cfg = replace(config) if config is not None else ExportConfig()
    cfg.extra = dict(cfg.extra)
    if "fp16" in kwargs:
        half = bool(kwargs.pop("fp16")) if half is None else half
    for name in ("image_size", "opset", "verify", "nms_free"):
        if name in kwargs:
            setattr(cfg, name, kwargs.pop(name))
    cfg.extra.update(kwargs)
    for name, value in (("half", half), ("int8", int8), ("dynamic", dynamic)):
        if value is not None:
            setattr(cfg, name, bool(value))
    fmt = format or (config.format if config is not None else None)
    if not fmt and path is not None:
        suffix = Path(path).suffix.lower().lstrip(".")
        # An engine path must not fall back to ONNX under a name it is not.
        fmt = exporter_for_path(path) or (suffix if suffix in _TENSORRT else None)
    fmt = fmt or "onnx"
    exporter = get_exporter(fmt)
    cfg.format = exporter.format
    cfg.image_size = cfg.image_size or default_image_size
    exporter.check(cfg)
    _check_nms_free(cfg.nms_free, nms_free_graph)
    target = Path(path) if path is not None else Path("runs/export") / f"model{exporter.suffix}"
    return exporter, cfg, target


def _check_nms_free(requested: bool | None, graph_is_nms_free: bool | None) -> None:
    if requested is None or graph_is_nms_free is None or bool(requested) == graph_is_nms_free:
        return
    if requested:
        raise LofopError(
            "nms_free=True needs an NMS-free model; this one is dense (its boxes go "
            "through NMS)",
            context={"nms_free_models": "lofop-n/s/m/ex and their seg / pose variants, "
                                        "lofop-mb-n/s, lf-detr-n/s/ex, "
                                        "lf-detr-seg/-s-seg/-ex-seg, lofop-q-n/s, "
                                        "lofop-mbq-n, rtdetr-*, rfdetr-*"},
        )
    raise LofopError(
        "nms_free=False asks for a dense graph, but this model is NMS-free: it has one "
        "box per query slot and no NMS to keep; omit nms_free",
    )


def exporter_for_path(path: str | Path) -> str | None:
    """The registered format whose suffix matches ``path``, if exactly one does."""
    suffix = Path(path).suffix.lower()
    matches = {
        EXPORTERS.get(name).format for name in EXPORTERS
        if suffix and getattr(EXPORTERS.get(name), "suffix", "") == suffix
    }
    return matches.pop() if len(matches) == 1 else None
