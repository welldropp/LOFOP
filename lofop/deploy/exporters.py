"""Pluggable export targets: the ``EXPORTERS`` registry.

Every deployment format is an :class:`Exporter` registered in
:data:`lofop.registries.EXPORTERS` under its format name, so
``Detector.export(format=...)`` (and the CLI) reach any target the same way,
and a plugin adds one without touching LOFOP::

    from lofop.deploy.exporters import Exporter, ExportConfig
    from lofop.registries import EXPORTERS

    @EXPORTERS.register(name="openvino")
    class OpenVinoExporter(Exporter):
        format = "openvino"
        suffix = ".xml"
        supports_half = True

        def export(self, model, path, config, **kwargs):
            onnx_path = path.with_suffix(".onnx")
            EXPORTERS.get("onnx")().export(model, onnx_path, config)
            ...  # convert with OpenVINO, write `path`
            return path

Built in: ``onnx`` and ``tensorrt`` (alias ``engine``). This module is
torch-free; each exporter imports its toolchain inside :meth:`Exporter.export`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from lofop.core.exceptions import LofopError
from lofop.registries import EXPORTERS

__all__ = ["ExportConfig", "Exporter", "OnnxExporter", "TensorRTExporter", "get_exporter"]


@dataclass
class ExportConfig:
    """Options for :meth:`lofop.Detector.export`, with IDE-visible defaults.

    Attributes:
        format: Registered exporter name (``onnx``, ``tensorrt``, ...).
        half: Export FP16 weights/kernels, where the format supports it.
        int8: Export INT8 kernels, where the format supports it (TensorRT
            needs ``calibration_inputs`` in ``extra``).
        dynamic: Symbolic batch/height/width axes, where supported.
        image_size: Input resolution; defaults to the detector's.
        opset: ONNX opset for ONNX-based formats.
        verify: Check the exported model numerically against PyTorch.
        extra: Format-specific options passed through to the exporter.
    """

    format: str = "onnx"
    half: bool = False
    int8: bool = False
    dynamic: bool = False
    image_size: int | None = None
    opset: int = 18
    verify: bool = True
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
                f"The {self.format} exporter does not support {', '.join(unsupported)}",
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


@EXPORTERS.register(name="tensorrt", aliases=("engine",))
class TensorRTExporter(Exporter):
    """Serialized TensorRT engine, built through an ONNX intermediate."""

    format = "tensorrt"
    suffix = ".engine"
    supports_half = True
    supports_int8 = True

    def export(self, model: Any, path: Path, config: ExportConfig, **metadata: Any) -> Path:
        from lofop.deploy.tensorrt_export import export_tensorrt

        return export_tensorrt(
            model, path, image_size=config.image_size or 640,
            fp16=config.half, int8=config.int8, **config.extra,
        )


def get_exporter(name: str) -> Exporter:
    """An instance of the exporter registered as ``name``.

    Raises:
        LofopError: For an unknown format, listing the registered ones.
    """
    key = name.lower()
    if key not in EXPORTERS:
        raise LofopError(f"Unknown export format {name!r}", context={"known": sorted(EXPORTERS)})
    return EXPORTERS.get(key)()


def exporter_for_path(path: str | Path) -> str | None:
    """The registered format whose suffix matches ``path``, if exactly one does."""
    suffix = Path(path).suffix.lower()
    matches = {
        EXPORTERS.get(name).format for name in EXPORTERS
        if suffix and getattr(EXPORTERS.get(name), "suffix", "") == suffix
    }
    return matches.pop() if len(matches) == 1 else None
