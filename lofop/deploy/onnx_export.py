"""ONNX export for LOFOP models: detection, segmentation and pose.

The exported graph contains the full network plus box decoding -- everything
that is tensor-shaped and runtime-friendly. NMS deliberately stays OUTSIDE
the graph: runtimes disagree on NMS operator support and thresholds are a
deployment-time decision, so the graph outputs dense ``(boxes, scores)`` and
:func:`lofop.deploy.postprocess.postprocess_dense` finishes the job with
LOFOP's native C++ NMS (torch-free, works next to any ONNX runtime).

Export is fixed-resolution by default: pyramid decode points are baked in for
one input size, which is what edge runtimes (TensorRT, OpenVINO) want anyway.
Pass ``dynamic=True`` for a graph with symbolic batch/height/width axes -- the
grid points are recomputed from the input shape at run time -- for servers that
must accept variable input sizes. Dynamic export is verified at two resolutions
so a graph that silently baked in one size cannot pass.

Segmentation graphs add per-location mask ``coefficients`` and the shared
``prototypes``; pose graphs add decoded ``keypoints``. The runtime assembles
masks and skeletons for the detections NMS keeps (see
:mod:`lofop.runtime.detector`). Every file records its contract -- task,
output layout, preprocessing -- as ``lofop.*`` metadata, so a runtime never
has to guess how to read it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from lofop.core.exceptions import LofopError
from lofop.core.logging import get_logger
from lofop.models.detector import LofopDetect, flatten_levels

logger = get_logger(__name__)


class ExportModule(nn.Module):
    """A module with a fixed, documented set of graph outputs, ready to export.

    Every exporter (ONNX, TensorRT, OpenVINO, LiteRT, TorchScript) traces one
    of these, so a new model family only has to describe its outputs once.

    Attributes:
        output_names: Graph output names, in the order ``forward`` returns them.
        dynamic_axes: ONNX dynamic axes for ``dynamic=True`` export.
        tolerance: Default verification tolerance for this graph.
    """

    output_names: tuple[str, ...] = ()
    dynamic_axes: dict[str, dict[int, str]] = {}
    tolerance: float = 1e-4

    def contract(self) -> dict[str, Any]:
        """Metadata describing how a runtime must feed and read this graph.

        Stored in the exported file (``lofop.<key>`` entries) and read by
        :class:`lofop.runtime.Detector`: ``task`` (``detect`` / ``segment`` /
        ``pose``), ``output_format`` (``dense``: per-location boxes and class
        scores, NMS outside; ``query``: a fixed set of query slots, top-k
        outside) and ``preprocess`` (``resize``: ``letterbox`` or
        ``stretch``; optional ``mean``/``std`` applied after scaling to
        ``[0, 1]``).
        """
        raise NotImplementedError

    def example(self, image_size: int) -> Tensor:
        """A random input of the graph's shape."""
        return torch.rand(1, 3, image_size, image_size)


class DenseExportWrapper(ExportModule):
    """Wraps a LOFOP model into an ONNX-friendly dense-output module.

    Outputs, for a (B, 3, S, S) letterboxed input in ``[0, 1]``:
        boxes: (B, N, 4) decoded xyxy boxes in input pixels.
        scores: (B, N, C) quality-fused class scores in [0, 1].

    Segmentation models (:class:`~lofop.models.LofopSegment`) add
        coefficients: (B, N, P) mask coefficients per location, and
        prototypes: (B, P, S/4, S/4) prototype masks;
    a detection's mask is ``sigmoid(coefficients . prototypes)`` cropped to
    its box and thresholded at the stored ``mask_threshold``.

    Pose models (:class:`~lofop.models.LofopPose`) add
        keypoints: (B, N, K, 3) ``(x, y, visibility probability)`` per
        location, in input pixels.
    """

    def __init__(self, model: LofopDetect) -> None:
        super().__init__()
        self.model = model
        self.task = (
            "segment" if hasattr(model, "mask_head")
            else "pose" if hasattr(model, "keypoint_head") else "detect"
        )
        extra = {"segment": ("coefficients", "prototypes"), "pose": ("keypoints",)}
        self.output_names = ("boxes", "scores") + extra.get(self.task, ())
        self.dynamic_axes = {
            "images": {0: "batch", 2: "height", 3: "width"},
            "boxes": {0: "batch", 1: "num_points"},
            "scores": {0: "batch", 1: "num_points"},
            "coefficients": {0: "batch", 1: "num_points"},
            "prototypes": {0: "batch", 2: "proto_height", 3: "proto_width"},
            "keypoints": {0: "batch", 1: "num_points"},
        }
        self.eval()

    def contract(self) -> dict[str, Any]:
        contract: dict[str, Any] = {
            "task": self.task, "output_format": "dense",
            "preprocess": {"resize": "letterbox"},
        }
        if self.task == "segment":
            contract["mask_threshold"] = float(self.model.mask_threshold)
        if self.task == "pose":
            contract["num_keypoints"] = int(self.model.keypoint_head.num_keypoints)
        return contract

    def forward(self, images: Tensor) -> tuple[Tensor, ...]:
        features = self.model._features(images)
        cls_out, box_out, quality_out = self.model.head(features)
        points, strides = self.model.head.level_points(cls_out)
        cls, box, quality = self.model._flatten(cls_out, box_out, quality_out)
        scores = (cls.sigmoid() * quality.sigmoid().unsqueeze(-1)).sqrt()
        batch = images.shape[0]
        decoded = torch.stack(
            [self.model.head.decode_boxes(points, box[i]) for i in range(batch)]
        )
        if self.task == "segment":
            prototypes, coefficients = self.model.mask_head(features)
            coeff = flatten_levels(coefficients, self.model.mask_head.num_prototypes)
            return decoded, scores, coeff, prototypes
        if self.task == "pose":
            head = self.model.keypoint_head
            offset_maps, visibility_maps = head(features)
            num_kp = head.num_keypoints
            offsets = flatten_levels(offset_maps, 2 * num_kp).reshape(batch, -1, num_kp, 2)
            xy = points[None, :, None, :] + offsets * strides[None, :, None, None]
            visibility = flatten_levels(visibility_maps, num_kp).sigmoid().unsqueeze(-1)
            return decoded, scores, torch.cat([xy, visibility], dim=-1)
        return decoded, scores


def as_export_module(model: Any) -> ExportModule:
    """The :class:`ExportModule` that exports ``model``.

    LOFOP models are wrapped in :class:`DenseExportWrapper`; an
    :class:`ExportModule` (as the RT-DETR adapter builds) is used as is.
    """
    if isinstance(model, ExportModule):
        return model.eval()
    if isinstance(model, LofopDetect):
        return DenseExportWrapper(model)
    raise LofopError(
        "This model cannot be exported yet",
        context={"model": type(model).__name__,
                 "exportable": "LOFOP dense variants (detect / seg / pose), RT-DETR, RF-DETR"},
    )


_MAX_STRIDE = 32  # coarsest pyramid level; dynamic inputs must be divisible by it.


def export_onnx(
    model: LofopDetect | ExportModule,
    target: str | Path,
    *,
    image_size: int = 640,
    opset: int = 18,
    dynamic: bool = False,
    verify: bool = True,
    tolerance: float | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export a model to ONNX and (optionally) verify it numerically.

    Args:
        model: A LOFOP detection, segmentation or pose model (weights
            already loaded), or a prepared :class:`ExportModule`.
        target: Output ``.onnx`` path; parents are created.
        image_size: Input resolution for the example (and the fixed resolution
            baked into the graph unless ``dynamic`` is set).
        opset: ONNX opset version.
        dynamic: Export symbolic batch/height/width axes so the graph accepts
            variable input sizes (each spatial dimension must be a multiple of
            32). Verification then runs at two resolutions.
        verify: Run the exported graph under onnxruntime and compare against
            the torch outputs.
        tolerance: Maximum allowed absolute output difference during
            verification (default: the module's own, 1e-4 for LOFOP models).
        metadata: Values stored in the graph's ``metadata_props`` under
            ``lofop.<key>`` (JSON-encoded), e.g. ``class_names``, on top of
            the module's :meth:`ExportModule.contract`; read back by
            :class:`lofop.runtime.Detector`.

    Returns:
        The written path.

    Raises:
        LofopError: If export fails or verification exceeds tolerance.
    """
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = as_export_module(model).cpu()
    example = wrapper.example(image_size)
    axes = {name: wrapper.dynamic_axes[name]
            for name in ("images", *wrapper.output_names) if name in wrapper.dynamic_axes}
    try:
        torch.onnx.export(
            wrapper, (example,), str(path),
            input_names=["images"], output_names=list(wrapper.output_names),
            opset_version=opset, dynamo=False,
            dynamic_axes=axes if dynamic else None,
        )
    except Exception as exc:
        raise LofopError(
            f"ONNX export failed: {exc}", context={"target": str(path)}
        ) from exc
    _write_metadata(path, {**wrapper.contract(), **(metadata or {})})
    logger.info(
        "Exported ONNX model to %s (%.1f MB, dynamic=%s)",
        path, path.stat().st_size / 1e6, dynamic,
    )
    if verify:
        examples = [example]
        if dynamic:
            alt = image_size + 2 * _MAX_STRIDE
            examples.append(torch.rand(1, 3, alt, image_size))  # non-square, other size
        limit = wrapper.tolerance if tolerance is None else tolerance
        max_diff = verify_onnx(wrapper, path, examples, tolerance=limit)
        logger.info("ONNX verification passed (max diff %.2e)", max_diff)
    return path


def _write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    """Store ``metadata`` as ``lofop.<key>`` JSON entries in the graph's metadata_props."""
    try:
        import onnx
    except ModuleNotFoundError:
        logger.warning("onnx is not installed; the exported model carries no LOFOP metadata")
        return
    proto = onnx.load(str(path))
    for key, value in metadata.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = f"lofop.{key}", json.dumps(value)
    onnx.save(proto, str(path))


def verify_onnx(
    wrapper: ExportModule,
    path: Path,
    examples: Tensor | list[Tensor],
    *,
    tolerance: float,
) -> float:
    """Compare onnxruntime outputs against torch outputs on each example.

    Args:
        examples: A single input tensor or several (a dynamic-shape export is
            verified at more than one resolution).

    Returns:
        The maximum absolute difference observed across all examples.

    Raises:
        LofopError: If onnxruntime is unavailable or outputs diverge.
    """
    try:
        import onnxruntime
    except ImportError as exc:
        raise LofopError(
            "onnxruntime is required for verification; install it or pass verify=False"
        ) from exc
    inputs = [examples] if isinstance(examples, Tensor) else list(examples)
    # The exporter restores the module's pre-export training mode, so pin
    # eval here or BatchNorm would verify against batch statistics.
    wrapper.eval()
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for example in inputs:
        with torch.inference_mode():
            expected = wrapper(example)
        expected = expected if isinstance(expected, (tuple, list)) else (expected,)
        actual = session.run(None, {"images": example.numpy()})
        diff = max(
            float((want.float() - torch.from_numpy(got).float()).abs().max())
            if want.numel() else 0.0
            for want, got in zip(expected, actual)
        )
        if diff > tolerance:
            raise LofopError(
                "ONNX outputs diverge from torch outputs",
                context={
                    "max_diff": diff, "tolerance": tolerance,
                    "input_shape": list(example.shape),
                    "hint": "export(..., verify=False) keeps the file without this check",
                },
            )
        max_diff = max(max_diff, diff)
    return max_diff
