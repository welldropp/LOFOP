"""ONNX export for LOFOP models: detection, segmentation, pose and LF-DETR.

The exported graph contains the full network plus box decoding -- everything
that is tensor-shaped and runtime-friendly. NMS deliberately stays OUTSIDE
the graph: runtimes disagree on NMS operator support and thresholds are a
deployment-time decision, so the graph outputs dense ``(boxes, scores)`` and
:func:`lofop.deploy.postprocess.postprocess_dense` finishes the job with
LOFOP's native C++ NMS (torch-free, works next to any ONNX runtime).

Export is fixed-resolution by default: pyramid decode points are baked in for
one input size, which is what edge runtimes (OpenVINO, LiteRT) want anyway.
Pass ``dynamic=True`` for a graph with symbolic batch/height/width axes -- the
grid points are recomputed from the input shape at run time -- for servers that
must accept variable input sizes. Dynamic export is verified at two resolutions
so a graph that silently baked in one size cannot pass.

Segmentation graphs add per-location mask ``coefficients`` and the shared
``prototypes``; pose graphs add decoded ``keypoints``. The runtime assembles
masks and skeletons for the detections NMS keeps (see
:mod:`lofop.runtime.detector`). NMS-free models (LF-DETR, ``lofop-q-*``) export through
:class:`QueryExportWrapper`: the same ``(boxes, scores)`` pair, one row per
query slot, marked ``output_format: query`` so runtimes skip suppression.
A CNN model decoding NMS-free (``nms_mode="one_to_one"``, or
``export(..., nms_free=True)``) exports its one-to-one branch through
:class:`DenseExportWrapper`, also marked ``output_format: query``: every
location is a slot, ranked and capped with no suppression.
Every file records its contract -- task,
output layout, preprocessing -- as ``lofop.*`` metadata, so a runtime never
has to guess how to read it.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from lofop.core.exceptions import LofopError
from lofop.core.logging import get_logger
from lofop.models.blocks import has_branches, reparameterize
from lofop.models.detector import LofopDetect, flatten_levels
from lofop.models.query_detector import LofopQuery

logger = get_logger(__name__)


class ExportModule(nn.Module):
    """A module with a fixed, documented set of graph outputs, ready to export.

    Every exporter (ONNX, OpenVINO, LiteRT, TorchScript) traces one
    of these, so a new model family only has to describe its outputs once.

    Attributes:
        output_names: Graph output names, in the order ``forward`` returns them.
        dynamic_axes: ONNX dynamic axes for ``dynamic=True`` export.
        pixel_outputs: How many leading columns of an output are input-pixel
            coordinates, by output name; see :meth:`difference`.
        tolerance: Default verification tolerance for this graph.
    """

    output_names: tuple[str, ...] = ()
    pixel_outputs: dict[str, int] = {}
    dynamic_axes: dict[str, dict[int, str]] = {}
    tolerance: float = 1e-4
    #: Random inputs verification may try before it rejects a graph. Above 1
    #: only for third-party models whose top-k query selection flips on
    #: near-tied scores and cannot be replayed (see :meth:`reference`); a
    #: wrong graph still differs on every input.
    verify_attempts: int = 1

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

    def reference(self, example: Tensor, actual: list[Any]) -> tuple[Tensor, ...]:
        """The torch outputs an exported graph's ``actual`` outputs must match.

        By default simply ``self(example)``. A module whose graph makes a
        discrete choice that float noise can flip (LF-DETR's top-k query
        selection) overrides this to replay the runtime's choice, after
        checking that the choice is one torch could also have made.
        """
        output = self(example)
        return output if isinstance(output, tuple) else (output,)

    def difference(self, want: Sequence[Tensor], got: Sequence[Tensor], example: Tensor) -> float:
        """The largest scaled difference between two sets of outputs.

        Each output is compared with :func:`scaled_difference`. Pixel
        coordinates (``pixel_outputs``) are compared at the scale of the
        input's longer side: an edge at 0.4 px is a grid point minus a
        predicted distance, both of them up to that size, so it carries
        their float32 rounding, not that of a number near 0.4.
        """
        side = float(max(example.shape[-2:]))
        names = self.output_names or ("",) * len(want)
        worst = 0.0
        for name, a, b in zip(names, want, got):
            if not a.numel():
                continue
            pixels = self.pixel_outputs.get(name, 0)
            if pixels:
                worst = max(worst, float(scaled_difference(a[..., :pixels], b[..., :pixels], side)))
                a, b = a[..., pixels:], b[..., pixels:]
            if a.numel():
                worst = max(worst, float(scaled_difference(a, b)))
        return worst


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

    A detector decoding its NMS-free head's one-to-one branch
    (``model.nms_free``) exports that branch alone, with the same two
    outputs; its contract says ``output_format: query`` (and ``nms_free:
    true``), so ``lofop.runtime`` and the C++ SDK (``Decoding::Auto``) take
    each location's best class, keep scores at or above the threshold, sort
    and cap them -- with no NMS, exactly as ``LofopDetect.predict`` decodes.
    Otherwise (``nms_mode="greedy"``, the default) the one-to-many branch
    is exported as a dense graph, for NMS.
    """

    pixel_outputs = {"boxes": 4, "keypoints": 2}

    def __init__(self, model: LofopDetect) -> None:
        super().__init__()
        self.model = model
        self.one_to_one = bool(getattr(model, "nms_free", False))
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
            "max_detections": int(self.model.max_detections),
        }
        if not self.one_to_one:
            contract["nms_iou"] = float(self.model.nms_iou)
        else:
            contract.update({
                "output_format": "query", "nms_free": True,
                "box_format": "xyxy", "box_units": "pixels", "score_kind": "probabilities",
            })
        if self.task == "segment":
            contract["mask_threshold"] = float(self.model.mask_threshold)
        if self.task == "pose":
            contract["num_keypoints"] = int(self.model.keypoint_head.num_keypoints)
        return contract

    def forward(self, images: Tensor) -> tuple[Tensor, ...]:
        features = self.model._features(images)
        branch = "one_to_one" if self.one_to_one else "one_to_many"
        cls_out, box_out, quality_out = self.model.head(features, branch=branch)
        points, strides = self.model.head.level_points(cls_out)
        cls, box, quality = self.model._flatten(cls_out, box_out, quality_out)
        scores = (cls.sigmoid() * quality.sigmoid().unsqueeze(-1)).sqrt()
        batch = images.shape[0]
        # One batched decode (head.decode_boxes is per image): a Python loop over
        # the batch would bake the example's batch size into the graph.
        x, y = points[:, 0], points[:, 1]
        decoded = torch.stack(
            [x - box[..., 0], y - box[..., 1], x + box[..., 2], y + box[..., 3]], dim=-1
        )
        if self.task == "segment":
            prototypes, coefficients = self.model.mask_head(features, branch)
            coeff = flatten_levels(coefficients, self.model.mask_head.num_prototypes)
            return decoded, scores, coeff, prototypes
        if self.task == "pose":
            head = self.model.keypoint_head
            offset_maps, visibility_maps = head(features, branch)
            num_kp = head.num_keypoints
            offsets = flatten_levels(offset_maps, 2 * num_kp).reshape(batch, -1, num_kp, 2)
            xy = points[None, :, None, :] + offsets * strides[None, :, None, None]
            visibility = flatten_levels(visibility_maps, num_kp).sigmoid().unsqueeze(-1)
            return decoded, scores, torch.cat([xy, visibility], dim=-1)
        return decoded, scores


class QueryExportWrapper(ExportModule):
    """Wraps an NMS-free LOFOP model (LF-DETR, ``lofop-q-*``) for export.

    Outputs, for a (B, 3, H, W) letterboxed input in ``[0, 1]``:
        boxes: (B, Q, 4) xyxy boxes in input pixels, one per query slot.
        scores: (B, Q, C) class probabilities in [0, 1].
        query_index: (B, Q) int64, LF-DETR only -- the pyramid locations
            its query selection chose. Runtimes ignore it; export
            verification uses it (see :meth:`reference`).
        coefficients: (B, Q, K) mask coefficients per query slot, and
        prototypes: (B, K, H/4, W/4) prototype masks -- segmentation models
            (``lf-detr-*-seg``) only; a kept slot's mask is
            ``sigmoid(coefficients . prototypes)`` cropped to its box.

    The same two tensors, in the same layout, as a dense LOFOP graph -- only
    the contract differs: ``output_format`` is ``query``, so a runtime takes
    each slot's best class, keeps scores at or above the threshold and sorts them,
    with **no suppression**. Training gave each object one slot, so there is
    nothing to suppress.
    """

    dynamic_axes = {
        "images": {0: "batch", 2: "height", 3: "width"},
        "boxes": {0: "batch", 1: "num_queries"},
        "scores": {0: "batch", 1: "num_queries"},
        "query_index": {0: "batch", 1: "num_queries"},
        "coefficients": {0: "batch", 1: "num_queries"},
        "prototypes": {0: "batch", 2: "proto_height", 3: "proto_width"},
    }
    pixel_outputs = {"boxes": 4}
    #: Two backends may rank near-tied proposals differently; a selection is
    #: accepted when every chosen proposal scores within this many logits of
    #: torch's own k-th best.
    selection_tolerance = 1e-3

    def __init__(self, model: LofopQuery) -> None:
        super().__init__()
        self.model = model
        # LF-DETR selects its queries from the encoder's proposals; the graph
        # then also returns the chosen token indices (``query_index``), which
        # verification uses to replay the selection.
        self.selects = hasattr(model.head, "decode")
        self.segments = hasattr(model, "segment") and hasattr(model, "mask_head")
        self.output_names = (
            ("boxes", "scores")
            + (("query_index",) if self.selects else ())
            + (("coefficients", "prototypes") if self.segments else ())
        )
        self.eval()

    def contract(self) -> dict[str, Any]:
        extra = {"mask_threshold": float(self.model.mask_threshold)} if self.segments else {}
        return {
            **extra,
            "task": "segment" if self.segments else "detect", "output_format": "query",
            "preprocess": {"resize": "letterbox"},
            "box_format": "xyxy", "box_units": "pixels", "score_kind": "probabilities",
            "max_detections": int(self.model.max_detections),
        }

    def forward(self, images: Tensor) -> tuple[Tensor, ...]:
        return self._run(images, None)

    def _run(self, images: Tensor, select: Tensor | None) -> tuple[Tensor, ...]:
        with warnings.catch_warnings():
            # The slot count is a Python int by design (the graph has a fixed
            # number of query slots); the tracer's note about it is expected.
            warnings.simplefilter("ignore", torch.jit.TracerWarning)
            if self.segments:
                class_logits, boxes, index, coefficients, prototypes = self.model.segment(
                    images, select)
            else:
                features = self.model.neck(self.model.backbone(images))
                if self.selects:
                    class_logits, boxes, index, _ = self.model.head.decode(features, select)
                else:
                    class_logits, boxes = self.model.head(features)
        corners, scores = self._corners(images, boxes[:, -1]), class_logits[:, -1].sigmoid()
        outputs = (corners, scores, index) if self.selects else (corners, scores)
        return outputs + (coefficients, prototypes) if self.segments else outputs

    def reference(self, example: Tensor, actual: list[Any]) -> tuple[Tensor, ...]:
        if not self.selects:
            return super().reference(example, actual)
        chosen = torch.as_tensor(actual[2], dtype=torch.long)
        features = self.model.neck(self.model.backbone(example))
        *_, ranking = self.model.head.decode(features)
        kth = ranking.topk(chosen.shape[1], dim=1).values[:, -1:]
        picked = ranking.gather(1, chosen)
        distinct = all(len(set(row.tolist())) == len(row) for row in chosen)
        if not distinct or bool((picked < kth - self.selection_tolerance).any()):
            raise LofopError(
                "ONNX query selection differs from torch beyond near-ties",
                context={"worst_shortfall": float((kth - picked).max()),
                         "tolerance": self.selection_tolerance},
            )
        return self._run(example, chosen)

    @staticmethod
    def _corners(images: Tensor, boxes: Tensor) -> Tensor:
        height, width = images.shape[-2], images.shape[-1]
        centre_x, centre_y, box_w, box_h = boxes.unbind(-1)
        # Same arithmetic, in the same order, as SlateHead.to_corners: the
        # exported boxes equal LOFOP(...).predict's before any mapping.
        return torch.stack(
            [(centre_x - box_w / 2.0) * width, (centre_y - box_h / 2.0) * height,
             (centre_x + box_w / 2.0) * width, (centre_y + box_h / 2.0) * height],
            dim=-1,
        )


def as_export_module(model: Any) -> ExportModule:
    """The :class:`ExportModule` that exports ``model``.

    Dense LOFOP models -- CNN detectors decoding NMS-free included, which
    export their one-to-one branch -- are wrapped in :class:`DenseExportWrapper`,
    query models (LF-DETR, ``lofop-q-*``) in :class:`QueryExportWrapper`; an
    :class:`ExportModule` (as the RT-DETR adapter builds) is used as is.

    A model with unmerged :class:`~lofop.models.blocks.RepConv` branches is
    exported from a copy whose branches are merged into single convolutions,
    so every format gets the inference-time graph and the caller's model is
    left trainable.
    """
    if isinstance(model, ExportModule):
        return model.eval()
    if isinstance(model, LofopDetect):
        return DenseExportWrapper(_merged_branches(model))
    if isinstance(model, LofopQuery):
        return QueryExportWrapper(_merged_branches(model))
    raise LofopError(
        "This model cannot be exported yet",
        context={"model": type(model).__name__,
                 "exportable": "LOFOP dense variants (detect / seg / pose), LF-DETR and "
                               "lofop-q-*, RT-DETR, RF-DETR"},
    )


def _merged_branches(model: nn.Module) -> nn.Module:
    """``model``, or an eval-mode copy with its RepConv branches merged."""
    if not has_branches(model):
        return model
    merged = copy.deepcopy(model).eval()
    reparameterize(merged)
    return merged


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
    exporter: str = "auto",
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
        tolerance: Maximum allowed scaled output difference during
            verification (default: the module's own, 1e-4 for LOFOP models).
        metadata: Values stored in the graph's ``metadata_props`` under
            ``lofop.<key>`` (JSON-encoded), e.g. ``class_names``, on top of
            the module's :meth:`ExportModule.contract`; read back by
            :class:`lofop.runtime.Detector`.
        exporter: ``"dynamo"`` (PyTorch's ``torch.export``-based exporter),
            ``"legacy"`` (the deprecated TorchScript-based one) or ``"auto"``:
            dynamo for opset 18 and newer, falling back to legacy if the
            dynamo export fails or does not verify.

    Returns:
        The written path.

    Raises:
        LofopError: If export fails or verification exceeds tolerance.
    """
    if exporter not in _EXPORTERS:
        raise LofopError("Unknown ONNX exporter", context={"got": exporter, "known": _EXPORTERS})
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = as_export_module(model).cpu()
    example = wrapper.example(image_size)
    if exporter == "auto":
        exporter = "dynamo" if opset >= _DYNAMO_MIN_OPSET else "legacy"
        fallback = exporter == "dynamo"
    else:
        fallback = False
    limit = wrapper.tolerance if tolerance is None else tolerance
    examples = [example]
    if dynamic:
        alt = image_size + 2 * _MAX_STRIDE
        examples.append(torch.rand(1, 3, alt, image_size))  # non-square, other size
    try:
        _export_graph(wrapper, example, path, opset=opset, dynamic=dynamic, exporter=exporter)
        if verify:
            max_diff = verify_onnx(wrapper, path, examples, tolerance=limit)
    except Exception as exc:
        if not fallback:
            raise
        logger.info("The dynamo ONNX exporter did not succeed (%s); using the legacy one",
                    str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__)
        exporter = "legacy"
        _export_graph(wrapper, example, path, opset=opset, dynamic=dynamic, exporter=exporter)
        if verify:
            max_diff = verify_onnx(wrapper, path, examples, tolerance=limit)
    _write_metadata(path, {**wrapper.contract(), **(metadata or {})})
    logger.info(
        "Exported ONNX model to %s (%.1f MB, dynamic=%s, exporter=%s)",
        path, path.stat().st_size / 1e6, dynamic, exporter,
    )
    if verify:
        logger.info("ONNX verification passed (max diff %.2e)", max_diff)
    return path


_EXPORTERS = ("auto", "dynamo", "legacy")
_DYNAMO_MIN_OPSET = 18  # older targets go through a down-conversion that can emit invalid Split


# The dynamo exporter's graph passes log every step at INFO (e.g. each
# deduplicated initializer); LOFOP reports the export itself.
_DYNAMO_LOGGERS = ("onnx_ir", "onnxscript", "torch.onnx", "torch.export", "torch._export")


@contextlib.contextmanager
def _quiet_loggers(names: tuple[str, ...]):
    loggers = [logging.getLogger(name) for name in names]
    levels = [lg.level for lg in loggers]
    for lg in loggers:
        lg.setLevel(max(lg.getEffectiveLevel(), logging.WARNING))
    try:
        yield
    finally:
        for lg, level in zip(loggers, levels):
            lg.setLevel(level)


def _export_graph(
    wrapper: ExportModule, example: Tensor, path: Path, *, opset: int, dynamic: bool,
    exporter: str,
) -> None:
    """Write ``wrapper``'s graph to ``path`` with the chosen PyTorch exporter."""
    names = {"input_names": ["images"], "output_names": list(wrapper.output_names)}
    try:
        if exporter == "dynamo":
            shapes = None
            if dynamic:
                dim = torch.export.Dim
                # Inputs must be multiples of the coarsest stride; a batch of 2
                # keeps torch.export from specialising the batch size to 1.
                shapes = ({
                    0: dim("batch", min=1, max=1024),
                    2: _MAX_STRIDE * dim("height_div32", min=1, max=512),
                    3: _MAX_STRIDE * dim("width_div32", min=1, max=512),
                },)
                example = torch.cat([example, example])
            with _quiet_loggers(_DYNAMO_LOGGERS):
                torch.onnx.export(
                    wrapper, (example,), str(path), opset_version=opset, dynamo=True,
                    dynamic_shapes=shapes, verbose=False, report=False,
                    external_data=False,  # one self-contained file, no "<name>.onnx.data"
                    **names,
                )
        else:
            axes = {name: wrapper.dynamic_axes[name]
                    for name in ("images", *wrapper.output_names)
                    if name in wrapper.dynamic_axes}
            torch.onnx.export(
                wrapper, (example,), str(path), opset_version=opset, dynamo=False,
                dynamic_axes=axes if dynamic else None, **names,
            )
    except Exception as exc:
        raise LofopError(
            f"ONNX export failed: {exc}", context={"target": str(path), "exporter": exporter}
        ) from exc
    wrapper.eval()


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


def scaled_difference(want: Tensor, got: Tensor, scale: float = 1.0) -> Tensor:
    """Largest ``|want - got| / max(scale, |want|)``: absolute (in units of
    ``scale``) up to that magnitude, relative above it.

    Infinite where only one side is NaN or infinite. A NaN difference would pass
    every ``difference > tolerance`` check.
    """
    want, got = want.float(), got.float()
    ratio = (want - got).abs() / want.abs().clamp(min=scale)
    same = (want == got) | (want.isnan() & got.isnan())
    return ratio.masked_fill(same, 0.0).nan_to_num(nan=math.inf, posinf=math.inf).max()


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

    Differences are absolute for values up to 1 in magnitude (scores,
    probabilities, normalized boxes) and relative above it; pixel coordinates
    are compared relative to the input size, see :meth:`ExportModule.difference`.

    Returns:
        The maximum such difference observed across all examples.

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

    def compare(example: Tensor) -> float:
        actual = session.run(None, {"images": example.numpy()})
        with torch.inference_mode():
            expected = wrapper.reference(example, actual)
        return wrapper.difference(expected, [torch.from_numpy(a) for a in actual], example)

    max_diff = 0.0
    for example in inputs:
        diff = compare(example)
        for _ in range(wrapper.verify_attempts - 1):
            if diff <= tolerance:
                break
            diff = compare(torch.rand_like(example))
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
