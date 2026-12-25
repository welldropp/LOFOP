"""Torch-free ONNX inference for LOFOP detectors.

This is the Python half of LOFOP's deployment runtime. Its C++ twin
(``cpp/include/lofop/lofop.hpp``) exposes the same three types with the same
names and the same semantics, and both drive the *same* native kernels:
letterboxing from ``csrc/preprocess.cpp``, dense decoding and class-aware NMS
from ``csrc/box_ops.cpp``. Given one ``model.onnx`` the two runtimes return
identical detections, which is what makes "train in Python, serve in C++" a
guarantee rather than an aspiration.

It is entirely separate from :class:`lofop.Detector`, the PyTorch research and
training API. Nothing here imports torch, and nothing here changes that class::

    from lofop import Detector                 # PyTorch: build, train, export
    from lofop.runtime import Detector         # ONNX: deploy, no torch

Usage::

    from lofop.runtime import Detector

    model = Detector("model.onnx", class_names=["cat", "dog"])
    for hit in model.predict("image.jpg"):
        print(hit.name, hit.confidence, hit.box)
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Union

from lofop.core.exceptions import LofopError
from lofop.core.logging import get_logger
from lofop.deploy.postprocess import (
    Results,
    assemble_masks,
    postprocess_query,
    select_dense,
    slot_order,
    unletterbox_keypoints,
)
from lofop.ops import backend as ops_backend
from lofop.ops.preprocess import (
    DEFAULT_PAD_VALUE,
    letterbox,
    nonempty_boxes,
    unletterbox_boxes,
)
from lofop.runtime.image import Image

logger = get_logger(__name__)

__all__ = ["Detection", "Detector", "stretch_image", "to_runtime_image"]

ImageSource = Union[str, Path, Image, Any]  # also PIL images and HWC uint8 arrays

_DEFAULT_SIZE = 640
# The input side comes from the model file; a damaged one can ask for terabytes. As in the C++ SDK.
_MAX_SIZE = 16384


@dataclass(frozen=True)
class Detection:
    """One detected object, in original image coordinates.

    Attributes:
        box: ``(x1, y1, x2, y2)`` in the source image's own pixels.
        score: Confidence in ``[0, 1]``.
        label: Class index.
        name: Class name, or ``"class_<index>"`` when no names were given.
    """

    box: tuple[float, float, float, float]
    score: float
    label: int
    name: str

    @property
    def confidence(self) -> float:
        """Alias for :attr:`score`, matching the C++ SDK's field name."""
        return self.score

    def __repr__(self) -> str:
        coords = ", ".join(f"{value:.1f}" for value in self.box)
        return f"Detection({self.name} {self.score:.3f} [{coords}])"


class Detector:
    """Run a exported LOFOP detector on images, without PyTorch.

    Args:
        model: Path to a ``.onnx`` file produced by
            :func:`lofop.deploy.export_onnx`.
        score_threshold: Minimum class score for a candidate to survive.
        nms_iou: IoU threshold for class-aware NMS (default: the one the
            export recorded, else 0.6).
        max_detections: Cap on detections returned per image (default: the
            cap the export recorded, else 300).
        class_names: Optional class-index to name mapping. Defaults to the
            names stored in the model file by ``Detector.export``, if any.
        image_size: Model input side length. Inferred from the graph when it
            is fixed; required (or defaulted to 640) for dynamic-shape models.
        providers: ONNX Runtime execution providers, e.g.
            ``["CUDAExecutionProvider", "CPUExecutionProvider"]``. Defaults to
            whatever the installed runtime offers.
        soft_nms: Use Soft-NMS score decay instead of greedy suppression.
        pad_value: Letterbox fill, in ``[0, 1]``. Keep the default (the value
            training uses) unless the model was trained with another.

    Raises:
        LofopError: If onnxruntime is missing, or the model cannot be loaded
            or does not expose LOFOP's dense ``(boxes, scores)`` outputs.
    """

    def __init__(
        self,
        model: str | Path,
        *,
        score_threshold: float = 0.25,
        nms_iou: float | None = None,
        max_detections: int | None = None,
        class_names: Sequence[str] | None = None,
        image_size: int | None = None,
        providers: Sequence[str] | None = None,
        soft_nms: bool = False,
        pad_value: float = DEFAULT_PAD_VALUE,
    ) -> None:
        self.model_path = Path(model)
        if not self.model_path.is_file():
            raise LofopError(
                "ONNX model not found", context={"path": str(self.model_path)}
            )
        self.score_threshold = float(score_threshold)
        self.soft_nms = bool(soft_nms)
        self.pad_value = float(pad_value)

        self._session = self._open_session(providers)
        self._input_name = self._session.get_inputs()[0].name
        self._all_outputs = [o.name for o in self._session.get_outputs()]
        self.metadata = self._read_metadata()
        stored_cap = self.metadata.get("max_detections")
        self.max_detections = int(
            max_detections if max_detections is not None
            else stored_cap if isinstance(stored_cap, int) else 300
        )
        stored_iou = self.metadata.get("nms_iou")
        self.nms_iou = float(
            nms_iou if nms_iou is not None
            else stored_iou if isinstance(stored_iou, (int, float)) else 0.6
        )
        self.task = str(self.metadata.get("task", "detect"))
        self.output_format = str(self.metadata.get("output_format", "dense"))
        self.preprocess = dict(self.metadata.get("preprocess") or {"resize": "letterbox"})
        self._outputs = self._map_outputs()
        self.image_size = image_size or self._infer_image_size()
        if self.image_size > _MAX_SIZE:
            raise LofopError("The model asks for an unreasonably large input",
                             context={"image_size": self.image_size, "largest": _MAX_SIZE,
                                      "path": str(self.model_path)})
        stored_names = self.metadata.get("class_names")
        self._class_names = (
            list(class_names) if class_names
            else [str(name) for name in stored_names] if isinstance(stored_names, list)
            else None
        )
        logger.info(
            "Loaded %s (%s %s, input %d, ops backend %s)",
            self.model_path.name, self.task, self.output_format, self.image_size, ops_backend(),
        )

    def _map_outputs(self) -> dict[str, str]:
        """Graph output name for each role (boxes, scores, masks, ...)."""
        outputs = self._all_outputs
        if self.output_format not in ("dense", "query"):
            raise LofopError(
                "Unknown output_format in model metadata",
                context={"got": self.output_format, "path": str(self.model_path)},
            )
        if len(outputs) < 2:
            raise LofopError(
                "Model does not expose LOFOP's dense (boxes, scores) outputs",
                context={"outputs": outputs, "path": str(self.model_path)},
            )
        named = dict(self.metadata.get("outputs") or {})
        roles = {"boxes": outputs[0], "scores": outputs[1]}
        for role in ("boxes", "scores", "coefficients", "prototypes", "keypoints", "masks"):
            if role in named:
                roles[role] = str(named[role])
            elif role in outputs:
                roles[role] = role
        needed = {"segment": ("coefficients", "prototypes"), "pose": ("keypoints",)}
        letterboxed = (self.preprocess.get("resize", "letterbox") == "letterbox")
        if self.output_format == "dense" or letterboxed:
            missing = [r for r in needed.get(self.task, ()) if r not in roles]
            if missing:
                raise LofopError(
                    f"A {self.task} model must expose {', '.join(missing)}",
                    context={"outputs": outputs, "path": str(self.model_path)},
                )
        return roles

    # -- construction helpers ----------------------------------------------

    def _open_session(self, providers: Sequence[str] | None):
        """Create the ONNX Runtime session, with an actionable error if absent."""
        try:
            import onnxruntime
        except ImportError as exc:
            raise LofopError(
                "onnxruntime is required for lofop.runtime: "
                "pip install onnxruntime (or onnxruntime-gpu)",
            ) from exc
        try:
            kwargs: dict[str, Any] = {}
            if providers is not None:
                kwargs["providers"] = list(providers)
            return onnxruntime.InferenceSession(str(self.model_path), **kwargs)
        except Exception as exc:  # onnxruntime raises bare RuntimeError subclasses
            raise LofopError(
                f"Cannot load ONNX model: {exc}", context={"path": str(self.model_path)}
            ) from exc

    def _read_metadata(self) -> dict[str, Any]:
        """``lofop.*`` entries from the graph's metadata_props, JSON-decoded."""
        try:
            raw = self._session.get_modelmeta().custom_metadata_map
        except Exception:  # metadata is optional; a model without it still runs
            return {}
        metadata = {}
        for key, value in raw.items():
            if key.startswith("lofop."):
                try:
                    metadata[key[len("lofop."):]] = json.loads(value)
                except ValueError:
                    logger.debug("Ignoring non-JSON metadata entry %s", key)
        return metadata

    def _infer_image_size(self) -> int:
        """Read the input side length from the graph or its metadata, else 640."""
        shape = self._session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            return int(shape[2])
        stored = self.metadata.get("image_size")
        if isinstance(stored, int) and stored > 0:
            return stored
        logger.debug("Model has dynamic input height; using %d", _DEFAULT_SIZE)
        return _DEFAULT_SIZE

    # -- inference ----------------------------------------------------------

    def predict(
        self, source: ImageSource, *, score_threshold: float | None = None
    ) -> list[Detection]:
        """Detect objects in one image; boxes come back in its own pixels.

        Args:
            source: An image path, an :class:`~lofop.runtime.Image` whose
                pixels you already hold, a PIL image, or an HWC uint8 RGB
                array.
            score_threshold: Override the confidence cut for this call only.

        Returns:
            Detections sorted by descending score, at most
            ``max_detections`` of them.
        """
        results = self.predict_results(source, score_threshold=score_threshold)
        return [
            Detection(
                box=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                score=float(score), label=int(label), name=self.class_name(int(label)),
            )
            for box, score, label in zip(results.boxes, results.scores, results.labels)
        ]

    def predict_results(
        self, source: ImageSource, *, score_threshold: float | None = None
    ) -> Results:
        """Like :meth:`predict`, as one :class:`~lofop.deploy.postprocess.Results`.

        The form :class:`lofop.LOFOP` uses: it adds class names, the source
        image's shape, per-stage timings (``results.speed``) and, for
        segmentation and pose models, ``masks`` and ``keypoints``.
        """
        start = time.perf_counter()
        image = to_runtime_image(source)
        threshold = self.score_threshold if score_threshold is None else float(score_threshold)
        if self.preprocess.get("resize", "letterbox") == "letterbox":
            tensor, meta = letterbox(
                image.pixels, image.width, image.height,
                channels=image.channels, size=self.image_size, pad_value=self.pad_value,
            )
        else:
            tensor, meta = self._stretch(image), None
        prepared = time.perf_counter()
        outputs = self._run(tensor)
        inferred = time.perf_counter()
        if self.output_format == "query":
            result = self._decode_query(outputs, image, meta, threshold)
        else:
            result = self._decode_dense(outputs, meta, threshold)
        done = time.perf_counter()
        return replace(
            result,
            class_names=self.class_names,
            orig_shape=(image.height, image.width),
            speed={
                "preprocess_ms": (prepared - start) * 1e3,
                "inference_ms": (inferred - prepared) * 1e3,
                "postprocess_ms": (done - inferred) * 1e3,
            },
            orig_img=image,
            source=str(source) if isinstance(source, (str, Path)) else None,
        )

    def _decode_dense(self, outputs: dict[str, Any], meta: Any, threshold: float) -> Results:
        boxes, scores = outputs["boxes"][0], outputs["scores"][0]
        # The same torch-free post-processing the documented deployment path
        # uses: dense best-class decode plus class-aware NMS, both native.
        locations, detections = select_dense(
            boxes, scores,
            score_threshold=threshold,
            nms_iou=self.nms_iou,
            max_detections=self.max_detections,
            soft=self.soft_nms,
        )
        mapped = unletterbox_boxes(detections.boxes, meta)
        # Predictions lying wholly in the padding clamp to zero area; drop
        # them, as lofop.Detector.predict and the C++ SDK do.
        keep = nonempty_boxes(mapped)
        masks = keypoints = None
        if self.task == "segment":
            masks = assemble_masks(
                outputs["coefficients"][0][locations], outputs["prototypes"][0],
                detections.boxes, input_size=self.image_size, letterbox=meta,
                threshold=float(self.metadata.get("mask_threshold", 0.5)),
            )[keep]
        if self.task == "pose":
            points = outputs["keypoints"][0][locations][keep]
            keypoints = unletterbox_keypoints(points, meta)
        return Results(
            boxes=[[float(v) for v in mapped[i]] for i in keep],
            scores=[float(detections.scores[i]) for i in keep],
            labels=[int(detections.labels[i]) for i in keep],
            masks=masks, keypoints=keypoints,
        )

    def _decode_query(
        self, outputs: dict[str, Any], image: Image, meta: Any, threshold: float
    ) -> Results:
        if self.preprocess.get("resize", "letterbox") == "letterbox":
            # LOFOP's own NMS-free graphs (LF-DETR and its -seg variants,
            # lofop-q-*, lofop-n and its seg / pose variants): one box per
            # slot in letterboxed pixels; threshold,
            # sort, map back.
            boxes = outputs["boxes"][0]
            slots, labels, scores = slot_order(
                outputs["scores"][0], score_threshold=threshold,
                max_detections=self.max_detections,
            )
            kept_boxes = [[float(v) for v in boxes[slot]] for slot in slots]
            mapped = unletterbox_boxes(kept_boxes, meta)
            keep = nonempty_boxes(mapped)
            masks = keypoints = None
            if self.task == "pose":
                points = outputs["keypoints"][0][slots][keep]
                keypoints = unletterbox_keypoints(points, meta)
            if self.task == "segment":
                masks = assemble_masks(
                    outputs["coefficients"][0][slots], outputs["prototypes"][0],
                    kept_boxes, input_size=self.image_size, letterbox=meta,
                    threshold=float(self.metadata.get("mask_threshold", 0.5)),
                )[keep]
            return Results(
                boxes=[[float(v) for v in mapped[i]] for i in keep],
                scores=[float(scores[i]) for i in keep],
                labels=[int(labels[i]) for i in keep],
                masks=masks, keypoints=keypoints,
            )
        return postprocess_query(
            outputs["boxes"][0], outputs["scores"][0],
            image_size=(image.height, image.width),
            score_threshold=threshold, max_detections=self.max_detections,
            box_format=str(self.metadata.get("box_format", "cxcywh")),
            score_kind=str(self.metadata.get("score_kind", "logits")),
            masks=outputs["masks"][0] if "masks" in outputs else None,
        )

    def _stretch(self, image: Image) -> Any:
        """Plain resize to the square input (DETR models), then optional mean/std."""
        return stretch_image(
            image, self.image_size,
            mean=self.preprocess.get("mean"), std=self.preprocess.get("std"),
        )

    def predict_batch(
        self, sources: Sequence[ImageSource], *, score_threshold: float | None = None
    ) -> list[list[Detection]]:
        """Detect objects in several images; one result list per input."""
        return [self.predict(item, score_threshold=score_threshold) for item in sources]

    def _run(self, tensor: Any) -> dict[str, Any]:
        """Execute the graph; return its outputs (numpy arrays) by role."""
        size = self.image_size
        try:
            import numpy as np
        except ImportError as exc:
            raise LofopError(
                "numpy is required for lofop.runtime: pip install numpy"
            ) from exc
        try:
            # Zero-copy view of letterbox's float32 buffer -- no per-element
            # conversion of the 3 * size * size input.
            batch = (
                tensor[None] if isinstance(tensor, np.ndarray)
                else np.frombuffer(tensor, dtype=np.float32)
            ).reshape(1, 3, size, size)
            names = list(dict.fromkeys(self._outputs.values()))
            values = self._session.run(names, {self._input_name: batch})
        except Exception as exc:
            raise LofopError(
                f"Inference failed: {exc}", context={"path": str(self.model_path)}
            ) from exc
        by_name = {name: np.asarray(value) for name, value in zip(names, values)}
        outputs = {role: by_name[name] for role, name in self._outputs.items()}
        boxes, scores = outputs["boxes"], outputs["scores"]
        rows = boxes.shape[:-1]
        per_box = [outputs[role] for role in ("coefficients", "keypoints") if role in outputs]
        if boxes.ndim < 2 or boxes.shape[-1] != 4 or scores.shape[:-1] != rows or any(
            value.shape[:len(rows)] != rows for value in per_box
        ):
            # A damaged or foreign file: say so here instead of failing on an index later.
            raise LofopError(
                "Model outputs do not fit together; expected boxes (1, N, 4) and one row of "
                "scores per box",
                context={"path": str(self.model_path),
                         **{role: value.shape for role, value in outputs.items()}},
            )
        outputs["boxes"] = boxes.reshape(1, -1, 4)
        outputs["scores"] = scores.reshape(1, -1, int(scores.shape[-1]))
        return outputs

    # -- introspection -------------------------------------------------------

    @property
    def class_names(self) -> list[str] | None:
        """Class names by index, when known (given, or stored in the model)."""
        return list(self._class_names) if self._class_names else None

    def class_name(self, label: int) -> str:
        """Name for a class index, falling back to ``class_<index>``."""
        if self._class_names and 0 <= label < len(self._class_names):
            return self._class_names[label]
        return f"class_{label}"

    @property
    def providers(self) -> list[str]:
        """Execution providers the session is actually using."""
        return list(self._session.get_providers())

    @property
    def ops_backend(self) -> str:
        """Active native ops tier: ``cuda``, ``native``, or ``python``."""
        return ops_backend()

    def __repr__(self) -> str:
        return (
            f"Detector(model={self.model_path.name!r}, image_size={self.image_size}, "
            f"providers={self.providers}, ops={self.ops_backend})"
        )


def stretch_image(
    source: ImageSource,
    size: int,
    *,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> Any:
    """The (3, size, size) float32 input a DETR-style model takes.

    A plain (aspect-changing) bilinear resize to ``size x size`` with half-pixel
    centres and no antialiasing -- the same arithmetic as torch's
    ``F.interpolate(..., mode="bilinear", align_corners=False)`` -- scaled to
    ``[0, 1]``, then normalized with ``mean``/``std`` when given. The RT-DETR
    adapter and the runtime share this function, so a model and its export
    see identical pixels.
    """
    import numpy as np

    image = to_runtime_image(source)
    pixels = np.frombuffer(image.pixels, dtype=np.uint8).reshape(
        image.height, image.width, image.channels
    ).astype(np.float32) / 255.0
    if image.channels == 1:
        pixels = np.repeat(pixels, 3, axis=2)
    rows = _linear_taps(image.height, size)
    cols = _linear_taps(image.width, size)
    pixels = pixels[rows[0]] * rows[2][:, None, None] + pixels[rows[1]] * rows[3][:, None, None]
    pixels = (pixels[:, cols[0]] * cols[2][None, :, None]
              + pixels[:, cols[1]] * cols[3][None, :, None])
    if mean is not None and std is not None:
        pixels = (pixels - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1), dtype=np.float32)


def _linear_taps(source: int, target: int) -> tuple[Any, Any, Any, Any]:
    """``(low index, high index, low weight, high weight)`` per output pixel."""
    import numpy as np

    src = (np.arange(target, dtype=np.float64) + 0.5) * (source / target) - 0.5
    src = np.clip(src, 0.0, None)
    low = np.minimum(np.floor(src).astype(np.int64), source - 1)
    high = np.minimum(low + 1, source - 1)
    frac = (src - low).astype(np.float32)
    return low, high, 1.0 - frac, frac


def to_runtime_image(source: ImageSource) -> Image:
    """A runtime :class:`Image` from a path, PIL image, array, or Image.

    Arrays are HWC (or HW) RGB, the layout OpenCV frames have after a
    BGR-to-RGB conversion; :func:`lofop.data.pixels.array_to_uint8` says how
    each dtype is read.
    """
    if isinstance(source, Image):
        return source
    if isinstance(source, (str, Path)):
        return Image.load(source)
    if hasattr(source, "getbands"):  # PIL image
        from lofop.data.pixels import to_rgb

        rgb = to_rgb(source)
        return Image(rgb.width, rgb.height, 3, rgb.tobytes())
    if hasattr(source, "detach"):
        raise LofopError(
            "lofop.runtime takes images, not torch tensors: pass a path, PIL "
            "image or HWC uint8 array (or use lofop.Detector for tensors)"
        )
    if getattr(source, "ndim", None) in (2, 3):
        import numpy as np

        from lofop.data.pixels import array_to_uint8

        array = array_to_uint8(source)
        height, width, channels = array.shape
        return Image(width, height, channels, np.ascontiguousarray(array).tobytes())
    raise LofopError("Unsupported image source", context={"type": type(source).__name__})
