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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

from lofop.core.exceptions import LofopError
from lofop.core.logging import get_logger
from lofop.deploy.postprocess import Results, postprocess_dense
from lofop.ops import backend as ops_backend
from lofop.ops.preprocess import (
    DEFAULT_PAD_VALUE,
    letterbox,
    nonempty_boxes,
    unletterbox_boxes,
)
from lofop.runtime.image import Image

logger = get_logger(__name__)

__all__ = ["Detection", "Detector"]

ImageSource = Union[str, Path, Image, Any]  # also PIL images and HWC uint8 arrays

_DEFAULT_SIZE = 640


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
        nms_iou: IoU threshold for class-aware NMS.
        max_detections: Cap on detections returned per image.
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
        nms_iou: float = 0.6,
        max_detections: int = 300,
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
        self.nms_iou = float(nms_iou)
        self.max_detections = int(max_detections)
        self.soft_nms = bool(soft_nms)
        self.pad_value = float(pad_value)

        self._session = self._open_session(providers)
        outputs = [o.name for o in self._session.get_outputs()]
        if len(outputs) < 2:
            raise LofopError(
                "Model does not expose LOFOP's dense (boxes, scores) outputs",
                context={"outputs": outputs, "path": str(self.model_path)},
            )
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = outputs[:2]
        self.metadata = self._read_metadata()
        self.image_size = image_size or self._infer_image_size()
        stored_names = self.metadata.get("class_names")
        self._class_names = (
            list(class_names) if class_names
            else [str(name) for name in stored_names] if isinstance(stored_names, list)
            else None
        )
        logger.info(
            "Loaded %s (input %d, ops backend %s)",
            self.model_path.name, self.image_size, ops_backend(),
        )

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
        image's shape, and per-stage timings (``results.speed``).
        """
        start = time.perf_counter()
        image = to_runtime_image(source)
        threshold = self.score_threshold if score_threshold is None else float(score_threshold)
        tensor, meta = letterbox(
            image.pixels, image.width, image.height,
            channels=image.channels, size=self.image_size, pad_value=self.pad_value,
        )
        prepared = time.perf_counter()
        boxes, scores = self._run(tensor)
        inferred = time.perf_counter()
        # The same torch-free post-processing the documented deployment path
        # uses: dense best-class decode plus class-aware NMS, both native.
        detections = postprocess_dense(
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
        done = time.perf_counter()
        return Results(
            boxes=[[float(v) for v in mapped[i]] for i in keep],
            scores=[float(detections.scores[i]) for i in keep],
            labels=[int(detections.labels[i]) for i in keep],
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

    def predict_batch(
        self, sources: Sequence[ImageSource], *, score_threshold: float | None = None
    ) -> list[list[Detection]]:
        """Detect objects in several images; one result list per input."""
        return [self.predict(item, score_threshold=score_threshold) for item in sources]

    def _run(self, tensor: Any) -> tuple[list[list[float]], list[list[float]]]:
        """Execute the graph; return dense boxes (N,4) and scores (N,C)."""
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
            batch = np.frombuffer(tensor, dtype=np.float32).reshape(1, 3, size, size)
            raw_boxes, raw_scores = self._session.run(
                self._output_names, {self._input_name: batch}
            )
        except Exception as exc:
            raise LofopError(
                f"Inference failed: {exc}", context={"path": str(self.model_path)}
            ) from exc
        boxes = np.asarray(raw_boxes).reshape(-1, 4).tolist()
        scores_array = np.asarray(raw_scores)
        scores = scores_array.reshape(-1, int(scores_array.shape[-1])).tolist()
        return boxes, scores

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


def to_runtime_image(source: ImageSource) -> Image:
    """A runtime :class:`Image` from a path, PIL image, array, or Image.

    Arrays are HWC (or HW) uint8 RGB, the layout OpenCV frames have after a
    BGR-to-RGB conversion; float arrays are read as ``[0, 1]``.
    """
    if isinstance(source, Image):
        return source
    if isinstance(source, (str, Path)):
        return Image.load(source)
    if hasattr(source, "getbands"):  # PIL image
        rgb = source.convert("RGB")
        return Image(rgb.width, rgb.height, 3, rgb.tobytes())
    if hasattr(source, "detach"):
        raise LofopError(
            "lofop.runtime takes images, not torch tensors: pass a path, PIL "
            "image or HWC uint8 array (or use lofop.Detector for tensors)"
        )
    if getattr(source, "ndim", None) in (2, 3):
        import numpy as np

        array = np.asarray(source)
        if array.dtype != np.uint8:
            array = (np.clip(array, 0, 1) * 255).round().astype(np.uint8)
        if array.ndim == 2:
            array = array[:, :, None]
        if array.shape[2] not in (1, 3):
            raise LofopError(
                "Arrays must be HWC with 1 or 3 channels", context={"shape": list(array.shape)}
            )
        height, width, channels = array.shape
        return Image(width, height, channels, np.ascontiguousarray(array).tobytes())
    raise LofopError("Unsupported image source", context={"type": type(source).__name__})
