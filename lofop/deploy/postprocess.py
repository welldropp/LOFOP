"""Post-processing and the unified result type for LOFOP detectors.

Torch-free companion to the ONNX graph: takes the dense ``(boxes, scores)``
arrays an exported LOFOP model produces, applies score thresholding and
LOFOP's native class-aware NMS, and returns final detections. Depends only
on the core framework (the C++ ops fast path applies automatically), so it
runs next to onnxruntime, TensorRT, or OpenVINO without a PyTorch install.

It also defines :class:`Results`, the one result type every LOFOP inference
path returns -- :class:`lofop.Detector` (PyTorch), and :class:`lofop.LOFOP`
over an exported ``.onnx`` file -- so code written against one serves the
other unchanged. ``Detections`` is the same class under its earlier name.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from lofop.core.exceptions import LofopError, missing_dependency
from lofop.ops import batched_nms, class_offset_boxes, decode_dense, soft_nms

__all__ = ["Results", "Detections", "postprocess_dense", "render_annotations", "as_pil_image"]

# Keys of Results.speed, in pipeline order.
SPEED_KEYS = ("preprocess_ms", "inference_ms", "postprocess_ms")


@dataclass(frozen=True)
class Results:
    """Final detections for one image -- the result type of every LOFOP path.

    ``boxes``/``scores``/``labels`` are plain Python lists so results work
    (and serialize) without numpy or torch; :attr:`xyxy` gives the boxes as
    a numpy array when numpy is installed.

    Attributes:
        boxes: (K, 4) xyxy boxes in the source image's own pixels.
        scores: K confidence scores, descending.
        labels: K class indices.
        masks: Optional per-detection masks -- a (K, H, W) bool tensor when
            produced by a segmentation model, else ``None``.
        keypoints: Optional per-detection keypoints -- (K, num_keypoints, 3)
            ``(x, y, visibility)`` rows when produced by a pose model, else
            ``None``.
        tracker_ids: Optional K persistent track identities, present when the
            results came from ``track()``, else ``None``.
        save_path: Where the rendered image was written, when produced by
            ``predict(save=True)``, else ``None``.
        class_names: The model's class names, indexed by label; see
            :attr:`names` for the per-detection names.
        orig_shape: ``(height, width)`` of the source image.
        speed: Milliseconds spent per stage for this image:
            ``preprocess_ms``, ``inference_ms``, ``postprocess_ms``.
        orig_img: The source image (PIL image, path, or array), kept so
            :meth:`plot` can draw without being handed it again. Excluded
            from comparisons and ``repr``.
        source: The source's file name or stream label, when it had one.
    """

    boxes: Sequence[Sequence[float]]
    scores: Sequence[float]
    labels: Sequence[int]
    masks: Any = None
    keypoints: Any = None
    tracker_ids: list[int] | None = None
    save_path: Path | None = None
    class_names: Sequence[str] | None = None
    orig_shape: tuple[int, int] | None = None
    speed: Mapping[str, float] = field(default_factory=dict)
    orig_img: Any = field(default=None, repr=False, compare=False)
    source: str | None = None

    def __len__(self) -> int:
        return len(self.scores)

    # -- views ---------------------------------------------------------------

    @property
    def names(self) -> list[str]:
        """Class name of each detection (``class_<i>`` when none is known)."""
        return [self.class_name(int(label)) for label in self.labels]

    def class_name(self, label: int) -> str:
        """Name for a class index, falling back to ``class_<index>``."""
        names = self.class_names
        if names is not None and 0 <= label < len(names):
            return str(names[label])
        return f"class_{label}"

    @property
    def xyxy(self) -> Any:
        """Boxes as a ``(K, 4)`` float32 numpy array (needs numpy)."""
        numpy = _numpy("Results.xyxy")
        return numpy.asarray(self.boxes, dtype=numpy.float32).reshape(len(self), 4)

    @property
    def confidence(self) -> Any:
        """Scores as a ``(K,)`` float32 numpy array (needs numpy)."""
        numpy = _numpy("Results.confidence")
        return numpy.asarray(self.scores, dtype=numpy.float32).reshape(len(self))

    @property
    def class_id(self) -> Any:
        """Labels as a ``(K,)`` int64 numpy array (needs numpy)."""
        numpy = _numpy("Results.class_id")
        return numpy.asarray(self.labels, dtype=numpy.int64).reshape(len(self))

    # -- selection -------------------------------------------------------------

    def select(self, indices: Sequence[int]) -> Results:
        """A copy holding only the detections at ``indices``, in that order."""
        keep = [int(i) for i in indices]
        return replace(
            self,
            boxes=[list(self.boxes[i]) for i in keep],
            scores=[float(self.scores[i]) for i in keep],
            labels=[int(self.labels[i]) for i in keep],
            masks=_take(self.masks, keep),
            keypoints=_take(self.keypoints, keep),
            tracker_ids=None if self.tracker_ids is None else [self.tracker_ids[i] for i in keep],
        )

    def filter_by_class(self, thresholds: Mapping[int, float], default: float) -> Results:
        """Keep detections scoring at least their class's threshold.

        Args:
            thresholds: Class index to minimum score.
            default: Minimum score for classes not in ``thresholds``.
        """
        keep = [
            i for i, (score, label) in enumerate(zip(self.scores, self.labels))
            if score >= thresholds.get(int(label), default)
        ]
        return self if len(keep) == len(self) else self.select(keep)

    # -- export ------------------------------------------------------------------

    def to_dict(self, *, include_masks: bool = False) -> dict[str, Any]:
        """JSON-ready dict: image metadata plus one entry per detection.

        Masks are large, so they are left out unless ``include_masks`` is set;
        each is then a nested list of 0/1 rows.
        """
        rows = []
        for i in range(len(self)):
            row: dict[str, Any] = {
                "box": [float(v) for v in self.boxes[i]],
                "score": float(self.scores[i]),
                "label": int(self.labels[i]),
                "name": self.class_name(int(self.labels[i])),
            }
            if self.tracker_ids is not None:
                row["tracker_id"] = int(self.tracker_ids[i])
            if self.keypoints is not None:
                row["keypoints"] = _nested_floats(self.keypoints[i])
            if include_masks and self.masks is not None:
                row["mask"] = _mask_rows(self.masks[i])
            rows.append(row)
        return {
            "source": self.source,
            "orig_shape": list(self.orig_shape) if self.orig_shape else None,
            "speed": {key: float(value) for key, value in self.speed.items()},
            "detections": rows,
        }

    def to_json(self, *, include_masks: bool = False, **json_kwargs: Any) -> str:
        """:meth:`to_dict` as a JSON string; ``json_kwargs`` go to ``json.dumps``."""
        return json.dumps(self.to_dict(include_masks=include_masks), **json_kwargs)

    def to_supervision(self) -> Any:
        """Convert to a ``supervision.Detections``.

        Requires the supervision extra (``pip install "lofop[supervision]"``);
        the import happens here, not at module load.
        """
        from lofop.tracking.supervision_bridge import to_supervision

        return to_supervision(self)

    # -- rendering ---------------------------------------------------------------

    def plot(
        self,
        image: Any = None,
        *,
        show_labels: bool = True,
        show_conf: bool = True,
        line_width: int | None = None,
    ) -> Any:
        """Draw the detections and return the annotated PIL image.

        Args:
            image: What to draw on; defaults to the source image the results
                came from (:attr:`orig_img`). A path, PIL image, HWC uint8
                numpy array, or CHW float tensor.
            show_labels: Put class names in the captions.
            show_conf: Put scores in the captions.
            line_width: Box outline width; scales with the image by default.
        """
        source = self.orig_img if image is None else image
        if source is None:
            raise LofopError(
                "No image to draw on: these results do not hold their source "
                "image; pass one to plot(image)"
            )
        canvas = as_pil_image(source)
        masks = None
        if self.masks is not None and len(self.masks):
            masks = [_mask_image(mask) for mask in self.masks]
        return render_annotations(
            canvas, self.boxes, self.labels,
            scores=self.scores if show_conf else None,
            class_names=[self.class_name(i) for i in range(max(self.labels, default=-1) + 1)],
            show_labels=show_labels, masks=masks, keypoints=self.keypoints,
            # Predicted visibility is a probability; ground truth uses 0/1/2.
            visibility_threshold=0.5, line_width=line_width,
        )

    def save(self, path: str | Path, **plot_kwargs: Any) -> Path:
        """Write :meth:`plot` to ``path`` (format from the suffix); return it."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.plot(**plot_kwargs).save(target)
        return target


# The earlier name; kept so existing code and pickles keep working.
Detections = Results


def render_annotations(
    image: Any,
    boxes: Sequence[Sequence[float]],
    labels: Sequence[int],
    *,
    scores: Sequence[float] | None,
    class_names: Sequence[str],
    show_labels: bool = True,
    masks: Sequence[Any] | None = None,
    keypoints: Sequence[Sequence[Sequence[float]]] | None = None,
    visibility_threshold: float = 0.0,
    line_width: int | None = None,
) -> Any:
    """Draw masks, then boxes and captions, then keypoints onto a copy of ``image``."""
    from lofop.data.visualize import draw_boxes, draw_keypoints, draw_masks

    if masks:
        image = draw_masks(image, masks, labels=labels)
    image = draw_boxes(
        image, boxes, labels=labels, scores=scores, class_names=class_names,
        width=line_width or max(1, round(max(image.size) / 320)), show_labels=show_labels,
    )
    if keypoints is not None and len(keypoints):
        image = draw_keypoints(
            image, keypoints, labels=labels, visibility_threshold=visibility_threshold,
        )
    return image


def as_pil_image(source: Any) -> Any:
    """An RGB PIL image from a path, PIL image, LOFOP runtime image or array.

    Arrays: a torch tensor is read as CHW float in ``[0, 1]`` (the layout the
    PyTorch SDK takes); any other array as HWC (or HW) uint8 RGB.
    """
    from PIL import Image

    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, (str, Path)):
        with Image.open(source) as handle:
            return handle.convert("RGB")
    if hasattr(source, "pixels") and hasattr(source, "channels"):  # lofop.runtime.Image
        mode = "RGB" if source.channels == 3 else "L"
        return Image.frombytes(mode, (source.width, source.height), source.pixels).convert("RGB")
    numpy = _numpy("drawing an array image")
    if hasattr(source, "detach"):  # torch tensor, CHW float in [0, 1]
        array = source.detach().cpu().float()
        if array.ndim == 4:
            array = array[0]
        array = (array.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    else:
        array = numpy.asarray(source)
        if array.dtype != numpy.uint8:
            array = (numpy.clip(array, 0, 1) * 255).round().astype(numpy.uint8)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    return Image.fromarray(array).convert("RGB")


def _mask_image(mask: Any) -> Any:
    """One instance mask (tensor, array or PIL image) as an 8-bit PIL image."""
    from PIL import Image

    if isinstance(mask, Image.Image):
        return mask
    numpy = _numpy("drawing masks")
    array = mask.detach().cpu().numpy() if hasattr(mask, "detach") else numpy.asarray(mask)
    return Image.fromarray((array > 0).astype(numpy.uint8) * 255, mode="L")


def _mask_rows(mask: Any) -> list[list[int]]:
    array = mask.detach().cpu() if hasattr(mask, "detach") else mask
    return [[1 if value else 0 for value in row] for row in array.tolist()]


def _nested_floats(value: Any) -> Any:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_nested_floats(v) for v in value]
    return float(value)


def _take(values: Any, keep: list[int]) -> Any:
    """``values`` restricted to rows ``keep``, for lists, arrays and tensors."""
    if values is None:
        return None
    if hasattr(values, "shape"):  # numpy arrays and torch tensors index by list
        return values[keep]
    return [values[i] for i in keep]


def _numpy(feature: str) -> Any:
    try:
        import numpy
    except ModuleNotFoundError as exc:
        raise missing_dependency("numpy", "deploy", feature=feature) from exc
    return numpy


def postprocess_dense(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[Sequence[float]],
    *,
    score_threshold: float = 0.25,
    nms_iou: float = 0.6,
    max_detections: int = 300,
    soft: bool = False,
    soft_sigma: float = 0.5,
) -> Results:
    """Turn one image's dense model outputs into final detections.

    Args:
        boxes: (N, 4) decoded xyxy boxes (the ONNX ``boxes`` output, one
            image; numpy arrays and nested lists both work).
        scores: (N, C) per-class scores (the ONNX ``scores`` output).
        score_threshold: Minimum class score to consider a candidate.
        nms_iou: IoU threshold for class-aware NMS.
        max_detections: Cap on returned detections.
        soft: Use class-aware Soft-NMS (gaussian decay) instead of greedy
            NMS; better in crowded scenes. Returned scores are the decayed
            ones.
        soft_sigma: Gaussian decay width for Soft-NMS.
    """
    indices, candidate_labels, _ = decode_dense(scores, score_threshold=score_threshold)
    candidate_boxes = [[float(v) for v in boxes[i]] for i in indices]
    # Re-read the winning scores from the input rows: the native kernel works
    # in float32, and callers expect their exact values back.
    candidate_scores = [float(scores[i][lab]) for i, lab in zip(indices, candidate_labels)]
    if soft:
        shifted = class_offset_boxes(candidate_boxes, candidate_labels)
        keep, kept_scores = soft_nms(
            shifted, candidate_scores, sigma=soft_sigma,
            score_threshold=score_threshold, max_keep=max_detections,
        )
        return Results(
            boxes=[candidate_boxes[i] for i in keep],
            scores=kept_scores,
            labels=[candidate_labels[i] for i in keep],
        )
    keep = batched_nms(
        candidate_boxes, candidate_scores, candidate_labels,
        iou_threshold=nms_iou, max_keep=max_detections,
    )
    return Results(
        boxes=[candidate_boxes[i] for i in keep],
        scores=[candidate_scores[i] for i in keep],
        labels=[candidate_labels[i] for i in keep],
    )
