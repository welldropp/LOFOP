"""Post-processing and the unified result type for LOFOP detectors.

Torch-free companion to the ONNX graph: takes the dense ``(boxes, scores)``
arrays an exported LOFOP model produces, applies score thresholding and
LOFOP's native class-aware NMS, and returns final detections. Depends only
on the core framework (the C++ ops fast path applies automatically), so it
runs next to onnxruntime or OpenVINO without a PyTorch install.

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

from lofop.core.exceptions import DataError, LofopError, missing_dependency
from lofop.ops import batched_nms, class_offset_boxes, decode_dense, soft_nms

__all__ = [
    "Results", "Detections", "postprocess_dense", "select_dense", "select_slots",
    "slot_order", "postprocess_query",
    "assemble_masks", "unletterbox_keypoints", "render_annotations", "as_pil_image",
    "write_new_image",
]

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
        texts: Optional K recognized strings, one per box, present when the
            results came from an OCR model, else ``None``. :meth:`plot`
            captions each box with its text, and :meth:`to_dict` /
            :meth:`to_json` add a ``text`` entry per detection.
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
    texts: list[str] | None = None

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
            texts=None if self.texts is None else [self._text(i) for i in keep],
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
            if self.texts is not None:
                row["text"] = self._text(i)
            if self.keypoints is not None:
                row["keypoints"] = _nested_floats(self.keypoints[i])
            if include_masks and self.masks is not None:
                row["mask"] = _mask_rows(self.masks[i])
            rows.append(row)
        record = {
            "source": self.source,
            "orig_shape": list(self.orig_shape) if self.orig_shape else None,
            "speed": {key: float(value) for key, value in self.speed.items()},
            "detections": rows,
        }
        if self.texts is not None:
            record["text"] = self.text
        return record

    def to_json(self, *, include_masks: bool = False, **json_kwargs: Any) -> str:
        """:meth:`to_dict` as a JSON string; ``json_kwargs`` go to ``json.dumps``."""
        if self.texts is not None:
            json_kwargs.setdefault("ensure_ascii", False)  # OCR text stays readable
        return json.dumps(self.to_dict(include_masks=include_masks), **json_kwargs)

    @property
    def text(self) -> str:
        """All recognized text in reading order (top-to-bottom, left-to-right
        by line), one line per text row; ``""`` when there is none."""
        if not self.texts:
            return ""
        keep = [i for i in range(len(self.boxes)) if self._text(i)]
        lines = _reading_lines([self.boxes[i] for i in keep], [self._text(i) for i in keep])
        return "\n".join(" ".join(line) for line in lines)

    def _text(self, index: int) -> str:
        """The text of detection ``index`` (``""`` past the end of ``texts``)."""
        texts = self.texts or ()
        return str(texts[index]) if index < len(texts) else ""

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
            visibility_threshold=0.5, line_width=line_width, captions=self.texts,
        )

    def save(self, path: str | Path, **plot_kwargs: Any) -> Path:
        """Write :meth:`plot` to ``path`` (format from the suffix); return it."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self.plot(**plot_kwargs).save(target)
        return target

    def show(self, **plot_kwargs: Any) -> Any:
        """Open :meth:`plot` in the system image viewer; return the drawn image.

        Uses Pillow's viewer, so it works with LOFOP's default (headless)
        OpenCV. For a live window over a video or camera, use
        ``predict(source, show=True)``. ``plot_kwargs`` go to :meth:`plot`.
        """
        rendered = self.plot(**plot_kwargs)
        rendered.show(title=Path(self.source).name if self.source else "LOFOP")
        return rendered

    def save_crop(
        self,
        save_dir: str | Path = "runs/crops",
        file_name: str | None = None,
        *,
        image: Any = None,
    ) -> list[Path]:
        """Save each detection's box region as its own image.

        Crops are written as ``save_dir/<class name>/<file_name>.jpg``, and,
        like every LOFOP writer, never replace an existing file
        (``<file_name>_1.jpg``, ...). Boxes are clipped to the image, and
        boxes with no pixels left after clipping are skipped.

        Args:
            save_dir: Root directory; one sub-directory per class name.
            file_name: File stem; defaults to the source's stem, else
                ``"crop"``.
            image: The image to crop; defaults to the source image these
                results hold (:attr:`orig_img`).

        Returns:
            The written paths, in detection order (skipped boxes omitted).
        """
        source = self.orig_img if image is None else image
        if source is None:
            raise LofopError(
                "No image to crop: these results do not hold their source image; "
                "pass one to save_crop(image=...)"
            )
        picture = as_pil_image(source)
        width, height = picture.size
        stem = file_name or (Path(self.source).stem if self.source else "crop")
        root = Path(save_dir)
        written: list[Path] = []
        for box, label in zip(self.boxes, self.labels):
            x1, y1, x2, y2 = (float(v) for v in box)
            left, top = max(0, int(x1)), max(0, int(y1))
            right, bottom = min(width, int(-(-x2 // 1))), min(height, int(-(-y2 // 1)))
            if right <= left or bottom <= top:
                continue
            directory = root / _safe_dir_name(self.class_name(int(label)))
            directory.mkdir(parents=True, exist_ok=True)
            crop = picture.crop((left, top, right, bottom))
            written.append(write_new_image(crop, directory, stem, ".jpg"))
        return written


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
    captions: Sequence[str] | None = None,
) -> Any:
    """Draw masks, then boxes and captions, then keypoints onto a copy of ``image``."""
    from lofop.data.visualize import draw_boxes, draw_keypoints, draw_masks

    if masks:
        image = draw_masks(image, masks, labels=labels)
    image = draw_boxes(
        image, boxes, labels=labels, scores=scores, class_names=class_names,
        width=line_width or max(1, round(max(image.size) / 320)), show_labels=show_labels,
        captions=captions,
    )
    if keypoints is not None and len(keypoints):
        image = draw_keypoints(
            image, keypoints, labels=labels, visibility_threshold=visibility_threshold,
        )
    return image


def as_pil_image(source: Any) -> Any:
    """An RGB PIL image from a path, PIL image, LOFOP runtime image or array.

    Arrays: a torch tensor is read as CHW float in ``[0, 1]`` (the layout the
    PyTorch SDK takes); any other array as HWC (or HW) RGB, see
    :func:`lofop.data.pixels.array_to_uint8`.
    """
    from PIL import Image

    from lofop.data.pixels import array_to_image, to_rgb

    if isinstance(source, Image.Image):
        return to_rgb(source)
    if isinstance(source, (str, Path)):
        from lofop.data.orientation import open_image

        try:
            return open_image(source)
        except OSError as exc:
            raise DataError(f"Cannot load image: {exc}", context={"path": str(source)}) from exc
    if hasattr(source, "pixels") and hasattr(source, "channels"):  # lofop.runtime.Image
        mode = "RGB" if source.channels == 3 else "L"
        return Image.frombytes(mode, (source.width, source.height), source.pixels).convert("RGB")
    numpy = _numpy("drawing an array image")
    if hasattr(source, "detach"):  # torch tensor, CHW float in [0, 1]
        array = source.detach().cpu().float()
        if array.ndim == 4:
            array = array[0]
        return array_to_image((array.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy())
    return array_to_image(numpy.asarray(source))


def write_new_image(image: Any, directory: Path, stem: str, suffix: str) -> Path:
    """Save under ``directory`` as ``stem``/``stem_<n>`` -- never replacing a file.

    The exclusive-create open makes the no-overwrite rule hold even when
    several processes write into the same directory.
    """
    fmt = "JPEG" if suffix == ".jpg" else "PNG"
    for attempt in range(100_000):
        path = directory / (f"{stem}{suffix}" if attempt == 0 else f"{stem}_{attempt}{suffix}")
        try:
            with path.open("xb") as handle:
                image.save(handle, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
        except FileExistsError:
            continue
        return path
    raise LofopError("No free file name for the image",
                     context={"directory": str(directory), "stem": stem})


def _safe_dir_name(name: str) -> str:
    """A class name usable as one directory name on every OS."""
    cleaned = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in name).strip(" .")
    return cleaned or "unnamed"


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


def _reading_lines(boxes: Sequence[Sequence[float]], texts: Sequence[str]) -> list[list[str]]:
    """``texts`` grouped into lines (boxes whose vertical centres overlap),
    lines top to bottom and words left to right."""
    order = sorted(range(len(texts)), key=lambda i: (float(boxes[i][1]), float(boxes[i][0])))
    lines: list[tuple[float, float, list[int]]] = []  # (top, bottom, members)
    for i in order:
        x1, y1, x2, y2 = (float(v) for v in boxes[i])
        centre = (y1 + y2) / 2
        for index, (top, bottom, members) in enumerate(lines):
            if top <= centre <= bottom:
                members.append(i)
                lines[index] = (min(top, y1), max(bottom, y2), members)
                break
        else:
            lines.append((y1, y2, [i]))
    return [
        [str(texts[i]) for i in sorted(members, key=lambda i: float(boxes[i][0]))]
        for _, _, members in lines
    ]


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
    return select_dense(
        boxes, scores, score_threshold=score_threshold, nms_iou=nms_iou,
        max_detections=max_detections, soft=soft, soft_sigma=soft_sigma,
    )[1]


def select_dense(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[Sequence[float]],
    *,
    score_threshold: float = 0.25,
    nms_iou: float = 0.6,
    max_detections: int = 300,
    soft: bool = False,
    soft_sigma: float = 0.5,
) -> tuple[list[int], Results]:
    """:func:`postprocess_dense` plus the row index of every kept detection.

    The row indices pick each detection's extras out of the other dense
    outputs -- mask coefficients, keypoints -- for segmentation and pose.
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
    else:
        keep = batched_nms(
            candidate_boxes, candidate_scores, candidate_labels,
            iou_threshold=nms_iou, max_keep=max_detections,
        )
        kept_scores = [candidate_scores[i] for i in keep]
    return [indices[i] for i in keep], Results(
        boxes=[candidate_boxes[i] for i in keep],
        scores=list(kept_scores),
        labels=[candidate_labels[i] for i in keep],
    )


def select_slots(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[Sequence[float]],
    *,
    score_threshold: float = 0.25,
    max_detections: int = 300,
) -> Results:
    """Final detections from an NMS-free LOFOP graph (LF-DETR, ``lofop-q-*``).

    Each query slot contributes at most one detection: its best class (the
    first on a tie), kept when its score is at least ``score_threshold``. Kept
    slots are sorted by score, descending and stable (equal scores keep slot
    order), and capped at ``max_detections``. **No suppression** -- training
    gave every object one slot.

    The best-class pass is the native ``decode_dense`` kernel the C++ SDK
    calls too, and the ordering rule is the C++ SDK's, so both runtimes (and
    ``LOFOP(...).predict`` in PyTorch) return the same list.

    Args:
        boxes: (Q, 4) xyxy boxes in input pixels.
        scores: (Q, C) class probabilities.
        score_threshold: Minimum score.
        max_detections: Cap on returned detections; ``<= 0`` keeps all.
    """
    slots, labels, kept_scores = slot_order(
        scores, score_threshold=score_threshold, max_detections=max_detections)
    return Results(
        boxes=[[float(v) for v in boxes[slot]] for slot in slots],
        scores=kept_scores,
        labels=labels,
    )


def slot_order(
    scores: Sequence[Sequence[float]],
    *,
    score_threshold: float = 0.25,
    max_detections: int = 300,
) -> tuple[list[int], list[int], list[float]]:
    """The query slots :func:`select_slots` keeps, in output order.

    Returns ``(slots, labels, scores)``; segmentation graphs use ``slots`` to
    pick the kept queries' mask coefficients.
    """
    indices, labels, _ = decode_dense(scores, score_threshold=score_threshold)
    kept_scores = [float(scores[i][label]) for i, label in zip(indices, labels)]
    order = sorted(range(len(indices)), key=lambda k: -kept_scores[k])
    if max_detections > 0:
        order = order[:max_detections]
    return ([int(indices[k]) for k in order], [int(labels[k]) for k in order],
            [kept_scores[k] for k in order])


def _bilinear_matrix(targets: Any, source_size: int, target_extent: int) -> Any:
    """(T, source_size) weights sampling ``targets`` like torch's bilinear resize.

    ``targets`` are pixel indices on an axis of length ``target_extent``
    resampled from ``source_size`` (``align_corners=False``, edge-clamped).
    """
    numpy = _numpy("mask assembly")
    src = (numpy.asarray(targets, dtype=numpy.float64) + 0.5) * (
        source_size / target_extent) - 0.5
    src = numpy.clip(src, 0.0, None)
    low = numpy.minimum(numpy.floor(src).astype(numpy.int64), source_size - 1)
    high = numpy.minimum(low + 1, source_size - 1)
    frac = src - low
    weights = numpy.zeros((len(src), source_size), dtype=numpy.float32)
    rows = numpy.arange(len(src))
    numpy.add.at(weights, (rows, low), (1.0 - frac).astype(numpy.float32))
    numpy.add.at(weights, (rows, high), frac.astype(numpy.float32))
    return weights


def _nearest_index(out_size: int, in_size: int) -> Any:
    """Source index of each output pixel for torch's ``nearest`` resize."""
    numpy = _numpy("mask assembly")
    scale = numpy.float32(in_size) / numpy.float32(out_size)
    index = numpy.floor(numpy.arange(out_size, dtype=numpy.float32) * scale).astype(numpy.int64)
    return numpy.minimum(index, in_size - 1)


def assemble_masks(
    coefficients: Any,
    prototypes: Any,
    boxes: Any,
    *,
    input_size: int,
    letterbox: Any,
    threshold: float = 0.5,
) -> Any:
    """Instance masks in original-image pixels from prototype-mask outputs.

    Reproduces :class:`lofop.models.LofopSegment` inference exactly, without
    torch: ``sigmoid(coefficients . prototypes)`` cropped to each box, resized
    bilinearly to the input, thresholded, then the letterbox padding removed
    and the result resized (nearest) to the source image. Only the pixels
    the source image needs are computed.

    Args:
        coefficients: (K, P) coefficients of the kept detections.
        prototypes: (P, Hp, Wp) prototype masks.
        boxes: (K, 4) xyxy boxes of the kept detections in input pixels
            (before un-letterboxing).
        input_size: Side of the square model input.
        letterbox: The :class:`~lofop.ops.preprocess.LetterboxMeta` of the image.
        threshold: Probability above which a mask pixel is on.

    Returns:
        A (K, H, W) bool numpy array at the source image's size.
    """
    numpy = _numpy("mask assembly")
    from lofop.ops.preprocess import letterbox_geometry

    width, height = letterbox.width, letterbox.height
    count = len(boxes)
    if count == 0:
        return numpy.zeros((0, height, width), dtype=bool)
    coeff = numpy.asarray(coefficients, dtype=numpy.float32).reshape(count, -1)
    protos = numpy.asarray(prototypes, dtype=numpy.float32)
    num_protos, proto_h, proto_w = protos.shape
    logits = (coeff @ protos.reshape(num_protos, -1)).reshape(count, proto_h, proto_w)
    probs = 1.0 / (1.0 + numpy.exp(-logits))
    box = numpy.asarray(boxes, dtype=numpy.float32).reshape(count, 4)
    xs = numpy.arange(proto_w, dtype=numpy.float32) + 0.5
    ys = numpy.arange(proto_h, dtype=numpy.float32) + 0.5
    scale_x = numpy.float32(proto_w / input_size)
    scale_y = numpy.float32(proto_h / input_size)
    in_x = (xs >= (box[:, 0] * scale_x)[:, None]) & (xs <= (box[:, 2] * scale_x)[:, None])
    in_y = (ys >= (box[:, 1] * scale_y)[:, None]) & (ys <= (box[:, 3] * scale_y)[:, None])
    probs = probs * (in_y[:, :, None] & in_x[:, None, :])
    _, new_w, new_h, pad_left, pad_top = letterbox_geometry(width, height, input_size)
    # Input-pixel rows/cols that land on each source pixel after the crop and
    # nearest resize; then bilinear weights from the prototype grid to them.
    rows = pad_top + _nearest_index(height, new_h)
    cols = pad_left + _nearest_index(width, new_w)
    weight_y = _bilinear_matrix(rows, proto_h, input_size)
    weight_x = _bilinear_matrix(cols, proto_w, input_size)
    resized = _resample(probs.astype(numpy.float32), weight_y, weight_x)
    return resized > threshold


def _resample(maps: Any, weight_y: Any, weight_x: Any) -> Any:
    """``(K, h, w)`` maps to ``(K, Y, X)``: ``weight_y @ maps @ weight_x.T`` per map.

    Two matrix products, ``O(K * h * X * (w + Y))``; a single three-operand
    einsum would cost ``O(K * Y * X * h * w)``.
    """
    numpy = _numpy("mask assembly")
    columns = numpy.matmul(maps, weight_x.T)  # (K, h, X)
    return numpy.matmul(weight_y, columns)  # (K, Y, X)


def unletterbox_keypoints(keypoints: Any, letterbox: Any) -> list:
    """(K, J, 3) keypoints from input pixels back to source-image pixels."""
    numpy = _numpy("keypoint mapping")
    points = numpy.array(keypoints, dtype=numpy.float32, copy=True)
    if points.size:
        points[..., 0] = (points[..., 0] - letterbox.pad_left) / letterbox.scale
        points[..., 1] = (points[..., 1] - letterbox.pad_top) / letterbox.scale
    return points.tolist()


def postprocess_query(
    boxes: Any,
    scores: Any,
    *,
    image_size: tuple[int, int],
    score_threshold: float = 0.25,
    max_detections: int = 300,
    box_format: str = "cxcywh",
    score_kind: str = "logits",
    masks: Any = None,
) -> Results:
    """Final detections from a set-prediction (DETR-style) model's outputs.

    DETR-family models (RT-DETR, RF-DETR) predict a fixed set of query
    slots with no duplicates to suppress: the best ``max_detections``
    (query, class) pairs above ``score_threshold`` are the detections.

    Args:
        boxes: (Q, 4) boxes normalized to ``[0, 1]`` of the model input.
        scores: (Q, C) class scores: ``logits`` or ``probabilities``.
        image_size: ``(height, width)`` of the source image; the input was a
            plain resize of it, so normalized boxes scale straight to it.
        score_threshold: Minimum score.
        max_detections: Cap on returned detections.
        box_format: ``cxcywh`` or ``xyxy``.
        score_kind: ``logits`` (sigmoid applied here) or ``probabilities``.
        masks: Optional (Q, h, w) mask logits; resized to the source image
            and thresholded at 0.
    """
    numpy = _numpy("query post-processing")
    height, width = image_size
    box = numpy.asarray(boxes, dtype=numpy.float32).reshape(-1, 4)
    logits = numpy.asarray(scores, dtype=numpy.float32)
    logits = logits.reshape(box.shape[0], -1)
    prob = 1.0 / (1.0 + numpy.exp(-logits)) if score_kind == "logits" else logits
    flat = prob.reshape(-1)
    top = min(max_detections, flat.size) if max_detections > 0 else flat.size
    order = numpy.argpartition(-flat, top - 1)[:top] if 0 < top < flat.size else numpy.arange(
        flat.size)
    order = order[numpy.argsort(-flat[order], kind="stable")]
    order = order[flat[order] >= score_threshold]
    queries, labels = numpy.divmod(order, prob.shape[1])
    picked = box[queries]
    if box_format == "cxcywh":
        cx, cy, w, h = picked.T
        picked = numpy.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    picked = picked * numpy.asarray([width, height, width, height], dtype=numpy.float32)
    picked[:, 0::2] = numpy.clip(picked[:, 0::2], 0, width)
    picked[:, 1::2] = numpy.clip(picked[:, 1::2], 0, height)
    mask_out = None
    if masks is not None:
        logits_m = numpy.asarray(masks, dtype=numpy.float32)
        logits_m = logits_m.reshape(box.shape[0], logits_m.shape[-2], logits_m.shape[-1])[queries]
        mask_h, mask_w = logits_m.shape[-2:]
        weight_y = _bilinear_matrix(numpy.arange(height), mask_h, height)
        weight_x = _bilinear_matrix(numpy.arange(width), mask_w, width)
        mask_out = _resample(logits_m, weight_y, weight_x) > 0
    return Results(
        boxes=picked.tolist(),
        scores=flat[order].astype(float).tolist(),
        labels=labels.astype(int).tolist(),
        masks=mask_out,
    )
