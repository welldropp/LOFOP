"""Torch-free OCR: text detection maps in, recognized text boxes out.

Every OCR model LOFOP runs or exports -- the native ``lofop-ocr-*`` family,
and PP-OCR models through the ``ppocr-v4`` / ``rapidocr`` adapters -- uses
the same two-stage design, so one runtime serves them all:

1. **Detection.** A segmentation network gives each pixel a probability of
   lying inside text (a Differentiable Binarization map at inference).
   :func:`db_boxes` thresholds it, turns each connected region into a
   rotated rectangle, scores it by the mean probability inside, and grows
   it back by the shrink ratio the network was trained with ("unclip").
2. **Recognition.** :func:`crop_quad` cuts each box out with a perspective
   warp; a recognizer reads the line as per-column class probabilities and
   :func:`ctc_greedy` decodes them (best path, repeated symbols merged,
   blanks dropped).

:class:`OCRPipeline` runs both stages on ONNX Runtime from an exported
detector whose ``lofop.*`` metadata (``task: ocr``) records the recognizer
file, preprocessing and charset, so ``LOFOP("model.onnx")`` reads text with
neither torch nor the training library installed.

Needs numpy and OpenCV (both ``pip install lofop`` dependencies).
"""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lofop.core.exceptions import LofopError
from lofop.core.logging import get_logger

__all__ = [
    "DetectionSettings",
    "OCRPipeline",
    "RecognitionSettings",
    "crop_quad",
    "ctc_greedy",
    "db_boxes",
    "detection_input",
    "order_quad",
    "read_onnx_metadata",
    "recognition_batch",
]

logger = get_logger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DetectionSettings:
    """How to feed a text detector and read its probability map.

    Attributes:
        limit_side_len: Resize target: the longest side is shrunk to it
            (``limit_type="max"``) or the shortest side grown to it (``"min"``).
        limit_type: ``"max"``, ``"min"``, or ``"fixed"`` (stretch to a
            ``limit_side_len`` square, for fixed-shape engines).
        multiple: Each side is rounded to a multiple of this (the stride).
        mean, std: Per-channel normalization after scaling to ``[0, 1]``.
        channel_order: ``"rgb"`` or ``"bgr"`` (PP-OCR models read BGR).
        thresh: Pixel probability that counts as text.
        box_thresh: Minimum mean probability inside a kept box.
        unclip_ratio: How far boxes are grown back (DB's shrink inverse).
        max_candidates: Regions examined per image.
        min_size: Shortest side, in map pixels, of a kept box.
    """

    limit_side_len: int = 960
    limit_type: str = "max"
    multiple: int = 32
    mean: tuple[float, ...] = IMAGENET_MEAN
    std: tuple[float, ...] = IMAGENET_STD
    channel_order: str = "rgb"
    thresh: float = 0.3
    box_thresh: float = 0.6
    unclip_ratio: float = 1.5
    max_candidates: int = 1000
    min_size: float = 3.0

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> DetectionSettings:
        known = {k: v for k, v in values.items() if k in cls.__dataclass_fields__}
        for key in ("mean", "std"):
            if key in known:
                known[key] = tuple(float(v) for v in known[key])
        return cls(**known)


@dataclass
class RecognitionSettings:
    """How to feed a CTC text recognizer and decode it.

    Attributes:
        charset: The symbol of each class index; ``charset[blank]`` is the
            CTC blank (its text is ignored).
        blank: Index of the CTC blank.
        height: Line height the recognizer reads.
        max_width: Widest line, in pixels after resizing to ``height``.
        min_width: Narrowest padded batch width.
        mean, std: Per-channel normalization after scaling to ``[0, 1]``.
        channel_order: ``"rgb"`` or ``"bgr"``.
        batch_size: Lines per recognizer call.
        output: ``"probabilities"`` or ``"logits"`` (softmax applied here).
    """

    charset: list[str] = field(default_factory=list)
    blank: int = 0
    height: int = 32
    max_width: int = 320
    min_width: int = 32
    mean: tuple[float, ...] = (0.5, 0.5, 0.5)
    std: tuple[float, ...] = (0.5, 0.5, 0.5)
    channel_order: str = "rgb"
    batch_size: int = 8
    output: str = "probabilities"

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> RecognitionSettings:
        known = {k: v for k, v in values.items() if k in cls.__dataclass_fields__}
        for key in ("mean", "std"):
            if key in known:
                known[key] = tuple(float(v) for v in known[key])
        if "charset" in known:
            known["charset"] = [str(c) for c in known["charset"]]
        return cls(**known)


# -- detection ---------------------------------------------------------------------


def _numpy() -> Any:
    import numpy

    return numpy


def _cv2() -> Any:
    try:
        import cv2
    except ModuleNotFoundError as exc:  # pragma: no cover - a core dependency
        raise LofopError("OCR needs OpenCV: pip install opencv-python-headless") from exc
    return cv2


def as_array(image: Any) -> Any:
    """An HWC uint8 RGB numpy array from a path, PIL image or array."""
    from lofop.deploy.postprocess import as_pil_image

    np = _numpy()
    if isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.ndim == 3:
        return image
    return np.asarray(as_pil_image(image).convert("RGB"))


def detection_input(image: Any, settings: DetectionSettings) -> tuple[Any, tuple[int, int]]:
    """The (1, 3, H, W) float32 detector input for an HWC RGB uint8 ``image``.

    Returns the input and its ``(height, width)``.
    """
    cv2 = _cv2()
    height, width = image.shape[:2]
    side = float(settings.limit_side_len)
    if settings.limit_type == "fixed":  # fixed-shape graphs: stretch to a square
        new_h = new_w = int(side)
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return _normalized(resized, settings), (new_h, new_w)
    if settings.limit_type == "min":
        scale = side / min(height, width) if min(height, width) < side else 1.0
    else:
        scale = side / max(height, width) if max(height, width) > side else 1.0
    step = max(1, int(settings.multiple))
    new_h = max(step, int(round(height * scale / step)) * step)
    new_w = max(step, int(round(width * scale / step)) * step)
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return _normalized(resized, settings), (new_h, new_w)


def _normalized(resized: Any, settings: DetectionSettings) -> Any:
    np = _numpy()
    if settings.channel_order == "bgr":
        resized = resized[:, :, ::-1]
    pixels = resized.astype(np.float32) / 255.0
    pixels = (pixels - np.asarray(settings.mean, np.float32)) / np.asarray(settings.std, np.float32)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])


def order_quad(points: Any) -> Any:
    """Four points ordered top-left, top-right, bottom-right, bottom-left."""
    np = _numpy()
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    by_x = points[np.argsort(points[:, 0], kind="stable")]
    left, right = by_x[:2], by_x[2:]
    top_left, bottom_left = left[np.argsort(left[:, 1], kind="stable")]
    top_right, bottom_right = right[np.argsort(right[:, 1], kind="stable")]
    return np.stack([top_left, top_right, bottom_right, bottom_left])


def db_boxes(
    probability: Any,
    settings: DetectionSettings,
    *,
    image_shape: tuple[int, int] | None = None,
) -> list[tuple[Any, float]]:
    """Text quadrilaterals from a (H, W) probability map.

    Args:
        probability: The detector's text probability map.
        settings: Thresholds and the unclip ratio.
        image_shape: ``(height, width)`` to scale the quads to; defaults to
            the map's own size.

    Returns:
        ``(quad, score)`` pairs: a (4, 2) float32 array of corner points
        (ordered, clipped to the image) and the region's mean probability.
    """
    np, cv2 = _numpy(), _cv2()
    probability = np.asarray(probability, dtype=np.float32)
    map_h, map_w = probability.shape
    out_h, out_w = image_shape or (map_h, map_w)
    bitmap = (probability > settings.thresh).astype(np.uint8)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    found: list[tuple[Any, float]] = []
    for contour in contours[: settings.max_candidates]:
        if len(contour) < 3:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < settings.min_size:
            continue
        score = _region_score(probability, contour.reshape(-1, 2))
        if score < settings.box_thresh:
            continue
        # Unclip: training shrank each text region by area * (1 - r^2) / perimeter;
        # grow the box back by area * ratio / perimeter on every side.
        distance = (w * h) * settings.unclip_ratio / max(2.0 * (w + h), 1e-6)
        grown = ((cx, cy), (w + 2 * distance, h + 2 * distance), angle)
        if min(grown[1]) < settings.min_size + 2:
            continue
        quad = order_quad(cv2.boxPoints(grown))
        quad[:, 0] = np.clip(quad[:, 0] * out_w / map_w, 0, out_w - 1)
        quad[:, 1] = np.clip(quad[:, 1] * out_h / map_h, 0, out_h - 1)
        found.append((quad, float(score)))
    return found


def _region_score(probability: Any, points: Any) -> float:
    """Mean probability inside the polygon ``points`` (map pixels)."""
    np, cv2 = _numpy(), _cv2()
    height, width = probability.shape
    x0, y0 = max(0, int(points[:, 0].min())), max(0, int(points[:, 1].min()))
    x1, y1 = min(width - 1, int(math.ceil(points[:, 0].max()))), min(
        height - 1, int(math.ceil(points[:, 1].max())))
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    cv2.fillPoly(mask, [(points - [x0, y0]).astype(np.int32)], 1)
    region = probability[y0:y1 + 1, x0:x1 + 1]
    return float(region[mask > 0].mean()) if mask.any() else 0.0


def quad_box(quad: Any) -> list[float]:
    """The axis-aligned ``[x1, y1, x2, y2]`` box around a quad."""
    return [float(quad[:, 0].min()), float(quad[:, 1].min()),
            float(quad[:, 0].max()), float(quad[:, 1].max())]


# -- recognition -------------------------------------------------------------------


def crop_quad(image: Any, quad: Any) -> Any:
    """The text inside ``quad`` warped upright (HWC uint8); tall crops are
    turned 90 degrees so vertical lines read left to right."""
    np, cv2 = _numpy(), _cv2()
    quad = np.asarray(quad, dtype=np.float32)
    width = int(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[3] - quad[2])))
    height = int(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2])))
    width, height = max(width, 1), max(height, 1)
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(quad, target)
    crop = cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE,
                               flags=cv2.INTER_CUBIC)
    if height / width >= 1.5:
        crop = np.rot90(crop)
    return np.ascontiguousarray(crop)


def recognition_batch(crops: Sequence[Any], settings: RecognitionSettings) -> Any:
    """Line crops (HWC uint8 RGB) as one padded (N, 3, height, W) float32 batch."""
    np, cv2 = _numpy(), _cv2()
    widths = [
        max(1, min(settings.max_width,
                   int(math.ceil(settings.height * c.shape[1] / max(c.shape[0], 1)))))
        for c in crops
    ]
    batch_width = max([settings.min_width, *widths])
    batch = np.zeros((len(crops), 3, settings.height, batch_width), dtype=np.float32)
    mean = np.asarray(settings.mean, np.float32)
    std = np.asarray(settings.std, np.float32)
    for index, (crop, width) in enumerate(zip(crops, widths)):
        line = cv2.resize(crop, (width, settings.height), interpolation=cv2.INTER_LINEAR)
        if settings.channel_order == "bgr":
            line = line[:, :, ::-1]
        pixels = (line.astype(np.float32) / 255.0 - mean) / std
        batch[index, :, :, :width] = pixels.transpose(2, 0, 1)
    return batch


def ctc_greedy(probabilities: Any, charset: Sequence[str], blank: int = 0) -> tuple[str, float]:
    """Best-path CTC decoding of a (T, C) probability matrix.

    Returns the text and its confidence (mean probability of the kept
    symbols; 0 for an empty line).
    """
    np = _numpy()
    probabilities = np.asarray(probabilities)
    indices = probabilities.argmax(axis=-1)
    best = probabilities.max(axis=-1)
    text, scores, previous = [], [], -1
    for step, index in enumerate(indices.tolist()):
        if index != previous and index != blank and 0 <= index < len(charset):
            text.append(charset[index])
            scores.append(float(best[step]))
        previous = index
    return "".join(text), (float(np.mean(scores)) if scores else 0.0)


def softmax(values: Any, axis: int = -1) -> Any:
    np = _numpy()
    shifted = values - values.max(axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=axis, keepdims=True)


# -- ONNX pipeline -----------------------------------------------------------------


def read_onnx_metadata(path: str | Path) -> dict[str, Any]:
    """``lofop.*`` metadata of an ONNX file, JSON-decoded (``{}`` if none).

    Reads only the model header through ``onnx`` (no session, no torch).
    """
    try:
        import onnx
    except ModuleNotFoundError:
        return {}
    try:
        proto = onnx.load(str(path), load_external_data=False)
    except Exception:  # not an ONNX file; the caller reports it
        return {}
    metadata: dict[str, Any] = {}
    for entry in proto.metadata_props:
        if entry.key.startswith("lofop."):
            try:
                metadata[entry.key[len("lofop."):]] = json.loads(entry.value)
            except ValueError:
                continue
    return metadata


def _session(path: Path, providers: Sequence[str] | None) -> Any:
    try:
        import onnxruntime
    except ImportError as exc:
        raise LofopError("onnxruntime is required to run OCR models: pip install onnxruntime") \
            from exc
    kwargs: dict[str, Any] = {}
    if providers is not None:
        kwargs["providers"] = list(providers)
    try:
        return onnxruntime.InferenceSession(str(path), **kwargs)
    except Exception as exc:
        raise LofopError(f"Cannot load ONNX model: {exc}", context={"path": str(path)}) from exc


class OCREngine:
    """The two OCR stages around any detector / recognizer implementation.

    Subclasses provide :meth:`detect_map` and :meth:`recognize` (ONNX
    Runtime, PyTorch, ...) and the settings; everything else -- resizing,
    box extraction, cropping, batching and decoding -- is shared, so every
    OCR family reads text the same way.
    """

    detection: DetectionSettings
    recognition: RecognitionSettings
    text_score: float = 0.5

    def detect_map(self, tensor: Any) -> Any:
        """(H, W) text probability map for a (1, 3, H, W) float32 input."""
        raise NotImplementedError

    def recognize(self, batch: Any) -> Any:
        """(N, T, C) class probabilities (or logits) for an (N, 3, h, W) batch."""
        raise NotImplementedError

    def __call__(self, image: Any, *, text_score: float | None = None) -> dict[str, Any]:
        """Read ``image``; returns boxes, quads, scores, texts and stage timings."""
        start = time.perf_counter()
        pixels = as_array(image)
        tensor, _ = detection_input(pixels, self.detection)
        prepared = time.perf_counter()
        quads = db_boxes(self.detect_map(tensor), self.detection, image_shape=pixels.shape[:2])
        detected = time.perf_counter()
        texts, scores = self.read_lines([crop_quad(pixels, q) for q, _ in quads])
        done = time.perf_counter()
        cut = self.text_score if text_score is None else float(text_score)
        keep = [i for i, score in enumerate(scores) if texts[i] and score >= cut]
        keep.sort(key=lambda i: (float(quads[i][0][:, 1].min()), float(quads[i][0][:, 0].min())))
        return {
            "quads": [quads[i][0] for i in keep],
            "boxes": [quad_box(quads[i][0]) for i in keep],
            "scores": [scores[i] for i in keep],
            "detection_scores": [quads[i][1] for i in keep],
            "texts": [texts[i] for i in keep],
            "image": pixels,
            "speed": {"preprocess_ms": (prepared - start) * 1e3,
                      "inference_ms": (detected - prepared) * 1e3,
                      "postprocess_ms": (done - detected) * 1e3},
        }

    def read_lines(self, crops: Sequence[Any]) -> tuple[list[str], list[float]]:
        """Recognize line crops (HWC uint8 RGB); returns texts and confidences."""
        np = _numpy()
        settings = self.recognition
        texts: list[str] = [""] * len(crops)
        scores: list[float] = [0.0] * len(crops)
        order = sorted(range(len(crops)),
                       key=lambda i: crops[i].shape[1] / max(crops[i].shape[0], 1))
        step = max(1, settings.batch_size)
        for start in range(0, len(order), step):
            chunk = order[start:start + step]
            output = np.asarray(self.recognize(recognition_batch([crops[i] for i in chunk],
                                                                 settings)))
            if settings.output == "logits":
                output = softmax(output)
            for row, index in enumerate(chunk):
                texts[index], scores[index] = ctc_greedy(output[row], settings.charset,
                                                         settings.blank)
        return texts, scores


class OCRPipeline(OCREngine):
    """Detector + recognizer ONNX graphs run as one OCR model.

    Args:
        detector: The detector ``.onnx`` (its metadata names the recognizer).
        recognizer: The recognizer ``.onnx``; default: from the metadata,
            next to the detector.
        detection, recognition: Settings overriding the stored ones.
        text_score: Lines read with lower confidence are dropped.
        providers: ONNX Runtime execution providers.
        metadata: Use this instead of the detector's ``lofop.*`` metadata.
    """

    def __init__(
        self,
        detector: str | Path,
        recognizer: str | Path | None = None,
        *,
        detection: DetectionSettings | None = None,
        recognition: RecognitionSettings | None = None,
        text_score: float | None = None,
        providers: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.detector_path = Path(detector)
        if not self.detector_path.is_file():
            raise LofopError("OCR model not found", context={"path": str(detector)})
        self.metadata = read_onnx_metadata(self.detector_path) if metadata is None else metadata
        ocr = dict(self.metadata.get("ocr") or {})
        rec_meta = dict(ocr.get("recognition") or {})
        if recognizer is None:
            name = rec_meta.get("file")
            if not name:
                raise LofopError("This ONNX file is not a LOFOP OCR model (no recognizer)",
                                 context={"path": str(detector)})
            if re.search(r"[\\/:]", str(name)) or name == "..":
                raise LofopError("The OCR model names a recognizer outside its own folder",
                                 context={"path": str(detector), "file": name})
            recognizer = self.detector_path.parent / str(name)
        self.recognizer_path = Path(recognizer)
        if not self.recognizer_path.is_file():
            raise LofopError("The OCR recognizer file is missing; keep it next to the "
                             "detector", context={"expected": str(self.recognizer_path)})
        self.detection = detection or DetectionSettings.from_dict(dict(ocr.get("detection") or {}))
        self.recognition = recognition or RecognitionSettings.from_dict(rec_meta)
        if not self.recognition.charset:
            raise LofopError("The OCR model records no charset", context={"path": str(detector)})
        self.text_score = float(ocr.get("text_score", 0.5) if text_score is None else text_score)
        self._det = _session(self.detector_path, providers)
        self._rec = _session(self.recognizer_path, providers)
        self.providers = list(self._det.get_providers())

    def detect_map(self, tensor: Any) -> Any:
        np = _numpy()
        output = np.asarray(self._det.run(None, {self._det.get_inputs()[0].name: tensor})[0])
        return output.reshape(output.shape[-2], output.shape[-1])

    def recognize(self, batch: Any) -> Any:
        return self._rec.run(None, {self._rec.get_inputs()[0].name: batch})[0]
