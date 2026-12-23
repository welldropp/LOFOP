"""OCR evaluation: text-box mAP plus recognition and end-to-end scores.

:func:`evaluate_ocr` runs any :class:`lofop.ocr.OCRModel` over a dataset
whose boxes carry ``attributes["text"]`` and returns :class:`OCRMetrics`:

* **Detection** -- ``map50`` / ``map50_95`` (and precision / recall) of the
  text boxes, from the same COCO-protocol evaluator as every LOFOP
  detector, so OCR rows sit in the same benchmark table.
* **Recognition** -- the model reads every ground-truth line crop:
  ``word_accuracy`` is the share read exactly; ``char_error_rate`` is the
  total edit distance over the total ground-truth characters.
* **End to end** -- each read line is matched to an unmatched true line it
  overlaps by ``iou`` or more; it is correct when the texts are equal.
  ``e2e_precision`` / ``e2e_recall`` / ``e2e_f1`` count correct lines.

Text ``"###"`` marks unreadable regions: they are skipped everywhere.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from lofop.core.logging import get_logger
from lofop.training.evaluator import DetectionMetrics, _crowd_share, evaluate_detections

if TYPE_CHECKING:  # pragma: no cover
    from lofop.data import Dataset

__all__ = ["OCRMetrics", "edit_distance", "evaluate_ocr", "ocr_samples"]

logger = get_logger(__name__)
IGNORE_TEXT = "###"


@dataclass(frozen=True)
class OCRMetrics(DetectionMetrics):
    """:class:`DetectionMetrics` of the text boxes, plus OCR scores.

    Attributes:
        word_accuracy: Share of ground-truth line crops read exactly.
        char_error_rate: Edit distance over ground-truth characters.
        e2e_precision: Correct read lines over all read lines.
        e2e_recall: Correct read lines over all true lines.
        e2e_f1: Harmonic mean of the two.
        lines: Ground-truth lines scored.
    """

    word_accuracy: float = 0.0
    char_error_rate: float = 0.0
    e2e_precision: float = 0.0
    e2e_recall: float = 0.0
    e2e_f1: float = 0.0
    lines: int = 0


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance between ``a`` and ``b``."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def ocr_samples(dataset: Dataset) -> list[tuple[Any, list[list[float]], list[Any], list[str]]]:
    """Per image: path, boxes, polygons (or ``None``) and texts of readable lines."""
    items = []
    for sample in dataset.samples:
        boxes, polygons, texts = [], [], []
        for annotation in sample.annotations:
            text = annotation.attributes.get("text")
            if annotation.is_crowd or not isinstance(text, str) or not text or (
                    text == IGNORE_TEXT):
                continue
            x1, y1, x2, y2 = (float(v) for v in annotation.bbox)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            boxes.append([x1, y1, x2, y2])
            polygon = None
            if annotation.segmentation and len(annotation.segmentation[0]) >= 8:
                polygon = annotation.segmentation[0]
            polygons.append(polygon)
            texts.append(text)
        items.append((dataset.image_path(sample), boxes, polygons, texts))
    return items


def line_crop(image: Any, box: list[float], polygon: Any) -> Any:
    """The upright crop of one line (HWC uint8): its polygon's minimum
    rectangle when it has one, else its box."""
    import numpy as np

    from lofop.runtime.ocr import crop_quad, order_quad

    if polygon is not None:
        import cv2

        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        quad = order_quad(cv2.boxPoints(cv2.minAreaRect(points)))
    else:
        x1, y1, x2, y2 = box
        quad = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    return crop_quad(image, quad)


def _iou(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_ocr(model: Any, dataset: Dataset, *, text_score: float = 0.5, iou: float = 0.5,
                 verbose: bool = True) -> OCRMetrics:
    """Score ``model`` on ``dataset``; see the module docs."""
    import torch

    from lofop.runtime.ocr import as_array

    start = time.perf_counter()
    predictions, targets = [], []
    read_correct = read_total = 0
    edits = characters = 0
    e2e_correct = e2e_predicted = e2e_true = 0
    for sample, (path, boxes, polygons, texts) in zip(dataset.samples, ocr_samples(dataset)):
        image = as_array(str(path))
        found = model.read(image, 0.0)
        predictions.append({
            "boxes": torch.tensor(found["boxes"], dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor(found["scores"], dtype=torch.float32),
            "labels": torch.zeros(len(found["boxes"]), dtype=torch.long),
        })
        crowds = torch.tensor([a.bbox for a in sample.annotations if a.is_crowd],
                              dtype=torch.float32).reshape(-1, 4)
        targets.append({"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                        "labels": torch.zeros(len(boxes), dtype=torch.long),
                        "crowd_boxes": crowds,
                        "crowd_labels": torch.zeros(len(crowds), dtype=torch.long)})
        if texts:
            crops = [line_crop(image, box, polygon) for box, polygon in zip(boxes, polygons)]
            read, _ = model.read_crops(crops)
            for truth, guess in zip(texts, read):
                read_correct += int(guess == truth)
                edits += edit_distance(guess, truth)
                characters += len(truth)
            read_total += len(texts)
        kept = [i for i, score in enumerate(found["scores"]) if score >= text_score]
        e2e_predicted += len(kept)
        e2e_true += len(texts)
        pairs = sorted(((_iou(found["boxes"][i], box), i, j) for i in kept
                        for j, box in enumerate(boxes)), reverse=True)
        used_pred: set[int] = set()
        used_true: set[int] = set()
        for overlap, i, j in pairs:
            if overlap < iou:
                break
            if i in used_pred or j in used_true:
                continue
            used_pred.add(i)
            used_true.add(j)
            e2e_correct += int(found["texts"][i] == texts[j])
        # As for the boxes: a line read inside a crowd region counts neither way.
        extra = predictions[-1]["boxes"][[i for i in kept if i not in used_pred]]
        e2e_predicted -= sum(share >= iou for share in _crowd_share(extra, crowds))
    detection = evaluate_detections(predictions, targets)
    precision = e2e_correct / e2e_predicted if e2e_predicted else 0.0
    recall = e2e_correct / e2e_true if e2e_true else 0.0
    metrics = OCRMetrics(
        **detection.__dict__,
        word_accuracy=read_correct / read_total if read_total else 0.0,
        char_error_rate=edits / characters if characters else 0.0,
        e2e_precision=precision, e2e_recall=recall,
        e2e_f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        lines=read_total,
    )
    if verbose:
        logger.info(
            "%s on %s (%d images, %d lines, %.1fs): box mAP50-95 %.4f mAP50 %.4f | word acc "
            "%.4f CER %.4f | end-to-end F1 %.4f", getattr(model, "name", "model"), dataset.name,
            len(dataset.samples), read_total, time.perf_counter() - start, metrics.map50_95,
            metrics.map50, metrics.word_accuracy, metrics.char_error_rate, metrics.e2e_f1)
    return metrics
