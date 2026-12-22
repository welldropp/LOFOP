"""The official COCO evaluation protocol, for numbers others can compare with.

``model.evaluate(data, protocol="coco")`` scores what the COCO leaderboard
scores: detections down to a confidence of 0.001, the best 100 per image, in
the pixels of the original image, summarised as AP (IoU 0.50:0.95), AP50,
AP75 and the AP of small, medium and large objects.

pycocotools computes the numbers when it is installed
(``pip install "lofop[coco]"``); without it LOFOP's own evaluator does, by the
same rules. ``DetectionMetrics.evaluator`` says which one it was. Use
pycocotools for every number you publish; ``benchmarks/coco_eval.py`` insists
on it.
"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from lofop.core.exceptions import DependencyError, LofopError
from lofop.core.logging import get_logger
from lofop.data.dataset import Dataset
from lofop.training.evaluator import DetectionMetrics, evaluate_detections
from lofop.training.matching import (
    IOU_THRESHOLDS,
    MATCHED,
    UNMATCHED,
    Matcher,
    average_precision,
)

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "COCO_AREAS",
    "COCO_MAX_DETECTIONS",
    "COCO_SCORE_THRESHOLD",
    "evaluate_coco",
    "pycocotools_version",
]

logger = get_logger(__name__)

#: The lowest score that counts in the COCO protocol.
COCO_SCORE_THRESHOLD = 0.001
#: The detections that count per image, best first.
COCO_MAX_DETECTIONS = 100
#: Object sizes in pixels of area, both ends included (pycocotools' ranges).
COCO_AREAS = {
    "all": (0.0, 1e10), "small": (0.0, 32.0**2), "medium": (32.0**2, 96.0**2),
    "large": (96.0**2, 1e10),
}


@dataclass
class _Boxes:
    """Flat arrays over the dataset; ``image`` numbers the samples from 0."""

    image: np.ndarray
    label: np.ndarray
    box: np.ndarray  # (N, 4) xyxy, float64
    area: np.ndarray
    score: np.ndarray
    crowd: np.ndarray


def pycocotools_version() -> str | None:
    """The installed pycocotools version, or ``None`` without it."""
    try:
        import pycocotools.cocoeval  # noqa: F401
    except ImportError:
        return None
    from importlib.metadata import PackageNotFoundError, version

    for name in ("pycocotools", "pycocotools-windows"):
        with contextlib.suppress(PackageNotFoundError):
            return version(name)
    return "unknown version"


def evaluate_coco(
    predictions: list[dict[str, Any]], dataset: Dataset, *, evaluator: str | None = None,
    confidence_threshold: float = 0.25,
) -> DetectionMetrics:
    """Score detections on ``dataset`` by the COCO protocol.

    Args:
        predictions: One dict per sample of ``dataset``, in order: ``boxes``
            (K, 4) xyxy in original image pixels, ``scores`` (K,) and
            ``labels`` (K,), the class's position in ``dataset.categories``.
            The best :data:`COCO_MAX_DETECTIONS` of an image count.
        dataset: The dataset, with its crowd regions and object areas.
        evaluator: ``"pycocotools"`` or ``"lofop"``; default: pycocotools
            when it is installed.
        confidence_threshold: Score cut of precision, recall, F1 and the
            confusion matrix, which the COCO protocol does not define.

    Returns:
        :class:`~lofop.training.DetectionMetrics` with ``map75`` and
        ``map_small`` / ``map_medium`` / ``map_large`` filled in (``None``
        for a size the dataset has no object of).
    """
    if len(predictions) != len(dataset.samples):
        raise ValueError("predictions must have one entry per sample of the dataset")
    version = pycocotools_version()
    if evaluator is None:
        evaluator = "pycocotools" if version else "lofop"
    engines: dict[str, Callable] = {"pycocotools": _by_pycocotools, "lofop": _by_lofop}
    if evaluator not in engines:
        raise LofopError("Unknown evaluator",
                         context={"evaluator": evaluator, "known": sorted(engines)})
    if evaluator == "pycocotools" and version is None:
        raise DependencyError('pycocotools is not installed: pip install "lofop[coco]"')
    objects, found = _objects(dataset), _detections(predictions)
    summary, per_class_ap50 = engines[evaluator](found, objects, dataset)
    base = _at_confidence(found, objects, len(dataset.samples), confidence_threshold)
    return replace(
        base, map50=summary["ap50"] or 0.0, map50_95=summary["all"] or 0.0,
        map75=summary["ap75"], map_small=summary["small"], map_medium=summary["medium"],
        map_large=summary["large"], per_class_ap50=per_class_ap50, protocol="coco",
        evaluator=f"pycocotools {version}" if evaluator == "pycocotools" else "lofop",
    )


# -- flat arrays ---------------------------------------------------------------------


def _objects(dataset: Dataset) -> _Boxes:
    import numpy as np

    index = dataset.category_index()
    rows = [(number, index[a.category_id], *a.bbox, a.object_area, a.is_crowd)
            for number, sample in enumerate(dataset.samples) for a in sample.annotations]
    table = np.array(rows, dtype=np.float64).reshape(-1, 8)
    return _Boxes(table[:, 0].astype(np.int64), table[:, 1].astype(np.int64), table[:, 2:6],
                  table[:, 6], np.zeros(len(table)), table[:, 7] > 0)


def _detections(predictions: list[dict[str, Any]]) -> _Boxes:
    import numpy as np

    images, labels, boxes, scores = [], [], [], []
    for number, item in enumerate(predictions):
        score = np.asarray(item["scores"], dtype=np.float64).reshape(-1)
        best = np.argsort(-score, kind="stable")[:COCO_MAX_DETECTIONS]
        images.append(np.full(len(best), number, dtype=np.int64))
        scores.append(score[best])
        labels.append(np.asarray(item["labels"], dtype=np.int64).reshape(-1)[best])
        boxes.append(np.asarray(item["boxes"], dtype=np.float64).reshape(-1, 4)[best])
    if not images:
        images, labels, boxes, scores = ([np.zeros(0, np.int64)], [np.zeros(0, np.int64)],
                                         [np.zeros((0, 4))], [np.zeros(0)])
    box = np.concatenate(boxes)
    area = (box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1])
    image = np.concatenate(images)
    return _Boxes(image, np.concatenate(labels), box, area, np.concatenate(scores),
                  np.zeros(len(image), dtype=bool))


# -- the two evaluators ----------------------------------------------------------------


def _by_lofop(found: _Boxes, objects: _Boxes, dataset: Dataset):
    import numpy as np

    classes = max(len(dataset.categories), 1)
    matcher = Matcher(found.box, found.score, found.image * classes + found.label,
                      objects.box, objects.image * classes + objects.label, objects.crowd)
    # Per class, all images together, by falling score; ties keep the image order.
    order = np.lexsort((found.image, -found.score, found.label))
    first = np.searchsorted(found.label[order], np.arange(classes + 1))
    present = np.unique(objects.label[~objects.crowd])
    precision: dict[str, np.ndarray] = {}
    for name, (low, high) in COCO_AREAS.items():
        ignored = objects.crowd | (objects.area < low) | (objects.area > high)
        outside = ((found.area < low) | (found.area > high))[order]
        totals = np.bincount(objects.label[~ignored], minlength=classes)
        measured = [c for c in present if totals[c]]
        table = np.zeros((len(IOU_THRESHOLDS), len(measured)))
        for row, threshold in enumerate(IOU_THRESHOLDS):
            state = matcher.match(threshold, ignored)[0][order]
            counted = (state == MATCHED) | ((state == UNMATCHED) & ~outside)
            for column, c in enumerate(measured):
                part = slice(first[c], first[c + 1])
                right = state[part][counted[part]] == MATCHED
                table[row, column] = average_precision(right, int(totals[c]))
        precision[name] = table
        if name == "all":
            per_class = {int(c): float(ap) for c, ap in zip(measured, table[0])}

    def mean(table: np.ndarray) -> float | None:
        return float(table.mean()) if table.size else None

    summary = {name: mean(table) for name, table in precision.items()}
    summary["ap50"], summary["ap75"] = mean(precision["all"][0]), mean(precision["all"][5])
    return summary, per_class


def _by_pycocotools(found: _Boxes, objects: _Boxes, dataset: Dataset):
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images = [{"id": number + 1} for number in range(len(dataset.samples))]
    categories = [{"id": i + 1, "name": c.name} for i, c in enumerate(dataset.categories)]

    def record(items: _Boxes) -> Any:
        x1, y1, x2, y2 = items.box.T
        annotations = [
            {"id": i + 1, "image_id": image + 1, "category_id": label + 1, "bbox": box,
             "area": area, "iscrowd": int(crowd), "score": score}
            for i, (image, label, box, area, crowd, score) in enumerate(zip(
                items.image.tolist(), items.label.tolist(),
                np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist(), items.area.tolist(),
                items.crowd.tolist(), items.score.tolist()))
        ]
        coco = COCO()
        coco.dataset = {"images": images, "categories": categories, "annotations": annotations}
        coco.createIndex()
        return coco

    with contextlib.redirect_stdout(io.StringIO()):  # it prints its progress
        run = COCOeval(record(objects), record(found), "bbox")
        run.evaluate()
        run.accumulate()
        run.summarize()
    values = [None if value < 0 else float(value) for value in run.stats[:6]]
    summary = dict(zip(("all", "ap50", "ap75", "small", "medium", "large"), values))
    at_50 = run.eval["precision"][0, :, :, 0, -1]  # recall points x classes
    return summary, {
        c: float(at_50[:, c].mean()) for c in range(at_50.shape[1]) if at_50[0, c] > -1
    }


def _at_confidence(found: _Boxes, objects: _Boxes, images: int,
                   threshold: float) -> DetectionMetrics:
    """Precision, recall, F1 and the confusion matrix, as LOFOP's own protocol has them."""
    import numpy as np
    import torch

    def split(items: _Boxes, keep: np.ndarray) -> list[np.ndarray]:
        kept = np.flatnonzero(keep)
        return np.split(kept, np.searchsorted(items.image[kept], np.arange(1, images)))

    def rows(items: _Boxes, index: np.ndarray) -> dict[str, Any]:
        return {"boxes": torch.from_numpy(items.box[index]),
                "labels": torch.from_numpy(items.label[index]),
                "scores": torch.from_numpy(items.score[index])}

    predictions = [rows(found, index) for index in split(found, found.score >= threshold)]
    targets = []
    for single, crowd in zip(split(objects, ~objects.crowd), split(objects, objects.crowd)):
        target, regions = rows(objects, single), rows(objects, crowd)
        targets.append({"boxes": target["boxes"], "labels": target["labels"],
                        "crowd_boxes": regions["boxes"], "crowd_labels": regions["labels"]})
    return evaluate_detections(predictions, targets, confidence_threshold=threshold)
