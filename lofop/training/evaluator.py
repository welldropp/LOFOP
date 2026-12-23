"""Detection evaluation: COCO-protocol mAP, precision, and recall.

Original implementation of the standard protocol: per class, detections are
matched greedily (score-descending) to unmatched ground truths at a given IoU
threshold; AP is the 101-point interpolated area under the precision/recall
curve; mAP@50:95 averages AP over IoU thresholds 0.50 to 0.95 in 0.05 steps.
Precision/recall are micro-averaged at IoU 0.5 over detections above a
confidence threshold. These are the numbers the LOFOP benchmark table
reports (mAP@50, mAP@50:95, Precision, Recall).

COCO crowd regions are ignored as COCO defines it: a detection that matches
no object but lies inside a crowd region of its class -- the share of the
detection's own area inside it reaches the IoU threshold -- counts neither as
correct nor as wrong, and the region itself is no missed object.

Segmentation models are also scored on their masks: ``mask_map50`` and
``mask_map50_95`` follow the same rules with the IoU of the masks in place of
the boxes. Precision, recall, F1 and the confusion matrix stay those of the
boxes.

The matching runs on the whole dataset at once (:mod:`lofop.training.matching`).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from lofop.core.exceptions import LofopError
from lofop.training.matching import (
    IGNORED,
    IOU_THRESHOLDS,
    MATCHED,
    UNMATCHED,
    Matcher,
    average_precision,
    table_measure,
)

if TYPE_CHECKING:
    import numpy as np

#: Score threshold used while *evaluating* a model. mAP integrates precision
#: over the whole confidence range, so it needs low-confidence detections that
#: the 0.25 inference default would hide. 0.05 is the cut LOFOP evaluated with
#: before 1.3.0 (the old dense default), so reported mAP is unchanged.
EVAL_SCORE_THRESHOLD = 0.05


#: The evaluation protocols ``evaluate(protocol=...)`` knows.
PROTOCOLS = ("lofop", "coco")


def score_floor(protocol: str) -> float:
    """The lowest score a protocol counts: 0.05 (LOFOP) or 0.001 (COCO)."""
    if protocol not in PROTOCOLS:
        raise LofopError("Unknown evaluation protocol",
                         context={"protocol": protocol, "known": list(PROTOCOLS)})
    if protocol == "lofop":
        return EVAL_SCORE_THRESHOLD
    from lofop.training.coco import COCO_SCORE_THRESHOLD

    return COCO_SCORE_THRESHOLD


@contextmanager
def evaluation_threshold(model: Any, ceiling: float = EVAL_SCORE_THRESHOLD) -> Iterator[None]:
    """Lower ``model.score_threshold`` to at most ``ceiling`` for evaluation.

    A model whose threshold is already lower keeps it. The original value is
    restored afterwards, also when evaluation raises.
    """
    original = getattr(model, "score_threshold", None)
    if original is None:
        yield
        return
    model.score_threshold = min(float(original), float(ceiling))
    try:
        yield
    finally:
        model.score_threshold = original


@dataclass(frozen=True)
class DetectionMetrics:
    """Evaluation summary over a dataset.

    Attributes:
        map50: mAP at IoU 0.50.
        map50_95: mAP averaged over IoU 0.50:0.95.
        precision: Micro precision at IoU 0.5 above the confidence threshold.
        recall: Micro recall at IoU 0.5 above the confidence threshold.
        f1: Micro F1 (harmonic mean of ``precision`` and ``recall``).
        per_class_ap50: AP@50 for each class index that has ground truth.
        per_class_precision: Precision per class at IoU 0.5.
        per_class_recall: Recall per class at IoU 0.5.
        confusion_classes: Class indices labelling the confusion matrix axes;
            a trailing ``-1`` denotes the background (missed / spurious) row
            and column.
        confusion_matrix: ``(N+1) x (N+1)`` integer matrix where entry
            ``[i][j]`` counts ground truths of ``confusion_classes[i]``
            predicted as ``confusion_classes[j]``. The last row is false
            positives (predicted, no matching GT); the last column is false
            negatives (GT missed).
        map75: mAP at IoU 0.75 (``None`` when it was not computed).
        map_small: mAP of the objects under 32x32 pixels of area. The three
            size metrics exist only under the COCO protocol, and only for
            sizes the dataset has objects of.
        map_medium: mAP of the objects from 32x32 to 96x96 pixels.
        map_large: mAP of the objects over 96x96 pixels.
        protocol: ``"lofop"`` (scores from 0.05, all detections) or
            ``"coco"`` (scores from 0.001, the best 100 per image).
        evaluator: What computed the mAP: ``"lofop"``, or ``"pycocotools"``
            with its version.
    """

    map50: float
    map50_95: float
    precision: float
    recall: float
    per_class_ap50: dict[int, float]
    f1: float = 0.0
    per_class_precision: dict[int, float] = field(default_factory=dict)
    per_class_recall: dict[int, float] = field(default_factory=dict)
    confusion_classes: list[int] = field(default_factory=list)
    confusion_matrix: list[list[int]] = field(default_factory=list)
    map75: float | None = None
    map_small: float | None = None
    map_medium: float | None = None
    map_large: float | None = None
    #: The same scores for instance masks; ``None`` when the model predicts no
    #: masks or the dataset has none to compare with.
    mask_map50: float | None = None
    mask_map50_95: float | None = None
    mask_map75: float | None = None
    mask_map_small: float | None = None
    mask_map_medium: float | None = None
    mask_map_large: float | None = None
    per_class_mask_ap50: dict[int, float] = field(default_factory=dict)
    protocol: str = "lofop"
    evaluator: str = "lofop"

    def summary(self) -> str:
        """The metrics on one line."""
        parts = []
        for prefix, title in (("", ""), ("mask_", "mask ")):
            if getattr(self, f"{prefix}map50_95") is None:
                continue
            names = [("mAP50-95", "map50_95"), ("mAP50", "map50")]
            if self.protocol == "coco":
                names += [("mAP75", "map75"), ("small", "map_small"), ("medium", "map_medium"),
                          ("large", "map_large")]
            values = [(label, getattr(self, prefix + name)) for label, name in names]
            parts += [f"{title if label.startswith('mAP') else ''}{label} "
                      f"{'-' if value is None else format(value, '.4f')}"
                      for label, value in values]
        parts += [f"P {self.precision:.3f}", f"R {self.recall:.3f}"]
        if self.protocol == "coco":
            parts.append(f"({self.protocol} protocol, {self.evaluator})")
        return "  ".join(parts)


def evaluate_detections(
    predictions: list[dict[str, Tensor]],
    targets: list[dict[str, Tensor]],
    *,
    confidence_threshold: float = 0.25,
) -> DetectionMetrics:
    """Compute detection metrics for one dataset pass.

    Args:
        predictions: Per image: ``{"boxes": (K,4), "scores": (K,),
            "labels": (K,)}``, plus ``"mask_iou"`` for mask AP, which
            :func:`with_mask_iou` adds.
        targets: Per image: ``{"boxes": (M,4), "labels": (M,)}``, plus
            ``"crowd_boxes"`` (C,4) and ``"crowd_labels"`` (C,) for an image
            with COCO crowd regions, which are ignored (see the module docs).
        confidence_threshold: Score cut used for the precision/recall
            numbers (not for AP, which sweeps all scores).
    """
    import numpy as np

    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have equal length")
    found = _Items.of(predictions, scores=True)
    objects, crowds = _Items.of(targets), _Items.of(targets, "crowd_")
    stride = max(int(items.labels.max(initial=0)) for items in (found, objects, crowds)) + 1

    def matcher_by(measure: Any = None) -> Matcher:
        return Matcher(
            found.boxes.astype(np.float64), found.scores, found.images * stride + found.labels,
            np.concatenate([objects.boxes, crowds.boxes]).astype(np.float64),
            np.concatenate([objects.images * stride + objects.labels,
                            crowds.images * stride + crowds.labels]),
            np.arange(len(objects.labels) + len(crowds.labels)) >= len(objects.labels),
            measure=measure,
        )

    matcher = matcher_by()
    aps, state = _class_aps(matcher, found, objects)
    confident = found.scores >= confidence_threshold
    tp = int((confident & (state == MATCHED)).sum())
    fp = int((confident & (state == UNMATCHED)).sum())
    masks: dict[str, Any] = {}
    if predictions and all("mask_iou" in prediction for prediction in predictions):
        by_mask, _ = _class_aps(matcher_by(table_measure(
            [prediction["mask_iou"] for prediction in predictions], found.images,
            np.concatenate([objects.images, crowds.images]),
        )), found, objects)
        masks = {"mask_map50": _mean(by_mask[0]) or 0.0, "mask_map50_95": _overall(by_mask),
                 "mask_map75": _mean(by_mask[5]), "per_class_mask_ap50": by_mask[0]}

    num_gt = len(objects.labels)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / num_gt if num_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    per_class_precision, per_class_recall, confusion_classes, confusion_matrix = (
        _confusion_and_per_class(found, objects, confident, matcher.inside_crowd(0.5), 0.5)
    )
    return DetectionMetrics(
        map50=_mean(aps[0]) or 0.0,
        map50_95=_overall(aps),
        precision=precision,
        recall=recall,
        per_class_ap50=aps[0],
        f1=f1,
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall,
        confusion_classes=confusion_classes,
        confusion_matrix=confusion_matrix,
        map75=_mean(aps[5]),
        **masks,
    )


def with_mask_iou(prediction: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    """A prediction for :func:`evaluate_detections`, its masks compared with the target's.

    The masks themselves are dropped: those of a whole dataset would not fit
    in memory.

    Args:
        prediction: One image's result. ``"masks"``, if it has them, is a
            (K, H, W) boolean tensor or array.
        target: The image's target. ``"masks"`` and ``"crowd_masks"`` hold the
            objects' and the crowd regions' run-length masks of the same size
            (:func:`lofop.data.masks.outline_rle`), as
            ``DetectionTorchDataset(evaluation_masks=True)`` makes them.
            Without them the masks go unscored.
    """
    import numpy as np

    from lofop.data.masks import encode_masks, rle_iou

    kept = {key: value for key, value in prediction.items() if key != "masks"}
    masks, objects = prediction.get("masks"), target.get("masks")
    if masks is not None and isinstance(objects, list):
        crowds = target.get("crowd_masks") or []
        kept["mask_iou"] = rle_iou(encode_masks(masks), objects + crowds,
                                   np.arange(len(objects) + len(crowds)) >= len(objects))
    return kept


def _class_aps(matcher: Matcher, found: _Items,
               objects: _Items) -> tuple[list[dict[int, float]], np.ndarray]:
    """The AP of each class at each IoU threshold, and the match states at IoU 0.5."""
    import numpy as np

    classes, totals = np.unique(objects.labels, return_counts=True)
    # Per class, all images together, by falling score; equal scores keep their order.
    order = np.lexsort((-found.scores, found.labels))
    first = np.searchsorted(found.labels[order], classes, side="left")
    last = np.searchsorted(found.labels[order], classes, side="right")
    aps: list[dict[int, float]] = []
    for threshold in IOU_THRESHOLDS:
        state = matcher.match(threshold)[0]
        if not aps:
            at_half = state
        ranked = state[order]
        by_class = {}
        for c, start, stop, total in zip(classes.tolist(), first, last, totals.tolist()):
            of_class = ranked[start:stop]
            by_class[c] = average_precision(of_class[of_class != IGNORED] == MATCHED, total)
        aps.append(by_class)
    return aps, at_half


def _overall(aps: list[dict[int, float]]) -> float:
    every = [ap for by_class in aps for ap in by_class.values()]
    return sum(every) / len(every) if every else 0.0


def _mean(by_class: dict[int, float]) -> float | None:
    return sum(by_class.values()) / len(by_class) if by_class else None


@dataclass
class _Items:
    """The boxes of all images in one array each; ``images`` numbers the images."""

    images: np.ndarray
    boxes: np.ndarray
    labels: np.ndarray
    scores: np.ndarray

    @classmethod
    def of(cls, per_image: list[dict[str, Tensor]], prefix: str = "", *,
           scores: bool = False) -> _Items:
        import numpy as np

        def joined(name: str, empty: Tensor) -> np.ndarray:
            parts = [item[name] for item in per_image if len(item.get(name, ()))]
            return (torch.cat(parts) if parts else empty).detach().cpu().numpy()

        labels = joined(f"{prefix}labels", torch.zeros(0, dtype=torch.long))
        counts = [len(item.get(f"{prefix}labels", ())) for item in per_image]
        return cls(
            np.repeat(np.arange(len(per_image)), counts),
            joined(f"{prefix}boxes", torch.zeros((0, 4))), labels.astype(np.int64),
            joined("scores", torch.zeros(0)) if scores else np.zeros(len(labels)),
        )


def _crowd_share(boxes: Tensor, crowd_boxes: Tensor | None) -> list[float]:
    """COCO's crowd IoU: the largest share of each box's own area inside one crowd region."""
    if crowd_boxes is None or not len(crowd_boxes) or not len(boxes):
        return [0.0] * len(boxes)
    boxes, crowds = boxes.double(), crowd_boxes.double()
    low = torch.maximum(boxes[:, None, :2], crowds[None, :, :2])
    high = torch.minimum(boxes[:, None, 2:], crowds[None, :, 2:])
    inside = (high - low).clamp(min=0).prod(dim=-1)
    area = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(dim=-1)
    return (inside / area[:, None].clamp(min=1e-12)).amax(dim=1).tolist()


def _confusion_and_per_class(
    found: _Items, objects: _Items, confident: np.ndarray, in_crowd: np.ndarray,
    iou_threshold: float,
) -> tuple[dict[int, float], dict[int, float], list[int], list[list[int]]]:
    """Cross-class confusion matrix and per-class precision/recall.

    Confident detections are matched greedily (score-descending) to ground
    truths by IoU, ignoring class, so a detection that overlaps a ground truth
    of a different class is recorded as a misclassification rather than as an
    independent false positive plus false negative. Unmatched detections land
    in the background row; unmatched ground truths in the background column.
    Unmatched detections inside a crowd region of their class are left out.
    """
    import numpy as np

    classes = np.union1d(objects.labels, found.labels)
    background = len(classes)
    matcher = Matcher(found.boxes[confident], found.scores[confident], found.images[confident],
                      objects.boxes, objects.images, min_iou=iou_threshold)
    _, taken = matcher.match(iou_threshold)
    predicted = np.searchsorted(classes, found.labels[confident])
    actual = np.searchsorted(classes, objects.labels)
    hit = taken >= 0
    spurious = ~hit & ~in_crowd[confident]
    missed = np.ones(len(actual), dtype=bool)
    missed[taken[hit]] = False
    table = np.zeros((background + 1, background + 1), dtype=np.int64)
    np.add.at(table, (actual[taken[hit]], predicted[hit]), 1)
    np.add.at(table[background], predicted[spurious], 1)
    np.add.at(table[:, background], actual[missed], 1)
    matrix = table.tolist()
    per_class_precision: dict[int, float] = {}
    per_class_recall: dict[int, float] = {}
    for i, class_index in enumerate(classes.tolist()):
        hits = matrix[i][i]
        found_count, true_count = int(table[:, i].sum()), int(table[i].sum())
        per_class_precision[class_index] = hits / found_count if found_count else 0.0
        per_class_recall[class_index] = hits / true_count if true_count else 0.0
    return per_class_precision, per_class_recall, classes.tolist() + [-1], matrix
