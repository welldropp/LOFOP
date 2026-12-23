"""Vectorised matching of detections to objects, the core of the evaluators.

COCO's rule, per image and class: detections take objects in the order of
their score, each the free object it overlaps most, if the IoU reaches the
threshold. An object that is *ignored* (a crowd region, or an object outside
the measured size range) is only taken when no other object is left for the
detection, and the detection then counts neither as correct nor as wrong. A
crowd region is never used up.

Only pairs of one image and class whose IoU reaches the lowest threshold can
match, so the work is done on that short list, for the whole dataset at once.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

#: Match states: no object, a counted object, an ignored object.
UNMATCHED, MATCHED, IGNORED = 0, 1, 2

# The exact floats pycocotools uses (its np.linspace grids): a recall of 7/10
# does not reach its 0.7000000000000001 point, so rounder values would differ.
IOU_THRESHOLDS = [0.5 + i * ((0.95 - 0.5) / 9) for i in range(9)] + [0.95]
RECALL_POINTS = [i * 0.01 for i in range(101)]

_CHUNK = 2_000_000  # pairs compared at a time, to bound the memory


class Matcher:
    """The overlaps between all detections and all objects of a dataset.

    Detections and objects can match when their ``keys`` are equal; the key
    numbers the image and, for per-class matching, the class. All arguments
    are arrays with one entry per detection or object.

    Args:
        boxes: Detected boxes, ``(N, 4)`` xyxy. IoUs are computed in the
            precision of these arrays.
        scores: Detection scores; equal scores keep their order.
        keys: Integer key of each detection.
        object_boxes: Boxes of the objects, ``(M, 4)`` xyxy.
        object_keys: Integer key of each object.
        crowd: Which objects are crowd regions (default: none).
        min_iou: The lowest IoU threshold that will be asked for.
        measure: ``(detections, objects) -> IoUs`` of index pairs, for
            overlaps other than those of the boxes, such as those of masks
            (:func:`table_measure`). The boxes are not read then.
    """

    def __init__(self, boxes, scores, keys, object_boxes, object_keys, crowd=None,
                 *, min_iou: float = 0.5, measure=None) -> None:
        import numpy as np

        self.count = len(scores)
        self.crowd = (np.zeros(len(object_keys), dtype=bool) if crowd is None
                      else np.asarray(crowd, dtype=bool))
        #: Detection indices by key, then by falling score: the greedy order.
        self.order = np.lexsort((-scores, keys))
        keys = keys[self.order]
        by_key = np.argsort(object_keys, kind="stable")
        sorted_keys = object_keys[by_key]
        first = np.searchsorted(sorted_keys, keys, side="left")
        counts = np.searchsorted(sorted_keys, keys, side="right") - first
        found = []
        ends = np.cumsum(counts)
        start = 0
        while start < self.count:
            done = ends[start - 1] if start else 0
            stop = max(int(np.searchsorted(ends, done + _CHUNK, side="right")), start + 1)
            found.append(self._overlaps(
                measure or self._of_boxes(boxes, object_boxes), by_key, np.arange(start, stop),
                first[start:stop], counts[start:stop], min_iou,
            ))
            start = stop
        rank, item, iou = (np.concatenate(part) for part in zip(*found)) if found else (
            np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0))
        # Best candidate first; of equally good ones the last, as COCO does.
        best = np.lexsort((-item, -iou, rank))
        self._rank, self._object, self._iou = rank[best], item[best], iou[best]

    def _overlaps(self, measure, by_key, ranks, first, counts, min_iou):
        """``(rank, object, iou)`` of the pairs of some detections that overlap enough."""
        import numpy as np

        rank = np.repeat(ranks, counts)
        within = np.arange(len(rank)) - np.repeat(np.cumsum(counts) - counts, counts)
        item = by_key[np.repeat(first, counts) + within]
        iou = measure(self.order[rank], item)
        keep = iou >= min_iou
        return rank[keep], item[keep], iou[keep]

    def _of_boxes(self, boxes, object_boxes):
        """The :class:`Matcher` measure of plain boxes."""
        import numpy as np

        def measure(detections, objects):
            found, truth = boxes[detections], object_boxes[objects]
            size = np.clip(np.minimum(found[:, 2:], truth[:, 2:])
                           - np.maximum(found[:, :2], truth[:, :2]), 0, None)
            inside = size[:, 0] * size[:, 1]
            area, truth_area = _areas(found), _areas(truth)
            crowd = self.crowd[objects]
            # A crowd's IoU is the share of the detection's own area inside it.
            union = np.clip(np.where(crowd, area, area + truth_area - inside),
                            np.where(crowd, 1e-12, 1e-7).astype(area.dtype), None)
            return inside / union

        return measure

    def match(self, iou_threshold: float, ignored=None) -> tuple[np.ndarray, np.ndarray]:
        """Match greedily at one IoU threshold.

        Args:
            iou_threshold: Lowest IoU of a match.
            ignored: Which objects do not count (default: the crowd regions).

        Returns:
            ``(state, object)`` per detection, in the caller's order: the match
            state (:data:`UNMATCHED`, :data:`MATCHED`, :data:`IGNORED`) and the
            index of the object it took, ``-1`` for none.
        """
        import numpy as np

        ignored = self.crowd if ignored is None else ignored
        near = self._iou >= iou_threshold
        rank, item = self._rank[near], self._object[near]
        if ignored.any():  # counted objects come before ignored ones
            order = np.argsort(rank * 2 + ignored[item], kind="stable")
            rank, item = rank[order], item[order]
        state = np.zeros(self.count, dtype=np.int8)
        taken = np.full(self.count, -1, dtype=np.int64)
        waiting = np.empty(len(ignored), dtype=np.int64)
        settled = np.zeros(self.count, dtype=bool)
        used = np.zeros(len(ignored), dtype=bool)
        while len(rank):
            # Each detection wants its first remaining candidate. It gets it
            # when no better-scored detection still waits for that object.
            leads = np.flatnonzero(np.r_[True, rank[1:] != rank[:-1]])
            wants, by = item[leads], rank[leads]
            waiting[item[::-1]] = rank[::-1]  # the best-scored one, written last
            gets = self.crowd[wants] | (waiting[wants] == by)
            wants, by = wants[gets], by[gets]
            state[by] = np.where(ignored[wants], IGNORED, MATCHED)
            taken[by] = wants
            settled[by] = True
            used[wants] = ~self.crowd[wants]
            left = ~(settled[rank] | used[item])
            rank, item = rank[left], item[left]
        result = np.empty_like(state), np.empty_like(taken)
        result[0][self.order], result[1][self.order] = state, taken
        return result


    def inside_crowd(self, share: float) -> np.ndarray:
        """Which detections have at least ``share`` of their area in one crowd region."""
        import numpy as np

        inside = np.zeros(self.count, dtype=bool)
        near = self.crowd[self._object] & (self._iou >= share)
        inside[self.order[self._rank[near]]] = True
        return inside


def table_measure(tables, images, object_images):
    """A :class:`Matcher` measure that looks the IoUs up in one table per image.

    Args:
        tables: Per image, the IoU of each of its detections (rows) with each
            of its objects (columns).
        images: The image of each detection.
        object_images: The image of each object. Within an image, rows and
            columns follow the order of these two arrays.
    """
    import numpy as np

    widths = np.array([table.shape[1] for table in tables], dtype=np.int64)
    sizes = np.array([table.size for table in tables], dtype=np.int64)
    offsets = np.cumsum(sizes) - sizes
    values = np.concatenate([np.asarray(table).ravel() for table in tables]) if tables else None
    row, column = _place_within(images), _place_within(object_images)

    def measure(detections, objects):
        image = images[detections]
        return values[offsets[image] + row[detections] * widths[image] + column[objects]]

    return measure


def _place_within(groups: np.ndarray) -> np.ndarray:
    """The position of each entry among those of its own group."""
    import numpy as np

    order = np.argsort(groups, kind="stable")
    ordered = groups[order]
    place = np.empty(len(groups), dtype=np.int64)
    place[order] = np.arange(len(groups)) - np.searchsorted(ordered, ordered)
    return place


def _areas(boxes: np.ndarray) -> np.ndarray:
    import numpy as np

    size = np.clip(boxes[:, 2:] - boxes[:, :2], 0, None)
    return size[:, 0] * size[:, 1]


def average_precision(correct: np.ndarray, objects: int) -> float:
    """COCO's 101-point interpolated AP of one class.

    Args:
        correct: Whether each counted detection is right, by falling score.
        objects: How many objects there are to find.
    """
    import numpy as np

    if not objects or not len(correct):
        return 0.0
    hits = np.cumsum(correct)
    precision = hits / np.arange(1, len(correct) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]  # the falling envelope
    at = np.searchsorted(hits / objects, RECALL_POINTS, side="left")
    # cumsum adds from left to right, so the sum has the bits of a plain loop.
    reached = precision[at[at < len(precision)]]
    return float(np.cumsum(reached)[-1]) / 101.0 if len(reached) else 0.0
