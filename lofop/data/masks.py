"""Instance masks as run lengths: what mask AP is computed from.

A mask is stored the way COCO stores it: the image is read column by column
and the lengths of its alternating runs of 0 and 1 are written down, 0 first
(``{"size": [height, width], "counts": [...]}``). A 640 x 480 mask takes a few
hundred numbers instead of 300,000 pixels, and the overlap of two masks follows
from the runs alone, exactly.

A polygon covers the pixels whose centre lies inside it. pycocotools rounds
the outline to a fifth of a pixel first, so the two can differ by a few pixels
along the edge; the COCO protocol leaves polygons to pycocotools when it is
installed (:mod:`lofop.training.coco`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from lofop.core.exceptions import DataError

if TYPE_CHECKING:
    import numpy as np

    from lofop.data.dataset import BoxAnnotation, Dataset

__all__ = [
    "decode_rle",
    "encode_masks",
    "has_outlines",
    "outline_polygons",
    "outline_rle",
    "polygons_to_rle",
    "rle_area",
    "rle_iou",
    "valid_rle",
]


def encode_masks(masks: Any) -> list[dict[str, Any]]:
    """The run lengths of ``(K, H, W)`` boolean masks, a tensor (any device) or an array."""
    import numpy as np

    count, height, width = masks.shape
    if not count:
        return []
    columns = masks.swapaxes(1, 2).reshape(count, -1)
    changes = columns[:, 1:] != columns[:, :-1]
    first = columns[:, 0]
    if hasattr(masks, "detach"):  # a tensor: find the runs where it lives
        rows, at = (part.cpu().numpy() for part in changes.nonzero(as_tuple=True))
        first = first.cpu().numpy()
    else:
        rows, at = changes.nonzero()
    cuts = np.split(at + 1, np.searchsorted(rows, np.arange(1, count)))
    return [_rle(cut, height, width, starts_on=bool(on)) for cut, on in zip(cuts, first)]


def _rle(changes: np.ndarray, height: int, width: int, *, starts_on: bool = False) -> dict:
    """A mask from the positions where its value changes."""
    import numpy as np

    edges = np.concatenate([[0] * (1 + starts_on), changes, [height * width]])
    return {"size": [height, width], "counts": np.diff(edges).astype(np.uint32)}


def decode_rle(rle: dict[str, Any]) -> np.ndarray:
    """The ``(H, W)`` boolean mask of one run-length mask."""
    import numpy as np

    height, width = rle["size"]
    counts = _counts(rle)
    values = np.arange(len(counts)) % 2 == 1
    return np.repeat(values, counts).reshape(width, height).T


def rle_area(rle: dict[str, Any]) -> int:
    """How many pixels a run-length mask covers."""
    return int(_counts(rle)[1::2].sum())


def rle_iou(found: Sequence[dict], objects: Sequence[dict],
            crowd: Sequence[bool] | None = None) -> np.ndarray:
    """The IoU of every mask in ``found`` with every mask in ``objects``: ``(K, M)``.

    For an object marked in ``crowd`` it is COCO's crowd overlap, the share of
    the found mask that lies inside the region.
    """
    import numpy as np

    table = np.zeros((len(found), len(objects)))
    if not table.size:
        return table
    sizes = {tuple(int(side) for side in rle["size"]) for rle in (*found, *objects)}
    if len(sizes) > 1:
        raise DataError("Masks of one image differ in size (height, width)",
                        context={"sizes": sorted(sizes)})
    runs = [_runs(rle) for rle in found]
    starts, stops = (np.concatenate(part) for part in zip(*runs))
    owner = np.repeat(np.arange(len(runs)), [len(part[0]) for part in runs])
    area = np.bincount(owner, stops - starts, minlength=len(runs))
    for column, rle in enumerate(objects):
        shared = _covered_before(rle, stops) - _covered_before(rle, starts)
        inside = np.bincount(owner, shared, minlength=len(runs))
        in_crowd = crowd is not None and crowd[column]
        union = area if in_crowd else area + rle_area(rle) - inside
        table[:, column] = np.divide(inside, union, out=np.zeros(len(runs)), where=union > 0)
    return table


def polygons_to_rle(polygons: Sequence[Sequence[float]], height: int,
                    width: int) -> dict[str, Any]:
    """The pixels of an image whose centres lie inside any of the polygons.

    Each polygon is a flat ``[x1, y1, x2, y2, ...]`` list, filled by the
    even-odd rule.
    """
    import numpy as np

    begin, end = [], []
    for polygon in polygons:
        x, y = np.asarray(polygon, dtype=np.float64)[: len(polygon) // 2 * 2].reshape(-1, 2).T
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        # An edge crosses the pixel columns whose centres lie between its ends.
        low = np.clip(np.ceil(np.minimum(x, x2) - 0.5), 0, width).astype(np.int64)
        high = np.clip(np.ceil(np.maximum(x, x2) - 0.5), 0, width).astype(np.int64)
        crossed = np.maximum(high - low, 0)
        edge = np.repeat(np.arange(len(x)), crossed)
        if not len(edge):
            continue
        column = np.arange(len(edge)) - (np.cumsum(crossed) - crossed)[edge] + low[edge]
        slope = (y2 - y)[edge] / (x2 - x)[edge]
        at = y[edge] + (column + 0.5 - x[edge]) * slope
        row = np.clip(np.ceil(at - 0.5), 0, height).astype(np.int64)
        # Below a crossing the inside turns to outside or back; two at one place cancel.
        place, times = np.unique(column * height + row, return_counts=True)
        place = place[times % 2 == 1]
        begin.append(place[0::2])
        end.append(place[1::2])
    if not begin:
        return _rle(np.zeros(0, dtype=np.int64), height, width)
    # The union: the places where the number of polygons around a pixel leaves or reaches 0.
    opened, closed = np.concatenate(begin), np.concatenate(end)
    place = np.concatenate([opened, closed])
    step = np.repeat([1, -1], [len(opened), len(closed)])
    place, group = np.unique(place, return_inverse=True)
    inside = np.cumsum(np.bincount(group, step, minlength=len(place))) > 0
    changes = place[inside != np.concatenate([[False], inside[:-1]])]
    changes = changes[changes < height * width]
    if len(changes) and changes[0] == 0:
        return _rle(changes[1:], height, width, starts_on=True)
    return _rle(changes, height, width)


def valid_rle(outline: Any, height: int, width: int) -> dict[str, Any] | None:
    """A COCO ``segmentation`` in run lengths if it describes the image, else ``None``."""
    try:
        rle = {"size": [int(side) for side in outline["size"]], "counts": outline["counts"]}
        counts = _counts(rle)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        return None
    fits = rle["size"] == [height, width] and int(counts.sum()) == height * width
    return rle if fits and not (counts < 0).any() else None


def has_outlines(dataset: Dataset) -> bool:
    """Whether any object of the dataset has a mask, not only a box."""
    return any(annotation.segmentation or annotation.mask_rle
               for sample in dataset.samples for annotation in sample.annotations)


def outline_polygons(annotation: BoxAnnotation) -> list[list[float]]:
    """An annotation's polygons; its box as a polygon when it has no outline."""
    polygons = [polygon for polygon in annotation.segmentation or [] if len(polygon) >= 6]
    x1, y1, x2, y2 = annotation.bbox
    return polygons or [[x1, y1, x2, y1, x2, y2, x1, y2]]


def outline_rle(annotation: BoxAnnotation, height: int, width: int,
                meta: Any = None) -> dict[str, Any]:
    """An annotation's mask in an image of ``height`` x ``width`` pixels.

    Args:
        annotation: Its polygons, its run-length mask, or without either its box.
        height, width: Size of the resulting mask.
        meta: The :class:`~lofop.training.torch_data.LetterboxMeta` of a
            letterboxed image; the mask is then placed in it. Default: the
            mask is in the pixels of the original image.
    """
    import numpy as np

    if annotation.mask_rle is None:
        polygons = outline_polygons(annotation)
        if meta is not None:
            shift = (meta.pad_left, meta.pad_top)
            polygons = [[value * meta.scale + shift[i % 2] for i, value in enumerate(polygon)]
                        for polygon in polygons]
        return polygons_to_rle(polygons, height, width)
    size = [int(side) for side in annotation.mask_rle["size"]]
    original = [height, width] if meta is None else [meta.height, meta.width]
    if size != original:
        raise DataError("A run-length mask does not have the size of its image",
                        context={"mask": size, "image": original})
    if meta is None:
        return {"size": size, "counts": _counts(annotation.mask_rle)}
    mask = decode_rle(annotation.mask_rle)
    rows = np.floor((np.arange(height) + 0.5 - meta.pad_top) / meta.scale).astype(np.int64)
    columns = np.floor((np.arange(width) + 0.5 - meta.pad_left) / meta.scale).astype(np.int64)
    placed = np.zeros((height, width), dtype=bool)
    down = np.flatnonzero((rows >= 0) & (rows < size[0]))
    across = np.flatnonzero((columns >= 0) & (columns < size[1]))
    placed[np.ix_(down, across)] = mask[np.ix_(rows[down], columns[across])]
    return encode_masks(placed[None])[0]


def _runs(rle: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """First position and end of each run of 1."""
    import numpy as np

    edges = np.cumsum(_counts(rle), dtype=np.int64)
    return edges[0 : len(edges) // 2 * 2 : 2], edges[1::2]


def _covered_before(rle: dict[str, Any], at: np.ndarray) -> np.ndarray:
    """How many pixels of the mask come before each position."""
    import numpy as np

    first, last = _runs(rle)
    if not len(first):
        return np.zeros(len(at), dtype=np.int64)
    total = np.concatenate([[0], np.cumsum(last - first)])
    run = np.searchsorted(first, at, side="left")  # the runs that begin before it
    return total[run] - np.where(run > 0, np.clip(last[run - 1] - at, 0, None), 0)


def _counts(rle: dict[str, Any]) -> np.ndarray:
    """The run lengths; COCO files hold them as a list or packed into a string."""
    import numpy as np

    counts = rle["counts"]
    if not isinstance(counts, (str, bytes)):
        return np.asarray(counts).astype(np.int64)
    # Five bits per character from 48 up, lowest first; bit 32 says more follow,
    # bit 16 of the last one is the sign. From the fourth number on, each is the
    # difference to the one two places before.
    packed = np.frombuffer(counts.encode() if isinstance(counts, str) else counts, np.uint8)
    bits = packed.astype(np.int64) - 48
    last = np.flatnonzero(bits & 32 == 0)
    first = np.concatenate([[0], last[:-1] + 1])
    bits = bits[: last[-1] + 1] if len(last) else bits[:0]
    number = np.repeat(np.arange(len(last)), last - first + 1) if len(last) else bits
    place = np.arange(len(bits)) - first[number]
    values = np.bincount(number, (bits & 31) << 5 * place, minlength=len(last)).astype(np.int64)
    values -= (bits[last] & 16 > 0) * (1 << 5 * (last - first + 1)) if len(last) else 0
    values[1::2], values[2::2] = np.cumsum(values[1::2]), np.cumsum(values[2::2])
    return values
