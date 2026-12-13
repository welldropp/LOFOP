"""Tests for lofop.ops: pure Python reference and native C++ parity."""

import random
import shutil

import pytest

from lofop.core.exceptions import LofopError
from lofop.ops import batched_nms, class_offset_boxes, iou_matrix, nms, soft_nms
from lofop.ops.native import build_native, load_native

HAVE_COMPILER = shutil.which("g++") or shutil.which("clang++")

needs_compiler = pytest.mark.skipif(not HAVE_COMPILER, reason="no C++ compiler available")


@pytest.fixture(scope="module")
def native_lib():
    if not HAVE_COMPILER:
        pytest.skip("no C++ compiler available")
    build_native()
    lib = load_native()
    assert lib is not None
    return lib


def random_boxes(n, seed, span=1000.0):
    rng = random.Random(seed)
    boxes, scores = [], []
    for _ in range(n):
        x1 = rng.uniform(0, span)
        y1 = rng.uniform(0, span)
        boxes.append([x1, y1, x1 + rng.uniform(1, 120), y1 + rng.uniform(1, 120)])
        scores.append(rng.random())
    return boxes, scores


class TestIouPython:
    @staticmethod
    def test_known_values():
        a = [[0, 0, 10, 10]]
        b = [[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]]
        row = iou_matrix(a, b, native=False)[0]
        assert row[0] == pytest.approx(1.0)
        assert row[1] == pytest.approx(25 / 175)
        assert row[2] == 0.0

    @staticmethod
    def test_empty_inputs():
        assert iou_matrix([], [[0, 0, 1, 1]], native=False) == []
        assert iou_matrix([[0, 0, 1, 1]], [], native=False) == [[]]

    @staticmethod
    def test_degenerate_boxes_have_zero_iou():
        assert iou_matrix([[5, 5, 5, 5]], [[0, 0, 10, 10]], native=False)[0][0] == 0.0

    @staticmethod
    def test_bad_box_shape():
        with pytest.raises(LofopError):
            iou_matrix([[0, 0, 1]], [[0, 0, 1, 1]], native=False)


class TestNmsPython:
    @staticmethod
    def test_suppresses_overlaps_keeps_score_order():
        boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]]
        scores = [0.9, 0.8, 0.7]
        assert nms(boxes, scores, iou_threshold=0.5, native=False) == [0, 2]

    @staticmethod
    def test_low_threshold_keeps_disjoint():
        boxes = [[0, 0, 10, 10], [100, 100, 110, 110]]
        assert nms(boxes, [0.5, 0.9], iou_threshold=0.1, native=False) == [1, 0]

    @staticmethod
    def test_max_keep():
        boxes, scores = random_boxes(50, seed=1)
        assert len(nms(boxes, scores, iou_threshold=0.99, max_keep=5, native=False)) == 5

    @staticmethod
    def test_empty_and_mismatched():
        assert nms([], [], native=False) == []
        with pytest.raises(LofopError):
            nms([[0, 0, 1, 1]], [], native=False)

    @staticmethod
    def test_batched_nms_isolates_classes():
        boxes = [[0, 0, 10, 10], [1, 1, 11, 11]]
        scores = [0.9, 0.8]
        # Same class: second box suppressed. Different classes: both kept.
        assert batched_nms(boxes, scores, [0, 0], iou_threshold=0.5, native=False) == [0]
        assert batched_nms(boxes, scores, [0, 1], iou_threshold=0.5, native=False) == [0, 1]



class TestClassOffset:
    @staticmethod
    def test_bands_are_disjoint_and_rank_based():
        boxes = [[-5, 0, 10, 10], [0, 0, 20, 20], [3, 3, 8, 8]]
        shifted = class_offset_boxes(boxes, [79, 3, 79])
        lo, hi = -5.0, 20.0
        stride = hi - lo + 1.0
        # Class 3 ranks 0, class 79 ranks 1: bands follow rank, not raw id.
        assert shifted[1] == [v - lo for v in boxes[1]]
        assert shifted[0] == [v - lo + stride for v in boxes[0]]
        band_3 = [v for box, c in zip(shifted, [79, 3, 79]) if c == 3 for v in box]
        band_79 = [v for box, c in zip(shifted, [79, 3, 79]) if c == 79 for v in box]
        assert max(band_3) < min(band_79)
        assert min(band_3) >= 0.0

    @staticmethod
    def test_preserves_iou_within_a_class():
        boxes, _ = random_boxes(30, seed=11)
        shifted = class_offset_boxes(boxes, [42] * len(boxes))
        original = iou_matrix(boxes, boxes, native=False)
        moved = iou_matrix(shifted, shifted, native=False)
        for row_a, row_b in zip(original, moved):
            assert row_b == pytest.approx(row_a, abs=1e-9)

    @staticmethod
    def test_empty_and_mismatched():
        assert class_offset_boxes([], []) == []
        with pytest.raises(LofopError, match="equal length"):
            class_offset_boxes([[0, 0, 1, 1]], [0, 1])


# Two same-class boxes with IoU ~0.82 (must collapse to one) next to a box of
# the following class (must survive). With the old fixed 1e7 * label offset
# the native float32 kernel stopped suppressing these from class 14 upward.
DUPLICATES = [[100, 100, 150, 150], [102, 102, 152, 152], [300, 300, 340, 340]]
SMALL_DUPLICATES = [[100.3, 100.2, 120.7, 120.9], [101.1, 100.9, 121.2, 121.5],
                    [300, 300, 340, 340]]


class TestHighClassIds:
    @pytest.mark.parametrize("native", [False, pytest.param(True, marks=needs_compiler)])
    @pytest.mark.parametrize("boxes", [DUPLICATES, SMALL_DUPLICATES], ids=["medium", "small"])
    @staticmethod
    def test_greedy_suppresses_for_every_coco_class(native, boxes, request):
        if native:
            request.getfixturevalue("native_lib")
        failures = [
            label for label in range(80)
            if batched_nms(boxes, [0.9, 0.8, 0.7], [label, label, label + 1],
                           iou_threshold=0.6, native=native) != [0, 2]
        ]
        assert failures == []

    @pytest.mark.parametrize("native", [False, pytest.param(True, marks=needs_compiler)])
    @staticmethod
    def test_large_ids_and_images(native, request):
        if native:
            request.getfixturevalue("native_lib")
        boxes = [[3000, 2000, 3400, 2400], [3010, 2010, 3410, 2410], [10, 10, 50, 50]]
        assert batched_nms(boxes, [0.9, 0.8, 0.7], [100_000, 100_000, 7],
                           iou_threshold=0.6, native=native) == [0, 2]

    @needs_compiler
    @staticmethod
    def test_soft_nms_decays_only_within_class(native_lib):
        shifted = class_offset_boxes(DUPLICATES, [79, 79, 80])
        keep, kept = soft_nms(shifted, [0.9, 0.8, 0.7], sigma=0.5,
                              score_threshold=0.0, native=True)
        assert keep[0] == 0
        decayed = dict(zip(keep, kept))
        assert decayed[1] < 0.8  # same class as box 0: decayed
        assert decayed[2] == pytest.approx(0.7)  # other class: untouched

    @staticmethod
    def test_native_matches_python_with_many_classes(native_lib):
        boxes, scores = random_boxes(300, seed=21, span=2000.0)
        classes = [(i * 37) % 80 for i in range(len(boxes))]
        py = batched_nms(boxes, scores, classes, iou_threshold=0.5, native=False)
        cc = batched_nms(boxes, scores, classes, iou_threshold=0.5, native=True)
        assert cc == py

class TestNativeParity:
    @staticmethod
    def test_build_is_idempotent(native_lib):
        first = build_native()
        assert build_native() == first

    @staticmethod
    def test_iou_matches_python(native_lib):
        a, _ = random_boxes(60, seed=2)
        b, _ = random_boxes(40, seed=3)
        py = iou_matrix(a, b, native=False)
        cc = iou_matrix(a, b, native=True)
        for row_py, row_cc in zip(py, cc):
            assert row_cc == pytest.approx(row_py, abs=1e-5)

    @pytest.mark.parametrize("threshold", [0.3, 0.5, 0.7])
    @staticmethod
    def test_nms_matches_python(native_lib, threshold):
        boxes, scores = random_boxes(300, seed=4, span=400.0)
        py = nms(boxes, scores, iou_threshold=threshold, native=False)
        cc = nms(boxes, scores, iou_threshold=threshold, native=True)
        assert cc == py

    @staticmethod
    def test_nms_max_keep_matches(native_lib):
        boxes, scores = random_boxes(200, seed=5, span=300.0)
        py = nms(boxes, scores, iou_threshold=0.5, max_keep=10, native=False)
        cc = nms(boxes, scores, iou_threshold=0.5, max_keep=10, native=True)
        assert cc == py

    @staticmethod
    def test_batched_nms_matches(native_lib):
        boxes, scores = random_boxes(200, seed=6, span=300.0)
        classes = [i % 3 for i in range(len(boxes))]
        py = batched_nms(boxes, scores, classes, iou_threshold=0.5, native=False)
        cc = batched_nms(boxes, scores, classes, iou_threshold=0.5, native=True)
        assert cc == py


def test_native_true_without_library_raises(monkeypatch):
    monkeypatch.setattr("lofop.ops.boxes.load_native", lambda: None)
    with pytest.raises(LofopError, match="not built"):
        nms([[0, 0, 1, 1]], [0.5], native=True)
