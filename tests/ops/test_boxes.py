"""Tests for lofop.ops: pure Python reference and native C++ parity."""

import random
import shutil

import pytest

from lofop.core.exceptions import LofopError
from lofop.ops import batched_nms, iou_matrix, nms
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
