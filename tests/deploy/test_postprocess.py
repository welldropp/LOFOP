"""Torch-free tests for dense post-processing (the runtime/deploy path)."""

import pytest

from lofop.deploy.postprocess import postprocess_dense

NUM_CLASSES = 80


def dense_case(label):
    """Two same-class duplicates (IoU ~0.82) and one box of another class."""
    boxes = [[100, 100, 150, 150], [102, 102, 152, 152], [300, 300, 340, 340]]
    other = (label + 1) % NUM_CLASSES
    scores = [[0.0] * NUM_CLASSES for _ in boxes]
    scores[0][label] = 0.9
    scores[1][label] = 0.8
    scores[2][other] = 0.7
    return boxes, scores, other


@pytest.mark.parametrize("label", [0, 13, 14, 40, 54, 79])
def test_greedy_suppresses_duplicates_for_high_class_ids(label):
    boxes, scores, other = dense_case(label)
    result = postprocess_dense(boxes, scores, score_threshold=0.25, nms_iou=0.6)
    assert result.labels == [label, other]
    assert result.scores == pytest.approx([0.9, 0.7])


@pytest.mark.parametrize("label", [14, 79])
def test_soft_nms_decays_only_within_class(label):
    boxes, scores, other = dense_case(label)
    result = postprocess_dense(boxes, scores, score_threshold=0.05, soft=True)
    by_label = {}
    for lab, score in zip(result.labels, result.scores):
        by_label.setdefault(lab, []).append(score)
    assert by_label[other] == pytest.approx([0.7])
    assert by_label[label][0] == pytest.approx(0.9)
    # The duplicate is decayed by its overlap with box 0 (or dropped).
    assert all(score < 0.8 for score in by_label[label][1:])
