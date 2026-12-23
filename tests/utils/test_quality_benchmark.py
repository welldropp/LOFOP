"""The quality benchmark scores at the evaluation threshold (audit A29).

1.3.0 raised the inference default to 0.25. The benchmark's mAP, its PR
point at 0.10 and its best-F1 scan need the low-confidence tail, so it must
collect predictions at ``EVAL_SCORE_THRESHOLD`` (0.05), as
``Trainer.evaluate`` does, and leave the model's own threshold untouched.
"""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[2]


def load_benchmark():
    spec = importlib.util.spec_from_file_location(
        "quality_benchmark", ROOT / "benchmarks" / "quality_benchmark.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RecordingModel:
    """Reports which threshold each predict call ran at."""

    def __init__(self):
        self.score_threshold = 0.25
        self.seen = []

    def predict(self, images):
        self.seen.append(self.score_threshold)
        return [
            {"boxes": torch.zeros(0, 4), "scores": torch.zeros(0),
             "labels": torch.zeros(0, dtype=torch.long)}
            for _ in range(images.shape[0])
        ]


def test_collects_predictions_at_the_evaluation_threshold():
    from lofop.training import EVAL_SCORE_THRESHOLD

    benchmark = load_benchmark()
    model = RecordingModel()
    val = [(torch.rand(3, 32, 32), {"boxes": torch.zeros(0, 4),
                                     "labels": torch.zeros(0, dtype=torch.long)})
           for _ in range(3)]
    predictions, targets = benchmark._collect_predictions(model, val)
    assert len(predictions) == len(targets) == 3
    assert model.seen and all(value == EVAL_SCORE_THRESHOLD for value in model.seen)
    assert model.score_threshold == 0.25


def test_pr_point_below_the_inference_default_is_measurable():
    # The 0.10 PR point only means something when predictions below 0.25
    # survive collection; check the protocol still asks for it.
    benchmark = load_benchmark()
    assert min(benchmark._THRESHOLDS) < 0.25


def test_seeds_score_the_same_weights_in_both_decode_modes(tmp_path, capsys):
    import json

    benchmark = load_benchmark()
    out = tmp_path / "seeds.json"
    assert benchmark.main(["--seeds", "0", "1", "--epochs", "1", "--image-size", "64",
                           "--train-images", "16", "-o", str(out)]) == 0
    runs = json.loads(out.read_text())["runs"]
    assert [r["protocol"]["seed"] for r in runs] == [0, 1]
    for result in runs:
        assert list(result["decoding"]) == ["one_to_one", "greedy"]
        shipped = result["decoding"][result["protocol"]["nms_mode"]]
        assert shipped["map50"] == result["map50"]  # the model's own mode is unchanged
    assert "Mean over seeds" in capsys.readouterr().out
