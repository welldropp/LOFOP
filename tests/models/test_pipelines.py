"""The whole path of every trainable family on a tiny synthetic dataset.

Train one epoch, evaluate, export, reload the export, predict with both, and
find the run in ``lofop.mlops``. The models start from random weights, so
nothing is downloaded.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("transformers")

import families  # noqa: E402

from lofop import LOFOP  # noqa: E402
from lofop.api import OnnxModel  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.mlops import load_run, track  # noqa: E402
from lofop.ocr import OCROnnxModel  # noqa: E402

TRAINABLE = ("LOFOP", "LF-DETR", "RT-DETR", "D-FINE", "RF-DETR", "LOFOP-OCR", "TrOCR")
CASES = {**{name: families.BUILDERS[name] for name in TRAINABLE}, **families.TASK_BUILDERS}


def labels_by_score(result, scores, tie=1e-6):
    """Labels in score order, sorted inside each run of scores closer than ``tie``.

    A model trained for one step scores some of its 300 slots within 1e-8 of each other, which
    is less than the float noise between PyTorch and ONNX Runtime (6e-8), so those may swap.
    """
    starts = [0, *(np.flatnonzero(-np.diff(scores) > tie) + 1), len(scores)]
    return [sorted(result.labels[a:b]) for a, b in zip(starts, starts[1:], strict=False)]


def test_labels_by_score_only_forgives_ties():
    first = SimpleNamespace(labels=[0, 1, 2])
    swapped = SimpleNamespace(labels=[1, 0, 2])
    tied, apart = [0.5, 0.5 - 1e-8, 0.1], [0.5, 0.4, 0.1]
    assert labels_by_score(first, tied) == labels_by_score(swapped, tied) == [[0, 1], [2]]
    assert labels_by_score(first, apart) != labels_by_score(swapped, apart)


@pytest.mark.parametrize("case", CASES)
def test_train_evaluate_export_reload_predict(case, tmp_path):
    model = CASES[case](tmp_path)
    train = families.write_data(tmp_path / "train", case, images=4)
    val = families.write_data(tmp_path / "val", case, images=2, seed=1)
    native = case.lower().startswith(("lofop", "lf-detr")) and case != "LOFOP-OCR"
    options = {"checkpoint_dir" if native else "output_dir": tmp_path / "out"}
    if case.lower().startswith("rf"):
        options.update(progress_bar=None, tensorboard=False)

    with track(tmp_path / "runs", name=case, events=model.events) as run:
        trained = model.train(train_data=train, val_data=val, epochs=1, batch_size=2, workers=0,
                              device="cpu", **options)
    record, history = load_run(tmp_path / "runs", run.record.run_id)
    assert record["name"] == case and record["status"] == "completed"
    assert record["epochs_planned"] == record["epochs_completed"] == 1
    assert [row["epoch"] for row in history] == [1] and history[0]["loss"] > 0
    assert record["final_metrics"]["map50_95"] == pytest.approx(trained.map50_95)
    assert record["checkpoints"]

    metrics = model.evaluate(val, verbose=False)
    assert 0.0 <= metrics.map50_95 <= 1.0
    if not families.reads_text(case):
        assert model.class_names == ["box", "disc"]

    if case == "TrOCR":  # no export: its checkpoint is what gets deployed
        with pytest.raises(LofopError, match="Export a CTC model instead"):
            model.export(tmp_path / "model.onnx")
        deployed = LOFOP("trocr-small", weights=record["checkpoints"][-1], device="cpu")
    else:
        deployed = LOFOP(str(model.export(tmp_path / "model.onnx", format="onnx")))
        assert isinstance(deployed, (OnnxModel, OCROnnxModel))

    picture = str(val.image_path(val.samples[0]))
    [expected], [found] = model.predict(picture, conf=0.0), deployed.predict(picture, conf=0.0)
    assert len(found) == len(expected)
    if families.reads_text(case):
        assert found.texts == expected.texts
        return
    assert len(found) > 0 and found.class_names == ["box", "disc"]
    np.testing.assert_allclose(found.scores, expected.scores, atol=1e-3)
    np.testing.assert_allclose(found.boxes, expected.boxes, atol=0.1)
    assert labels_by_score(found, expected.scores) == labels_by_score(expected, expected.scores)
    assert (found.masks is None) == (expected.masks is None)
    assert (found.keypoints is None) == (expected.keypoints is None)
