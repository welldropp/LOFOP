"""One confidence rule everywhere: default 0.25, compared with ``>=``.

Before 1.3.0 the PyTorch dense detector defaulted to 0.05 while the torch-free
runtime and the C++ SDK used 0.25 (audit A21), and the decode kernels kept
scores strictly *above* the threshold while the per-class filter kept scores
*equal* to it (A27). These tests pin the single rule on every path: a score
exactly equal to the threshold is kept, one float32 ulp above it is not, and
the default is 0.25. The C++ SDK carries the same checks in
``cpp/tests/test_lofop.cpp`` (``test_threshold_is_inclusive``).
"""

from __future__ import annotations

import inspect
import shutil
from pathlib import Path

import pytest

from lofop.deploy.postprocess import postprocess_dense, select_slots
from lofop.ops import decode_dense, soft_nms
from lofop.ops.native import load_native

numpy = pytest.importorskip("numpy")

THRESHOLD = 0.25  # exactly representable in float32
ABOVE = float(numpy.nextafter(numpy.float32(THRESHOLD), numpy.float32(1.0)))
HAVE_COMPILER = bool(shutil.which("g++") or shutil.which("clang++"))
ROOT = Path(__file__).resolve().parent.parent


def native_modes():
    modes = [False]
    if load_native() is not None or HAVE_COMPILER:
        modes.append(True)
    return modes


@pytest.fixture(scope="module", autouse=True)
def fresh_native_lib():
    # The boundary lives in the compiled kernels too; rebuild so a library
    # compiled from older sources (strict >) cannot answer for these tests.
    if HAVE_COMPILER:
        from lofop.ops.native import build_native

        build_native(force=True)


# -- kernels -----------------------------------------------------------------


@pytest.mark.parametrize("native", native_modes(), ids=["python", "native"][: len(native_modes())])
def test_decode_dense_keeps_a_score_equal_to_the_threshold(native):
    scores = numpy.array([[THRESHOLD, 0.0], [0.1, 0.2], [0.0, 0.9]], dtype=numpy.float32)
    indices, labels, kept = decode_dense(scores, score_threshold=THRESHOLD, native=native)
    assert indices == [0, 2]
    assert labels == [0, 1]
    assert kept[0] == pytest.approx(THRESHOLD)
    indices, _, _ = decode_dense(scores, score_threshold=ABOVE, native=native)
    assert indices == [2]


@pytest.mark.parametrize("native", native_modes(), ids=["python", "native"][: len(native_modes())])
def test_soft_nms_keeps_a_score_equal_to_the_threshold(native):
    boxes = [[0.0, 0.0, 10.0, 10.0], [100.0, 100.0, 110.0, 110.0]]
    keep, _ = soft_nms(boxes, [0.9, THRESHOLD], score_threshold=THRESHOLD, native=native)
    assert keep == [0, 1]
    keep, _ = soft_nms(boxes, [0.9, THRESHOLD], score_threshold=ABOVE, native=native)
    assert keep == [0]


# -- deployment post-processing ------------------------------------------------


def test_postprocess_dense_keeps_a_score_equal_to_the_threshold():
    boxes = [[0.0, 0.0, 10.0, 10.0], [50.0, 50.0, 60.0, 60.0]]
    scores = [[0.9, 0.0], [0.0, THRESHOLD]]
    assert len(postprocess_dense(boxes, scores, score_threshold=THRESHOLD).boxes) == 2
    assert len(postprocess_dense(boxes, scores, score_threshold=ABOVE).boxes) == 1


def test_select_slots_keeps_a_score_equal_to_the_threshold():
    boxes = [[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]]
    scores = [[THRESHOLD, 0.0], [0.1, 0.0]]
    assert len(select_slots(boxes, scores, score_threshold=THRESHOLD).boxes) == 1
    assert select_slots(boxes, scores, score_threshold=ABOVE).boxes == []


def test_postprocess_query_keeps_a_score_equal_to_the_threshold():
    from lofop.deploy.postprocess import postprocess_query

    boxes = numpy.array([[0.5, 0.5, 0.2, 0.2], [0.2, 0.2, 0.1, 0.1]], dtype=numpy.float32)
    scores = numpy.array([[THRESHOLD, 0.0], [0.0, 0.1]], dtype=numpy.float32)
    kept = postprocess_query(boxes, scores, image_size=(100, 100),
                             score_threshold=THRESHOLD, score_kind="probabilities")
    assert len(kept.boxes) == 1
    dropped = postprocess_query(boxes, scores, image_size=(100, 100),
                                score_threshold=ABOVE, score_kind="probabilities")
    assert len(dropped.boxes) == 0


# -- defaults -------------------------------------------------------------------


@pytest.mark.parametrize("function", [decode_dense, postprocess_dense, select_slots])
def test_post_processing_defaults_to_025(function):
    default = inspect.signature(function).parameters["score_threshold"].default
    assert default == 0.25


def test_runtime_defaults_to_025():
    from lofop.runtime import Detector as RuntimeDetector

    default = inspect.signature(RuntimeDetector).parameters["score_threshold"].default
    assert default == 0.25


def test_cpp_defaults_to_025():
    header = (ROOT / "cpp" / "include" / "lofop" / "lofop.hpp").read_text(encoding="utf-8")
    assert "float score_threshold = 0.25f;" in header


@pytest.mark.parametrize(
    "config", sorted((ROOT / "lofop" / "configs" / "lofop-detect").glob("*base*.yaml")),
    ids=lambda path: path.name,
)
def test_shipped_configs_default_to_025(config):
    yaml = pytest.importorskip("yaml")
    model = yaml.safe_load(config.read_text(encoding="utf-8"))["model"]
    assert model.get("score_threshold", 0.25) == 0.25


# -- PyTorch models --------------------------------------------------------------


@pytest.mark.parametrize("variant", ["lofop-detect-n", "lofop-q-n", "lf-detr-n"])
def test_pytorch_models_default_to_025(variant):
    pytest.importorskip("torch")
    from lofop import Detector

    detector = Detector(variant, num_classes=3, image_size=64, device="cpu")
    assert detector.model.score_threshold == 0.25


def test_lofop_detect_constructor_defaults_to_025():
    pytest.importorskip("torch")
    from lofop.models import LofopDetect

    default = inspect.signature(LofopDetect).parameters["score_threshold"].default
    assert default == 0.25


@pytest.mark.parametrize("variant", ["lofop-detect-n", "lf-detr-n"])
def test_pytorch_predict_keeps_a_score_equal_to_the_threshold(variant):
    torch = pytest.importorskip("torch")
    from lofop import Detector

    torch.manual_seed(0)
    model = Detector(variant, num_classes=3, image_size=64, device="cpu").model.eval()
    images = torch.rand(1, 3, 64, 64)
    model.score_threshold = 0.0
    with torch.inference_mode():
        top = float(model.predict(images)[0]["scores"][0])  # a float32 value, exactly
        model.score_threshold = top
        at = model.predict(images)[0]["scores"]
        model.score_threshold = float(numpy.nextafter(numpy.float32(top), numpy.float32(1.0)))
        above = model.predict(images)[0]["scores"]
    assert len(at) >= 1 and float(at[0]) == top
    assert len(above) == 0


# -- evaluation keeps the low-confidence tail ---------------------------------------


class _Model:
    score_threshold = 0.25


def test_evaluation_threshold_lowers_and_restores():
    from lofop.training import EVAL_SCORE_THRESHOLD, evaluation_threshold

    model = _Model()
    with evaluation_threshold(model):
        assert model.score_threshold == EVAL_SCORE_THRESHOLD == 0.05
    assert model.score_threshold == 0.25


def test_evaluation_threshold_restores_after_an_error():
    from lofop.training import evaluation_threshold

    model = _Model()
    with pytest.raises(RuntimeError), evaluation_threshold(model):
        raise RuntimeError("boom")
    assert model.score_threshold == 0.25


def test_evaluation_threshold_keeps_a_lower_threshold():
    from lofop.training import evaluation_threshold

    model = _Model()
    model.score_threshold = 0.001
    with evaluation_threshold(model):
        assert model.score_threshold == 0.001
    assert model.score_threshold == 0.001


def test_evaluation_threshold_ignores_models_without_one():
    from lofop.training import evaluation_threshold

    model = object()
    with evaluation_threshold(model):
        pass


def test_detector_evaluate_scores_with_the_evaluation_threshold(tmp_path):
    torch = pytest.importorskip("torch")
    from lofop import Detector
    from lofop.data.synthetic import generate_shapes_dataset

    val = generate_shapes_dataset(tmp_path / "val", num_images=2, image_size=64, seed=1)
    detector = Detector("lofop-detect-n", num_classes=3, image_size=64, device="cpu")
    seen = []
    predict = detector.model.predict

    def spy(images):
        seen.append(detector.model.score_threshold)
        return predict(images)

    detector.model.predict = spy
    with torch.inference_mode():
        detector.evaluate(val, batch_size=2)
    assert seen and all(value == 0.05 for value in seen)
    assert detector.model.score_threshold == 0.25


def test_detector_evaluate_takes_conf_and_verbose_like_every_family(tmp_path):
    torch = pytest.importorskip("torch")
    import inspect

    from lofop import Detector
    from lofop.data.synthetic import generate_shapes_dataset
    from lofop.models.adapters import DetrModel
    from lofop.models.ocr import LofopOCRModel

    shared = {"data", "split", "conf", "batch_size", "verbose"}
    for cls in (Detector, DetrModel, LofopOCRModel):
        assert shared <= set(inspect.signature(cls.evaluate).parameters), cls.__name__

    val = generate_shapes_dataset(tmp_path / "val", num_images=2, image_size=64, seed=1)
    detector = Detector("lofop-detect-n", num_classes=3, image_size=64, device="cpu")
    seen = []
    predict = detector.model.predict

    def spy(images):
        seen.append(detector.model.score_threshold)
        return predict(images)

    detector.model.predict = spy
    with torch.inference_mode():
        detector.evaluate(data=val, batch_size=2, conf=0.4, verbose=False)
    assert seen and all(value == pytest.approx(0.4) for value in seen)
    assert detector.model.score_threshold == 0.25
