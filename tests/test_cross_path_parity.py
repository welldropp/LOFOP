"""One model, three inference paths, the same detections.

Exports a LOFOP-Detect model to ONNX, then runs the same images through

* ``lofop.Detector.predict``      -- PyTorch,
* ``lofop.runtime.Detector``      -- Python with ONNX Runtime, no torch,
* ``lofop_parity_dump``           -- the C++ SDK (when built; see below),

and requires the three to agree. They share every preprocessing and
post-processing kernel (letterbox, dense decode, class-aware NMS, inverse
mapping, zero-area filtering), so the only remaining difference is the
network arithmetic itself: PyTorch versus ONNX Runtime kernels, a few float32
ulps apart. The tolerances below bound exactly that.

Three graphs go through the paths: the dense CNN graph decoded with NMS (the
default), the NMS-free CNN graph (``nms_mode="one_to_one"``: the one-to-one
branch, ``output_format: query``, top-k, no NMS anywhere) and LF-DETR's.
Segmentation and pose go through them in both modes.

The C++ leg runs when ``LOFOP_CPP_PARITY_DUMP`` points at the binary built by
``cmake -S cpp -B build -DLOFOP_WITH_ONNXRUNTIME=ON ...`` (it is
``build/lofop_parity_dump``); otherwise those cases are skipped.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("numpy")

from PIL import Image  # noqa: E402

from lofop import LOFOP, Detector  # noqa: E402
from lofop.runtime import Detector as RuntimeDetector  # noqa: E402

SIZE = 96
THRESHOLD = 0.02
MAX_DETECTIONS = 25
BOX_TOLERANCE = 1e-3   # px in the original image; measured worst case 3e-5
SCORE_TOLERANCE = 1e-6  # measured worst case 9e-8
CPP_DUMP = os.environ.get("LOFOP_CPP_PARITY_DUMP")

# Stored in the exported graph's lofop.class_names metadata. Non-ASCII and
# spaces on purpose: json.dumps writes \uXXXX escapes (a surrogate pair for the
# emoji) that the C++ SDK must decode back to the same UTF-8.
CLASS_NAMES = ["person", "caf\u00e9 table", "stop sign", "car \U0001F697"]

# Non-square on purpose: letterboxing (and its inverse) only does real work
# when the aspect ratio differs from the model's square input.
IMAGE_SHAPES = [(150, 90), (70, 130), (96, 96), (321, 47)]


def make_image(width: int, height: int) -> Image.Image:
    image = Image.new("RGB", (width, height))
    image.putdata([
        ((x * 7 + y * 3) % 256, (x * y) % 256, (255 - x * 2 + y) % 256)
        for y in range(height) for x in range(width)
    ])
    return image


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("parity")
    torch.manual_seed(0)
    # The default: the one-to-many branch with class-aware NMS, a dense graph.
    detector = Detector("lofop-detect-n", class_names=CLASS_NAMES, image_size=SIZE, device="cpu")
    assert detector.model.nms_mode == "greedy"
    detector.model.score_threshold = THRESHOLD
    detector.model.max_detections = MAX_DETECTIONS
    model_path = detector.export(root / "model.onnx")
    runtime = RuntimeDetector(
        model_path, score_threshold=THRESHOLD, max_detections=MAX_DETECTIONS,
    )
    images = {}
    for width, height in IMAGE_SHAPES:
        path = root / f"image_{width}x{height}.ppm"  # PPM: readable by the C++ SDK too
        make_image(width, height).save(path)
        images[(width, height)] = path
    return detector, runtime, model_path, images


def from_torch(detector, path):
    result = detector.predict(str(path))[0]
    return [(label, score, box)
            for box, score, label in zip(result.boxes, result.scores, result.labels)]


def from_runtime(runtime, path):
    return [(hit.label, hit.score, list(hit.box)) for hit in runtime.predict(str(path))]


def run_cpp(model_path, path, threshold, cap=MAX_DETECTIONS):
    """(label, score, box) rows and the names the C++ SDK gave them."""
    completed = subprocess.run(
        [CPP_DUMP, str(model_path), str(path), str(threshold), str(cap)],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert completed.returncode == 0, completed.stderr
    rows, names = [], []
    for line in completed.stdout.splitlines():
        numbers, name = line.split("\t", 1)
        label, score, *box = numbers.split()
        rows.append((int(label), float(score), [float(v) for v in box]))
        names.append(name)
    return rows, names


def from_cpp(model_path, path):
    return run_cpp(model_path, path, THRESHOLD)[0]


def assert_same(left, right, *, box_tol, score_tol):
    assert len(left) == len(right) > 0
    for (l_label, l_score, l_box), (r_label, r_score, r_box) in zip(left, right):
        assert l_label == r_label
        assert l_score == pytest.approx(r_score, abs=score_tol)
        assert l_box == pytest.approx(r_box, abs=box_tol)


@pytest.mark.parametrize("shape", IMAGE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_torch_matches_runtime(setup, shape):
    detector, runtime, _, images = setup
    assert_same(from_torch(detector, images[shape]), from_runtime(runtime, images[shape]),
                box_tol=BOX_TOLERANCE, score_tol=SCORE_TOLERANCE)


@pytest.mark.skipif(not CPP_DUMP, reason="set LOFOP_CPP_PARITY_DUMP to the C++ dump binary")
@pytest.mark.parametrize("shape", IMAGE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_cpp_matches_runtime(setup, shape):
    # Same kernels on both sides; only the ONNX Runtime build may differ (the
    # C++ SDK links whichever release it was built against), which moves
    # outputs by float32 ulps. Measured: boxes 1.5e-5 px, scores 9e-8.
    _, runtime, model_path, images = setup
    assert_same(from_cpp(model_path, images[shape]), from_runtime(runtime, images[shape]),
                box_tol=1e-3, score_tol=1e-6)


@pytest.mark.skipif(not CPP_DUMP, reason="set LOFOP_CPP_PARITY_DUMP to the C++ dump binary")
def test_cpp_reads_class_names_from_the_model(setup):
    # Zero-config: the dump sets no Options::class_names, so every name comes
    # from the graph's lofop.class_names metadata, exactly as in Python.
    _, runtime, model_path, images = setup
    for shape in IMAGE_SHAPES:
        rows, names = run_cpp(model_path, images[shape], THRESHOLD)
        assert rows
        assert names == [CLASS_NAMES[label] for label, _, _ in rows]
        assert names == [hit.name for hit in runtime.predict(str(images[shape]))]


@pytest.mark.skipif(not CPP_DUMP, reason="set LOFOP_CPP_PARITY_DUMP to the C++ dump binary")
def test_cpp_reads_image_size_from_dynamic_models(setup, tmp_path):
    # A dynamic-shape graph has no fixed side length; both runtimes fall back
    # to its lofop.image_size metadata (SIZE), not the 640 default.
    detector, _, _, images = setup
    model_path = detector.export(tmp_path / "dynamic.onnx", dynamic=True)
    runtime = RuntimeDetector(
        model_path, score_threshold=THRESHOLD, max_detections=MAX_DETECTIONS,
    )
    assert runtime.image_size == SIZE
    path = images[(150, 90)]
    assert_same(from_cpp(model_path, path), from_runtime(runtime, path),
                box_tol=1e-3, score_tol=1e-6)


@pytest.mark.skipif(not CPP_DUMP, reason="set LOFOP_CPP_PARITY_DUMP to the C++ dump binary")
@pytest.mark.parametrize(
    ("contract", "reason"),
    [
        # What lofop.models.adapters writes for RT-DETR and RF-DETR exports.
        ({"preprocess": {"resize": "stretch"}, "box_format": "cxcywh",
          "score_kind": "probabilities"}, "stretch"),
        ({"preprocess": {"resize": "stretch", "mean": [0.485, 0.456, 0.406],
                         "std": [0.229, 0.224, 0.225]},
          "box_format": "cxcywh", "score_kind": "logits"}, "stretch"),
        ({"box_format": "cxcywh"}, "cxcywh"),
        ({"score_kind": "logits"}, "logits"),
    ],
    ids=["rt-detr", "rf-detr", "cxcywh", "logits"],
)
def test_cpp_refuses_graphs_it_cannot_decode(setup, tmp_path, contract, reason):
    # Audit A30: the C++ SDK used to decode such graphs as LF-DETR and return
    # wrong (often no) detections with a success exit code.
    onnx = pytest.importorskip("onnx")
    import json

    _, _, model_path, images = setup
    proto = onnx.load(str(model_path))
    for key, value in contract.items():
        entries = [e for e in proto.metadata_props if e.key == f"lofop.{key}"]
        entry = entries[0] if entries else proto.metadata_props.add()
        entry.key, entry.value = f"lofop.{key}", json.dumps(value)
    foreign = tmp_path / "foreign.onnx"
    onnx.save(proto, str(foreign))
    completed = subprocess.run(
        [CPP_DUMP, str(foreign), str(images[(96, 96)]), str(THRESHOLD), str(MAX_DETECTIONS)],
        capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 1
    assert completed.stdout == ""
    assert "Cannot run" in completed.stderr and reason in completed.stderr
    assert "lofop.runtime.Detector" in completed.stderr


@pytest.mark.skipif(not CPP_DUMP, reason="set LOFOP_CPP_PARITY_DUMP to the C++ dump binary")
@pytest.mark.parametrize("iou, cap", [(0.2, 300), (0.6, 7), (0.95, 300)])
def test_every_path_uses_the_settings_stored_in_the_model(tmp_path, iou, cap):
    # Audit A37: the C++ SDK kept 0.6 and 300 whatever the file said.
    torch.manual_seed(0)
    detector = Detector("lofop-detect-n", num_classes=4, image_size=SIZE, device="cpu")
    detector.model.score_threshold = THRESHOLD
    detector.model.nms_iou, detector.model.max_detections = iou, cap
    model_path = detector.export(tmp_path / "own_settings.onnx")
    path = tmp_path / "image.ppm"
    make_image(150, 90).save(path)
    torch_rows = from_torch(detector, path)
    runtime = RuntimeDetector(model_path, score_threshold=THRESHOLD)
    tolerance = {"box_tol": BOX_TOLERANCE, "score_tol": SCORE_TOLERANCE}
    assert_same(from_runtime(runtime, path), torch_rows, **tolerance)
    assert_same(run_cpp(model_path, path, THRESHOLD, cap=-1)[0], torch_rows, **tolerance)
    if iou != 0.6:  # the setting matters on this image, so the test can fail
        detector.model.nms_iou = 0.6
        assert len(from_torch(detector, path)) != len(torch_rows)
    else:
        assert len(torch_rows) == cap


def test_input_tensors_are_identical(setup):
    """The PyTorch and runtime paths feed the network byte-identical input."""
    np = pytest.importorskip("numpy")
    from lofop.ops.preprocess import letterbox
    from lofop.runtime import Image as RuntimeImage

    detector, runtime, _, images = setup
    path = images[(150, 90)]
    torch_input, _ = detector._load_image(path)
    pixels = RuntimeImage.load(path)
    runtime_input, _ = letterbox(pixels.pixels, pixels.width, pixels.height, size=SIZE)
    assert np.array_equal(torch_input.numpy().reshape(-1),
                          np.frombuffer(runtime_input, dtype=np.float32))


def test_exported_path_is_reported(setup):
    _, _, model_path, _ = setup
    assert Path(model_path).is_file()


# -- LF-DETR: the same guarantee for the NMS-free path -------------------------
#
# No suppression on any side: each path takes every query slot's best class,
# thresholds and sorts (stable). Random weights put every class near the 1 %
# focal prior, so the threshold sits just below it.
LF_THRESHOLD = 0.005


@pytest.fixture(scope="module")
def lf_setup(setup, tmp_path_factory):
    root = tmp_path_factory.mktemp("parity-lf-detr")
    torch.manual_seed(0)
    detector = Detector("lf-detr-n", num_classes=4, image_size=SIZE, device="cpu")
    detector.model.score_threshold = LF_THRESHOLD
    detector.model.max_detections = MAX_DETECTIONS
    model_path = detector.export(root / "lf-detr-n.onnx")
    runtime = RuntimeDetector(
        model_path, score_threshold=LF_THRESHOLD, max_detections=MAX_DETECTIONS,
    )
    return detector, runtime, model_path, setup[3]


@pytest.mark.parametrize("shape", IMAGE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_lf_detr_torch_matches_runtime(lf_setup, shape):
    detector, runtime, _, images = lf_setup
    assert runtime.output_format == "query"
    assert_same(from_torch(detector, images[shape]), from_runtime(runtime, images[shape]),
                box_tol=BOX_TOLERANCE, score_tol=SCORE_TOLERANCE)


@pytest.mark.skipif(not CPP_DUMP, reason="set LOFOP_CPP_PARITY_DUMP to the C++ dump binary")
@pytest.mark.parametrize("shape", IMAGE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_lf_detr_cpp_matches_runtime(lf_setup, shape):
    # The C++ SDK reads lofop.output_format from the graph and skips NMS.
    _, runtime, model_path, images = lf_setup
    rows, _ = run_cpp(model_path, images[shape], LF_THRESHOLD)
    assert_same(rows, from_runtime(runtime, images[shape]), box_tol=1e-3, score_tol=1e-6)


# -- NMS-free CNN (lofop-n: one-to-one branch, no NMS on any path) -----------------------


@pytest.fixture(scope="module")
def nf_setup(setup, tmp_path_factory):
    root = tmp_path_factory.mktemp("parity-nms-free")
    torch.manual_seed(0)
    detector = Detector("lofop-n", class_names=CLASS_NAMES, image_size=SIZE, device="cpu",
                        nms_mode="one_to_one")
    with torch.no_grad():  # spread the untrained scores apart, as training does
        head = detector.model.head.one_to_one
        head.cls_pred.weight.add_(torch.randn_like(head.cls_pred.weight) * 0.05)
    detector.model.score_threshold = THRESHOLD
    detector.model.max_detections = MAX_DETECTIONS
    model_path = detector.export(root / "lofop-n.onnx")
    runtime = RuntimeDetector(
        model_path, score_threshold=THRESHOLD, max_detections=MAX_DETECTIONS,
    )
    return detector, runtime, model_path, setup[3]


@pytest.mark.parametrize("shape", IMAGE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_nms_free_cnn_torch_matches_runtime(nf_setup, shape):
    detector, runtime, _, images = nf_setup
    assert detector.model.nms_mode == "one_to_one"
    assert runtime.output_format == "query" and runtime.metadata["nms_free"] is True
    assert_same(from_torch(detector, images[shape]), from_runtime(runtime, images[shape]),
                box_tol=BOX_TOLERANCE, score_tol=SCORE_TOLERANCE)


@pytest.mark.skipif(not CPP_DUMP, reason="set LOFOP_CPP_PARITY_DUMP to the C++ dump binary")
@pytest.mark.parametrize("shape", IMAGE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_nms_free_cnn_cpp_matches_runtime(nf_setup, shape):
    # Decoding::Auto reads output_format "query" and runs no NMS.
    detector, runtime, model_path, images = nf_setup
    rows = from_cpp(model_path, images[shape])
    assert_same(rows, from_runtime(runtime, images[shape]), box_tol=1e-3, score_tol=1e-6)
    assert_same(rows, from_torch(detector, images[shape]), box_tol=1e-3, score_tol=1e-6)


# -- segmentation and pose, with NMS (the default) and NMS-free --------------------------


@pytest.fixture(scope="module", params=[
    ("lofop-seg", "one_to_one"), ("lofop-pos", "one_to_one"), ("lofop-seg", None),
    ("lofop-pos", None),
], ids=lambda p: f"{p[0]}-{'nms-free' if p[1] else 'default'}")
def task_setup(request, setup, tmp_path_factory):
    name, mode = request.param
    root = tmp_path_factory.mktemp(f"parity-{name}")
    torch.manual_seed(0)
    detector = Detector(name, class_names=CLASS_NAMES, image_size=SIZE, device="cpu",
                        nms_mode=mode)
    with torch.no_grad():  # spread the untrained scores apart, as training does
        head = detector.model.head.one_to_one if mode else detector.model.head
        head.cls_pred.weight.add_(torch.randn_like(head.cls_pred.weight) * 0.05)
    detector.model.score_threshold = THRESHOLD
    detector.model.max_detections = MAX_DETECTIONS
    path = detector.export(root / "model.onnx")
    return detector, LOFOP(path), setup[3], path


@pytest.mark.parametrize("shape", IMAGE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_tasks_torch_matches_runtime(task_setup, shape):
    detector, deployed, images, _ = task_setup
    assert deployed.runtime.output_format == ("query" if detector.model.nms_free else "dense")
    want, got = (
        model.predict(images[shape], conf=THRESHOLD)[0]
        for model in (detector, deployed)
    )
    assert len(want) == len(got) > 0
    assert list(want.labels) == list(got.labels)
    np.testing.assert_allclose(want.boxes, got.boxes, atol=1e-2)
    if detector.task == "pose":
        np.testing.assert_allclose(want.keypoints, got.keypoints, atol=1e-2)
    else:
        assert np.mean(np.asarray(want.masks) == np.asarray(got.masks)) > 0.999


@pytest.mark.skipif(not CPP_DUMP, reason="set LOFOP_CPP_PARITY_DUMP to the C++ dump binary")
@pytest.mark.parametrize("shape", IMAGE_SHAPES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_tasks_cpp_boxes_match(task_setup, shape):
    """The C++ SDK reads the boxes of these graphs, in either mode."""
    detector, _, images, path = task_setup
    assert_same(from_cpp(path, images[shape]), from_torch(detector, images[shape]),
                box_tol=BOX_TOLERANCE, score_tol=SCORE_TOLERANCE)
