"""Tests for ONNX export, verification, and torch-free post-processing."""

import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnxruntime = pytest.importorskip("onnxruntime")

from lofop import Detector  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.deploy import DenseExportWrapper, export_onnx, postprocess_dense  # noqa: E402
from lofop.deploy.onnx_export import scaled_difference  # noqa: E402
from lofop.models import ApexHead, DeltaFusion, LofopDetect, RidgeNet  # noqa: E402

IMAGE_SIZE = 64


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    backbone = RidgeNet(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1))
    neck = DeltaFusion(in_channels=backbone.out_channels, width=32)
    head = ApexHead(num_classes=3, width=32, num_convs=1)
    return LofopDetect(backbone, neck, head).eval()


@pytest.fixture(scope="module")
def exported(model, tmp_path_factory):
    path = tmp_path_factory.mktemp("onnx") / "model.onnx"
    export_onnx(model, path, image_size=IMAGE_SIZE, verify=True)
    return path


class TestExport:
    @staticmethod
    def test_file_written_and_verified(exported):
        assert exported.is_file() and exported.stat().st_size > 1000

    @staticmethod
    def test_wrapper_output_shapes(model):
        boxes, scores = DenseExportWrapper(model)(torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE))
        locations = (8 * 8) + (4 * 4) + (2 * 2)  # 64px input over strides 8/16/32
        assert boxes.shape == (1, locations, 4)
        assert scores.shape == (1, locations, 3)
        assert (scores >= 0).all() and (scores <= 1).all()

    @staticmethod
    def test_ort_matches_torch(model, exported):
        example = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        with torch.inference_mode():
            torch_boxes, torch_scores = DenseExportWrapper(model)(example)
        session = onnxruntime.InferenceSession(
            str(exported), providers=["CPUExecutionProvider"]
        )
        ort_boxes, ort_scores = session.run(None, {"images": example.numpy()})
        # Pixel boxes to float32 precision at their size; scores absolutely.
        assert float(scaled_difference(torch_boxes, torch.from_numpy(ort_boxes))) < 1e-4
        assert float((torch_scores - torch.from_numpy(ort_scores)).abs().max()) < 1e-4

    @staticmethod
    def test_scaled_difference_allows_float32_rounding_on_pixels_only():
        # One float32 rounding step at 1024 px (1.2e-4) is within 1e-4 scaled...
        pixels = torch.tensor([1024.0, 3.0])
        assert float(scaled_difference(pixels, pixels + torch.tensor([2.0 ** -13, 0.0]))) < 1e-4
        # ...while a 1.2e-4 slip in a probability or a small value is not.
        assert float(scaled_difference(torch.tensor([0.5]), torch.tensor([0.50012]))) > 1e-4
        assert float(scaled_difference(torch.tensor([3.0]), torch.tensor([3.0005]))) > 1e-4

    @staticmethod
    def test_verification_catches_divergence(model, tmp_path):
        from lofop.core.exceptions import LofopError
        from lofop.deploy.onnx_export import verify_onnx

        path = tmp_path / "model.onnx"
        export_onnx(model, path, image_size=IMAGE_SIZE, verify=False)
        with pytest.raises(LofopError, match="diverge"):
            verify_onnx(
                DenseExportWrapper(model), path,
                torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE), tolerance=-1.0,
            )

    @staticmethod
    @pytest.mark.parametrize("broken", [float("nan"), float("inf")])
    def test_verification_refuses_a_graph_that_outputs_no_numbers(model, tmp_path, broken):
        import onnx

        from lofop.core.exceptions import LofopError
        from lofop.deploy.onnx_export import verify_onnx

        path = tmp_path / "model.onnx"
        export_onnx(model, path, image_size=IMAGE_SIZE, verify=False)
        graph = onnx.load(str(path))
        weight = next(w for w in graph.graph.initializer if w.name.endswith("weight"))
        values = np.full(tuple(weight.dims), broken, dtype=np.float32)
        weight.CopyFrom(onnx.numpy_helper.from_array(values, weight.name))
        onnx.save(graph, str(path))
        with pytest.raises(LofopError, match="diverge"):
            verify_onnx(DenseExportWrapper(model), path,
                        torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE), tolerance=1e-4)

    @staticmethod
    def test_scaled_difference_with_missing_numbers():
        nan, inf = float("nan"), float("inf")
        number, broken = torch.tensor([1.0, 2.0]), torch.tensor([1.0, nan])
        assert float(scaled_difference(number, broken)) == inf
        assert float(scaled_difference(broken, number)) == inf
        assert float(scaled_difference(number, torch.tensor([1.0, inf]))) == inf
        assert float(scaled_difference(torch.tensor([inf, 2.0]), number)) == inf
        assert float(scaled_difference(torch.tensor([inf, nan]), torch.tensor([inf, nan]))) == 0.0

    @staticmethod
    def test_dynamic_export_runs_at_unseen_sizes(model, tmp_path):
        # Dynamic export is verified internally at two sizes; here we also run
        # a third, unseen resolution and assert the point count tracks it.
        path = tmp_path / "dynamic.onnx"
        export_onnx(model, path, image_size=IMAGE_SIZE, dynamic=True, verify=True)
        session = onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        small, _ = session.run(None, {"images": torch.randn(1, 3, 96, 96).numpy()})
        large, _ = session.run(None, {"images": torch.randn(1, 3, 128, 160).numpy()})
        assert small.shape[1] < large.shape[1]  # more locations at higher resolution
        assert small.shape[2] == 4 and large.shape[2] == 4


class TestPostprocess:
    @staticmethod
    def test_thresholds_and_nms():
        boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60], [80, 80, 90, 90]]
        scores = [
            [0.9, 0.0], [0.8, 0.0],   # same class, overlapping: second suppressed
            [0.0, 0.7],               # other class, disjoint: kept
            [0.1, 0.1],               # below threshold: dropped
        ]
        result = postprocess_dense(boxes, scores, score_threshold=0.25, nms_iou=0.5)
        assert len(result) == 2
        assert result.labels == [0, 1]
        assert result.scores == [0.9, 0.7]

    @staticmethod
    def test_empty_input():
        result = postprocess_dense([], [], score_threshold=0.25)
        assert len(result) == 0

    @staticmethod
    def test_end_to_end_with_ort(exported):
        session = onnxruntime.InferenceSession(
            str(exported), providers=["CPUExecutionProvider"]
        )
        example = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE).numpy()
        ort_boxes, ort_scores = session.run(None, {"images": example})
        result = postprocess_dense(
            ort_boxes[0].tolist(), ort_scores[0].tolist(), score_threshold=0.01
        )
        assert len(result) <= 300
        assert all(len(box) == 4 for box in result.boxes)


def replay_session(monkeypatch, wrapper, change):
    """Make ONNX Runtime return the torch outputs after ``change(outputs)``."""

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, names, feeds):
            with torch.no_grad():
                outputs = [out.clone() for out in wrapper(torch.from_numpy(feeds["images"]))]
            change(dict(zip(wrapper.output_names, outputs)))
            return [out.numpy() for out in outputs]

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Session))


@pytest.mark.parametrize("variant", ["n", "lofop-pos", "lf-detr-n"])
def test_verification_accepts_rounding_of_edges_near_zero(monkeypatch, variant):
    """Audit A36: trained models put box edges near 0 px, computed as the difference of two
    numbers in the hundreds. Their rounding (3e-4 px) made good exports fail at random."""
    from lofop.deploy.onnx_export import as_export_module, verify_onnx

    wrapper = as_export_module(Detector(variant, num_classes=3, image_size=640).model)
    example = torch.rand(1, 3, 640, 640)

    def shift(name, columns, by):
        def change(outputs):
            outputs[name][..., columns] += by
        replay_session(monkeypatch, wrapper, change)
        return verify_onnx(wrapper, "unused.onnx", example, tolerance=1e-4)

    boxes = slice(0, 4)
    assert shift("boxes", boxes, 3e-4) < 1e-5
    with pytest.raises(LofopError, match="diverge"):
        shift("boxes", boxes, 0.1)  # a tenth of a pixel is no rounding
    with pytest.raises(LofopError, match="diverge"):
        shift("scores", slice(None), 3e-4)
    if variant == "lofop-pos":
        assert shift("keypoints", slice(0, 2), 3e-4) < 1e-5
        with pytest.raises(LofopError, match="diverge"):
            shift("keypoints", slice(2, 3), 3e-4)  # visibility is a probability


@pytest.mark.parametrize("attempts, passes", [(1, False), (3, True)])
def test_verification_retries_only_where_the_module_allows(monkeypatch, attempts, passes):
    """A top-k flip shows on one random input; a wrong graph differs on all of them."""
    from lofop.deploy.onnx_export import ExportModule, verify_onnx

    calls = []

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, names, feeds):
            calls.append(1)
            return [feeds["images"] + (1.0 if len(calls) == 1 else 0.0)]

    class Module(ExportModule):
        verify_attempts = attempts

        def forward(self, images):
            return images

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(InferenceSession=Session))
    example = torch.rand(1, 3, 8, 8)
    if passes:
        assert verify_onnx(Module(), "unused.onnx", example, tolerance=1e-3) == 0.0
        assert len(calls) == 2
    else:
        with pytest.raises(LofopError, match="diverge"):
            verify_onnx(Module(), "unused.onnx", example, tolerance=1e-3)
