"""Edge export for every task (A11) and every registered format, plus the
torch-free post-processing that reads the exports back."""

import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")
pytest.importorskip("onnxruntime")

from PIL import Image  # noqa: E402

from lofop import LOFOP  # noqa: E402
from lofop.api import OnnxModel  # noqa: E402
from lofop.core.exceptions import DependencyError, LofopError  # noqa: E402
from lofop.deploy.exporters import Exporter, get_exporter, prepare_export  # noqa: E402
from lofop.deploy.onnx_export import DenseExportWrapper, as_export_module  # noqa: E402
from lofop.deploy.postprocess import postprocess_query, select_dense  # noqa: E402
from lofop.registries import EXPORTERS  # noqa: E402
from lofop.runtime.detector import stretch_image  # noqa: E402
from lofop.version import __version__  # noqa: E402

SIZE = 128


def image(seed=0, height=90, width=150):
    rng = numpy.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=numpy.uint8))


def build(name):
    torch.manual_seed(0)
    return LOFOP(name, class_names=["a", "b", "c"], image_size=SIZE, device="cpu")


@pytest.fixture(scope="module")
def seg(tmp_path_factory):
    model = build("lofop-seg")
    return model, model.export(tmp_path_factory.mktemp("seg") / "seg.onnx")


@pytest.fixture(scope="module")
def pose(tmp_path_factory):
    model = build("lofop-pos")
    return model, model.export(tmp_path_factory.mktemp("pose") / "pose.onnx")


class TestTaskOnnx:
    @staticmethod
    def test_seg_graph_outputs_and_metadata(seg):
        import onnxruntime

        session = onnxruntime.InferenceSession(str(seg[1]))
        names = [o.name for o in session.get_outputs()]
        assert names == ["boxes", "scores", "coefficients", "prototypes"]
        meta = {k: json.loads(v) for k, v in session.get_modelmeta().custom_metadata_map.items()}
        assert meta["lofop.task"] == "segment"
        assert meta["lofop.version"] == __version__
        assert meta["lofop.class_names"] == ["a", "b", "c"]
        assert meta["lofop.image_size"] == SIZE
        assert meta["lofop.mask_threshold"] == 0.5

    @staticmethod
    def test_seg_runtime_matches_pytorch(seg):
        model, path = seg
        deployed = LOFOP(path)
        assert isinstance(deployed, OnnxModel) and deployed.runtime.task == "segment"
        torch_result = model.predict(image(), conf=0.05)[0]
        onnx_result = deployed.predict(image(), conf=0.05)[0]
        assert len(torch_result) == len(onnx_result) > 0
        assert numpy.allclose(torch_result.boxes, onnx_result.boxes, atol=1e-3)
        assert onnx_result.masks.shape == (len(onnx_result), 90, 150)
        agreement = (torch_result.masks.numpy() == onnx_result.masks).mean()
        assert agreement > 0.999

    @staticmethod
    def test_pose_runtime_matches_pytorch(pose):
        model, path = pose
        deployed = LOFOP(path)
        assert deployed.runtime.task == "pose"
        torch_result = model.predict(image(), conf=0.05)[0]
        onnx_result = deployed.predict(image(), conf=0.05)[0]
        assert len(torch_result) == len(onnx_result) > 0
        assert numpy.allclose(torch_result.keypoints, onnx_result.keypoints, atol=1e-3)
        assert numpy.asarray(onnx_result.keypoints).shape[1:] == (17, 3)

    @staticmethod
    def test_seg_results_plot_and_serialize(seg):
        result = LOFOP(seg[1]).predict(image(), conf=0.05)[0]
        assert result.plot().size == (150, 90)
        row = result.to_dict(include_masks=True)["detections"][0]
        assert len(row["mask"]) == 90 and len(row["mask"][0]) == 150
        assert len(result.select([0]).masks) == 1

    @staticmethod
    def test_empty_frame_gives_empty_masks(seg):
        result = LOFOP(seg[1]).predict(image(), conf=1.0)[0]
        assert len(result) == 0 and result.masks.shape == (0, 90, 150)

    @staticmethod
    def test_wrapper_keeps_two_outputs_for_detection():
        outputs = DenseExportWrapper(build("lofop-n").model)(torch.rand(1, 3, SIZE, SIZE))
        assert len(outputs) == 2

    @staticmethod
    def test_dynamic_seg_export(tmp_path):
        path = build("lofop-seg").export(tmp_path / "dyn.onnx", dynamic=True)
        assert path.is_file()

    @staticmethod
    def test_non_exportable_model():
        with pytest.raises(LofopError, match="cannot be exported"):
            as_export_module(torch.nn.Linear(2, 2))

    @staticmethod
    def test_select_dense_returns_locations():
        boxes = [[0, 0, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]]
        scores = [[0.9, 0.1], [0.8, 0.1], [0.1, 0.7]]
        locations, result = select_dense(boxes, scores, score_threshold=0.5)
        assert locations == [0, 2] and result.labels == [0, 1]


class TestExporters:
    @staticmethod
    def test_registry_lists_every_format():
        for name in ("onnx", "openvino", "litert", "tflite", "torch_export", "pt2",
                     "torchscript"):
            assert name in EXPORTERS
        assert get_exporter("tflite").format == "litert"

    @staticmethod
    def test_format_inferred_from_suffix():
        for suffix, fmt in ((".xml", "openvino"), (".tflite", "litert"),
                            (".torchscript", "torchscript"), (".pt2", "torch_export")):
            exporter, _, target = prepare_export(f"m{suffix}")
            assert exporter.format == fmt and target.suffix == suffix

    @staticmethod
    @pytest.mark.parametrize("path, fmt", [("m.engine", None), ("m.trt", None), ("m.plan", None),
                                           ("m.engine", "tensorrt"), (None, "engine"),
                                           ("m.onnx", "TensorRT")])
    def test_tensorrt_is_refused_with_the_reason_and_the_alternative(path, fmt):
        # Never an ONNX graph under an engine's name, never "unknown format".
        with pytest.raises(LofopError, match="proprietary licence.*ONNX Runtime"):
            prepare_export(path, format=fmt)

    @staticmethod
    def test_a_plugin_may_register_a_format_lofop_does_not_offer():
        class Engine(Exporter):
            format, suffix = "tensorrt", ".engine"

        EXPORTERS.register(Engine, name="tensorrt", aliases=("engine",))
        try:
            assert isinstance(prepare_export("m.engine")[0], Engine)
            assert isinstance(get_exporter("engine"), Engine)
        finally:
            for name in ("tensorrt", "engine"):
                EXPORTERS._components.pop(name, None)

    @staticmethod
    def test_unsupported_option_rejected_early():
        with pytest.raises(LofopError, match="does not support int8"):
            prepare_export("m.xml", int8=True)
        with pytest.raises(LofopError, match="does not support half"):
            prepare_export("m.torchscript", half=True)

    @staticmethod
    @pytest.mark.torchscript
    @pytest.mark.parametrize("name", ["lofop-n", "lofop-pos"])
    def test_torchscript_roundtrip(tmp_path, name):
        model = build(name)
        path = model.export(tmp_path / "m.torchscript")
        extra = {"lofop.json": ""}
        loaded = torch.jit.load(str(path), _extra_files=extra)
        meta = json.loads(extra["lofop.json"])
        assert meta["task"] == ("pose" if name == "lofop-pos" else "detect")
        assert meta["class_names"] == ["a", "b", "c"] and meta["version"] == __version__
        probe = torch.rand(1, 3, SIZE, SIZE)
        with torch.no_grad():
            expected = as_export_module(model.model)(probe)
        for want, got in zip(expected, loaded(probe)):
            assert torch.allclose(want, got, atol=1e-5)

    @staticmethod
    def test_openvino_missing_names_the_extra(tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "openvino", None)
        with pytest.raises(DependencyError, match=r"lofop\[openvino\]"):
            build("lofop-n").export(tmp_path / "m.xml")

    @staticmethod
    def test_openvino_export_with_stub(tmp_path, monkeypatch):
        calls = {}

        class FakeModel:
            def __init__(self):
                self.rt_info = {}

            def set_rt_info(self, value, path):
                self.rt_info[tuple(path)] = value

        def convert_model(onnx_path):
            calls["onnx"] = onnx_path
            return FakeModel()

        def save_model(model, path, compress_to_fp16):
            calls.update(path=path, fp16=compress_to_fp16, rt_info=model.rt_info)
            open(path, "w").close()

        monkeypatch.setitem(sys.modules, "openvino", types.SimpleNamespace(
            convert_model=convert_model, save_model=save_model))
        path = build("lofop-seg").export(tmp_path / "m.xml", half=True)
        assert path.is_file() and calls["fp16"] is True
        assert json.loads(calls["rt_info"][("lofop", "task")]) == "segment"
        assert [p.name for p in tmp_path.iterdir()] == ["m.xml"]  # intermediate removed

        # A same-named ONNX export made earlier is neither overwritten nor deleted.
        (tmp_path / "m.onnx").write_bytes(b"mine")
        build("lofop-n").export(tmp_path / "m.xml")
        assert (tmp_path / "m.onnx").read_bytes() == b"mine"

    @staticmethod
    def test_openvino_real(tmp_path):
        openvino = pytest.importorskip("openvino")
        path = build("lofop-pos").export(tmp_path / "m.xml")
        model = openvino.Core().read_model(str(path))
        assert [o.get_any_name() for o in model.outputs] == ["boxes", "scores", "keypoints"]
        assert json.loads(model.get_rt_info(["lofop", "task"]).astype(str)) == "pose"

    @staticmethod
    def test_litert_export_with_stub(tmp_path, monkeypatch):
        seen = {}

        class Edge:
            def export(self, path):
                open(path, "wb").close()
                seen["path"] = path

        def convert(module, args):
            seen["outputs"] = module.output_names
            seen["shape"] = tuple(args[0].shape)
            return Edge()

        monkeypatch.setitem(sys.modules, "litert_torch", types.SimpleNamespace(convert=convert))
        path = build("lofop-seg").export(tmp_path / "m.tflite")
        assert path.is_file() and seen["shape"] == (1, 3, SIZE, SIZE)
        assert seen["outputs"] == ("boxes", "scores", "coefficients", "prototypes")
        sidecar = json.loads((tmp_path / "m.lofop.json").read_text())
        assert sidecar["task"] == "segment" and sidecar["image_size"] == SIZE

    @staticmethod
    def test_litert_falls_back_to_ai_edge_torch(tmp_path, monkeypatch):
        class Edge:
            def export(self, path):
                open(path, "wb").close()

        monkeypatch.setitem(sys.modules, "litert_torch", None)
        monkeypatch.setitem(sys.modules, "ai_edge_torch", types.SimpleNamespace(
            convert=lambda module, args: Edge()))
        assert build("lofop-n").export(tmp_path / "m.tflite", format="tflite").is_file()

    @staticmethod
    def test_litert_missing_names_the_extra(tmp_path, monkeypatch):
        monkeypatch.setitem(sys.modules, "litert_torch", None)
        monkeypatch.setitem(sys.modules, "ai_edge_torch", None)
        with pytest.raises(DependencyError, match=r"lofop\[litert\]"):
            build("lofop-n").export(tmp_path / "m.tflite")


class TestQueryPostprocess:
    @staticmethod
    def test_topk_threshold_and_scaling():
        boxes = [[0.5, 0.5, 0.2, 0.4], [0.25, 0.25, 0.5, 0.5], [0.1, 0.1, 0.1, 0.1]]
        logits = numpy.array([[4.0, -4.0], [-4.0, 1.0], [-9.0, -9.0]])
        result = postprocess_query(boxes, logits, image_size=(100, 200), score_threshold=0.5)
        assert result.labels == [0, 1]
        assert numpy.allclose(result.boxes[0], [80, 30, 120, 70])
        assert numpy.allclose(result.boxes[1], [0, 0, 100, 50])
        assert result.scores[0] > result.scores[1]

    @staticmethod
    def test_cap_xyxy_probabilities_and_masks():
        boxes = [[0.0, 0.0, 0.5, 0.5], [0.5, 0.5, 1.0, 1.0]]
        probs = [[0.9, 0.8], [0.7, 0.1]]
        masks = numpy.full((2, 4, 4), -1.0)
        masks[0, :2, :2] = 5.0
        result = postprocess_query(
            boxes, probs, image_size=(8, 8), score_threshold=0.2, max_detections=2,
            box_format="xyxy", score_kind="probabilities", masks=masks,
        )
        assert result.scores == pytest.approx([0.9, 0.8]) and result.labels == [0, 1]
        assert result.masks.shape == (2, 8, 8) and result.masks[0, :3, :3].all()
        assert not result.masks[0, 5:, 5:].any()

    @staticmethod
    def test_stretch_matches_torch_bilinear():
        pixels = numpy.random.default_rng(1).integers(0, 255, (70, 130, 3), dtype=numpy.uint8)
        mine = stretch_image(pixels, 64, mean=(0.5, 0.5, 0.5), std=(0.25, 0.25, 0.25))
        reference = torch.nn.functional.interpolate(
            torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255, size=(64, 64),
            mode="bilinear", align_corners=False, antialias=False,
        )[0]
        assert numpy.allclose(mine, ((reference - 0.5) / 0.25).numpy(), atol=1e-5)
