"""Fluent device and precision methods: .to / .cuda / .cpu / .half / .float / .eval.

Each returns the model so calls chain (``LOFOP("lofop-s").cpu().half().eval()``).
PyTorch models implement them; an exported model refuses with a message that
says what to do instead, since its device and precision are fixed when it is
opened or exported.
"""

import types

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from lofop import LOFOP  # noqa: E402
from lofop.api import OnnxModel  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402

SIZE = 64
TINY = {
    "model": {
        "type": "model/LofopDetect",
        "score_threshold": 0.0,
        "backbone": {"type": "backbone/RidgeNetV2", "base_width": 8, "depths": [1, 1, 1, 1]},
        "neck": {"type": "neck/DeltaFusionV2", "in_channels": [16, 32, 64], "width": 16},
        "head": {"type": "head/ApexHead", "num_classes": 2, "width": 16, "num_convs": 1,
                 "reg_max": 8},
    }
}


def tiny():
    torch.manual_seed(0)
    return LOFOP(TINY, class_names=["cat", "dog"], image_size=SIZE, device="cpu")


def scene():
    return Image.new("RGB", (96, 64), (90, 140, 200))


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    return LOFOP(tiny().export(tmp_path_factory.mktemp("fluent") / "tiny.onnx"))


class TestPyTorchModels:
    @staticmethod
    def test_every_method_returns_the_model():
        model = tiny()
        assert model.cpu() is model
        assert model.to("cpu") is model
        assert model.half() is model
        assert model.float() is model
        assert model.eval() is model
        assert model.cpu().half().float().eval() is model

    @staticmethod
    def test_half_changes_weights_and_inputs():
        model = tiny()
        reference = model.predict(scene())[0]
        model.half()
        assert model.dtype == torch.float16
        assert next(model.model.parameters()).dtype == torch.float16
        assert "dtype=float16" in repr(model)
        result = model.predict(scene())[0]
        assert len(result) > 0 and isinstance(result.scores[0], float)
        # FP16 rounds, so compare loosely: same order of magnitude everywhere.
        assert result.scores[0] == pytest.approx(reference.scores[0], abs=2e-2)

    @staticmethod
    def test_float_returns_to_fp32():
        # .half() rounds the weights to FP16; .float() converts them back but
        # cannot restore the rounded-off bits (as in PyTorch), so results
        # match the original closely, not exactly.
        model = tiny()
        reference = model.predict(scene())[0]
        model.half().float()
        assert model.dtype == torch.float32
        assert next(model.model.parameters()).dtype == torch.float32
        again = model.predict(scene())[0]
        assert again.scores[0] == pytest.approx(reference.scores[0], abs=1e-2)

    @staticmethod
    def test_eval_sets_inference_mode():
        model = tiny()
        model.model.train()
        assert model.eval().model.training is False

    @staticmethod
    def test_cuda_without_a_gpu_explains(monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        model = tiny()
        with pytest.raises(LofopError, match="CUDA is not available"):
            model.cuda()
        with pytest.raises(LofopError, match="CUDA is not available"):
            model.to("cuda:1")
        assert model.device.type == "cpu"

    @staticmethod
    def test_export_reads_float32_weights_and_keeps_half(tmp_path):
        onnx = pytest.importorskip("onnx")
        model = tiny().half()
        path = model.export(tmp_path / "half.onnx")
        proto = onnx.load(str(path))
        assert {t.data_type for t in proto.graph.initializer} <= {
            onnx.TensorProto.FLOAT, onnx.TensorProto.INT64,
        }
        assert model.dtype == torch.float16
        assert next(model.model.parameters()).dtype == torch.float16

    @staticmethod
    def test_evaluate_and_train_handle_half(tmp_path):
        val = generate_shapes_dataset(tmp_path / "val", num_images=2, image_size=SIZE, seed=1)
        model = tiny().half()
        metrics = model.evaluate(val, batch_size=2)
        assert 0.0 <= metrics.map50 <= 1.0
        model.train(train_data=val, epochs=1, batch_size=2, workers=0,
                    checkpoint_dir=tmp_path / "run")
        assert model.dtype == torch.float32  # training converts back
        assert next(model.model.parameters()).dtype == torch.float32


class TestExportedModels:
    @staticmethod
    @pytest.mark.parametrize("call", [
        lambda m: m.to("cuda"), lambda m: m.cuda(), lambda m: m.cpu(),
    ], ids=["to", "cuda", "cpu"])
    def test_device_methods_explain(exported, call):
        assert isinstance(exported, OnnxModel)
        with pytest.raises(LofopError, match="device='cuda'"):
            call(exported)

    @staticmethod
    @pytest.mark.parametrize("call", [lambda m: m.half(), lambda m: m.float()],
                             ids=["half", "float"])
    def test_precision_methods_explain(exported, call):
        with pytest.raises(LofopError, match="half=True"):
            call(exported)

    @staticmethod
    def test_eval_explains(exported):
        with pytest.raises(LofopError, match="inference mode"):
            exported.eval()


class TestAdapters:
    @staticmethod
    def test_rtdetr_half_float_and_chaining():
        transformers = pytest.importorskip("transformers")
        torch.manual_seed(0)
        config = transformers.RTDetrConfig(
            num_labels=2, decoder_layers=1, encoder_layers=1, num_queries=10,
            use_pretrained_backbone=False,
        )
        processor = transformers.RTDetrImageProcessor(size={"height": 64, "width": 64})
        model = LOFOP("rtdetr-l", hf_model=transformers.RTDetrForObjectDetection(config),
                      processor=processor, device="cpu")
        reference = model.predict(scene(), conf=0.0)[0]
        assert model.cpu().eval() is model
        assert model.half() is model and model.hf_model.dtype == torch.float16
        assert len(model.predict(scene(), conf=0.0)[0]) == len(reference)
        model.float()
        assert model.hf_model.dtype == torch.float32
        assert model.predict(scene(), conf=0.0)[0].scores == pytest.approx(
            reference.scores, abs=1e-2)

    @staticmethod
    def test_rfdetr_moves_through_rfdetrs_lazy_placement():
        numpy = pytest.importorskip("numpy")

        class StandIn:
            model_config = types.SimpleNamespace(
                license="Apache-2.0", resolution=64, means=None, stds=None)
            class_names = ["person"]
            model = types.SimpleNamespace(device=torch.device("cuda"), inference_model=object())

            @staticmethod
            def predict(image, threshold=0.5, include_source_image=True):
                return types.SimpleNamespace(
                    xyxy=numpy.zeros((0, 4)), confidence=numpy.zeros(0),
                    class_id=numpy.zeros(0, dtype=int), mask=None)

        stand_in = StandIn()
        model = LOFOP("rfdetr-small", rf_model=stand_in, device="cpu")
        assert model.cpu() is model
        assert stand_in.model.device == torch.device("cpu")
        assert stand_in.model.inference_model is None  # rebuilt on the new device
        assert model.eval() is model and model.float() is model
        with pytest.raises(LofopError, match="half=True"):
            model.half()
