"""The unified SDK surface: LOFOP(...), Results, per-class conf, streaming,
checkpoints that rebuild themselves, TrainConfig, callbacks and EXPORTERS."""

import dataclasses
import inspect
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from lofop import LOFOP, Detector, Results  # noqa: E402
from lofop.api import OnnxModel  # noqa: E402
from lofop.core.exceptions import LofopError, ModelError  # noqa: E402
from lofop.data import save_dataset  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.deploy import Detections, postprocess_dense  # noqa: E402
from lofop.deploy.exporters import (  # noqa: E402
    ExportConfig,
    Exporter,
    exporter_for_path,
    get_exporter,
)
from lofop.registries import EXPORTERS  # noqa: E402
from lofop.runtime.sources import iter_sources  # noqa: E402
from lofop.sdk import TrainConfig  # noqa: E402
from lofop.training import Trainer  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SIZE = 64
NAMES = ["cat", "dog"]
TINY = {
    "model": {
        "type": "model/LofopDetect",
        "score_threshold": 0.01,
        "backbone": {"type": "backbone/RidgeNetV2", "base_width": 8, "depths": [1, 1, 1, 1]},
        "neck": {"type": "neck/DeltaFusionV2", "in_channels": [16, 32, 64], "width": 16},
        "head": {"type": "head/ApexHead", "num_classes": 2, "width": 16, "num_convs": 1,
                 "reg_max": 8},
    }
}


def tiny(**kwargs):
    torch.manual_seed(0)
    kwargs.setdefault("class_names", NAMES)
    kwargs.setdefault("image_size", SIZE)
    return LOFOP(TINY, device="cpu", **kwargs)


def scene(width=96, height=64, color=(90, 60, 30)):
    return Image.new("RGB", (width, height), color)


def stub(detector):
    """Fixed raw output in letterbox pixels: two cats and a dog."""
    output = {
        "boxes": torch.tensor([[8.0, 20.0, 40.0, 44.0], [30.0, 22.0, 50.0, 40.0],
                               [2.0, 30.0, 12.0, 38.0]]),
        "scores": torch.tensor([0.9, 0.4, 0.2]),
        "labels": torch.tensor([0, 1, 0]),
    }
    detector.model.predict = lambda images: [dict(output)]
    return detector


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """A tiny detector and its ONNX export."""
    root = tmp_path_factory.mktemp("onnx")
    detector = tiny()
    return detector, detector.export(root / "tiny.onnx")


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    root = tmp_path_factory.mktemp("shapes")
    dataset = generate_shapes_dataset(root / "images", num_images=4, image_size=SIZE, seed=2)
    save_dataset(dataset, "coco", root / "ann.json")
    return root


class TestResults:
    @staticmethod
    def make(**kwargs):
        values = {
            "boxes": [[0.0, 0.0, 10.0, 10.0], [5.0, 5.0, 20.0, 30.0]],
            "scores": [0.9, 0.3], "labels": [1, 3], "class_names": ["a", "b"],
            "orig_shape": (40, 50),
            "speed": {"preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 0.5},
        }
        values.update(kwargs)
        return Results(**values)

    @staticmethod
    def test_detections_is_the_same_class():
        assert Detections is Results
        legacy = Detections(boxes=[[0, 0, 1, 1]], scores=[0.5], labels=[0])
        assert isinstance(legacy, Results) and len(legacy) == 1
        assert legacy.speed == {} and legacy.class_names is None

    def test_names_fall_back_for_unknown_labels(self):
        result = self.make()
        assert result.names == ["b", "class_3"]
        assert Results([[0, 0, 1, 1]], [0.5], [0]).names == ["class_0"]

    def test_numpy_views(self):
        numpy = pytest.importorskip("numpy")
        result = self.make()
        assert result.xyxy.shape == (2, 4) and result.xyxy.dtype == numpy.float32
        assert result.confidence.tolist() == pytest.approx([0.9, 0.3])
        assert result.class_id.tolist() == [1, 3]
        assert Results([], [], []).xyxy.shape == (0, 4)

    def test_to_dict_and_json_round_trip(self):
        result = self.make(keypoints=[[[1, 2, 0.9]], [[3, 4, 0.1]]], tracker_ids=[7, 8])
        data = json.loads(result.to_json())
        assert data == result.to_dict()
        assert data["orig_shape"] == [40, 50]
        assert data["speed"]["inference_ms"] == 2.0
        first = data["detections"][0]
        assert first == {"box": [0.0, 0.0, 10.0, 10.0], "score": 0.9, "label": 1,
                         "name": "b", "tracker_id": 7, "keypoints": [[1.0, 2.0, 0.9]]}
        assert "mask" not in first

    def test_masks_serialize_only_on_request(self):
        masks = torch.zeros((2, 2, 3), dtype=torch.bool)
        masks[0, 0, 1] = True
        data = self.make(masks=masks).to_dict(include_masks=True)
        assert data["detections"][0]["mask"] == [[0, 1, 0], [0, 0, 0]]

    def test_select_and_filter_keep_every_field_aligned(self):
        masks = torch.arange(2).view(2, 1, 1).bool()
        result = self.make(masks=masks, keypoints=[[[1, 1, 1]], [[2, 2, 1]]], tracker_ids=[4, 5])
        picked = result.select([1])
        assert picked.boxes == [[5.0, 5.0, 20.0, 30.0]] and picked.tracker_ids == [5]
        assert picked.keypoints == [[[2, 2, 1]]] and picked.masks.tolist() == [[[True]]]
        assert picked.orig_shape == result.orig_shape and picked.speed == result.speed
        assert len(result.filter_by_class({3: 0.5}, default=0.1)) == 1
        assert result.filter_by_class({3: 0.2}, default=0.1) is result

    def test_plot_and_save(self, tmp_path):
        result = self.make(orig_img=scene(50, 40, (0, 0, 0)))
        drawn = result.plot()
        assert drawn.size == (50, 40)
        assert drawn.getpixel((0, 5)) != (0, 0, 0)  # the first box's outline
        assert result.plot(show_labels=False, show_conf=False).size == (50, 40)
        path = result.save(tmp_path / "out" / "r.png")
        assert Image.open(path).size == (50, 40)
        with pytest.raises(LofopError, match="No image"):
            self.make().plot()
        assert self.make().plot(scene(50, 40)).size == (50, 40)

    @staticmethod
    def test_postprocess_dense_returns_results():
        result = postprocess_dense([[0, 0, 10, 10]], [[0.1, 0.8]], score_threshold=0.5)
        assert isinstance(result, Results) and result.labels == [1]

    def test_supervision_carries_class_names(self):
        pytest.importorskip("supervision")
        converted = self.make().to_supervision()
        assert list(converted.data["class_name"]) == ["b", "class_3"]


class TestEntryPoint:
    @staticmethod
    def test_lofop_builds_a_detector_that_is_a_lofop():
        model = tiny()
        assert type(model) is Detector and isinstance(model, LOFOP)
        assert isinstance(Detector(TINY, device="cpu"), LOFOP)
        assert model.names == {0: "cat", 1: "dog"}

    @staticmethod
    def test_engine_files_get_an_actionable_error():
        with pytest.raises(LofopError, match="no longer supports TensorRT.*ONNX"):
            LOFOP("model.engine")

    @staticmethod
    @pytest.mark.parametrize("path, runtime", [("model.xml", "OpenVINO"),
                                               ("model.tflite", "LiteRT"),
                                               ("model.torchscript", "LibTorch"),
                                               ("model.pt2", r"torch\.export\.load")])
    def test_runtime_only_exports_get_an_actionable_error(path, runtime):
        with pytest.raises(LofopError, match=f"opens .pt checkpoints and .onnx.*{runtime}"):
            LOFOP(path)

    @staticmethod
    def test_variant_names_still_resolve():
        model = LOFOP("lofop-detect-n", num_classes=4, device="cpu")
        assert model.model.head.num_classes == 4


class TestCheckpoints:
    @staticmethod
    def test_saved_checkpoint_rebuilds_itself(tmp_path):
        model = tiny(image_size=96)
        path = model.save(tmp_path / "m.pt")
        again = LOFOP(path, device="cpu")
        assert type(again) is Detector
        assert again.class_names == NAMES and again.image_size == 96
        for key, value in model.model.state_dict().items():
            assert torch.equal(value, again.model.state_dict()[key]), key
        assert Detector.load(path, device="cpu").class_names == NAMES

    @staticmethod
    def test_legacy_checkpoint_needs_an_architecture(tmp_path):
        model = tiny()
        path = tmp_path / "old.pt"
        torch.save({"model": model.model.state_dict()}, path)
        with pytest.raises(ModelError, match="does not record its architecture"):
            LOFOP(path)
        restored = Detector(TINY, checkpoint=path, device="cpu")
        assert torch.equal(
            restored.model.head.cls_pred.weight, model.model.head.cls_pred.weight
        )

    @staticmethod
    def test_training_checkpoints_carry_the_dataset_class_names(shapes, tmp_path):
        model = LOFOP(TINY, image_size=SIZE, device="cpu")
        seen = []
        model.add_callback("train.epoch_end", lambda event: seen.append(event["epoch"]))
        model.train(
            data={"format": "coco", "train": shapes / "ann.json",
                  "image_root": shapes / "images"},
            epochs=1, batch=2, imgsz=SIZE, workers=0, amp=False, project=tmp_path / "run",
        )
        assert seen == [0]
        assert model.class_names == ["box", "disc"]  # adopted from the dataset
        reloaded = LOFOP(tmp_path / "run" / "last.pt", device="cpu")
        assert reloaded.class_names == ["box", "disc"] and reloaded.image_size == SIZE

    @staticmethod
    def test_dataset_with_too_many_classes_is_rejected(shapes, tmp_path):
        config = json.loads(json.dumps(TINY))
        config["model"]["head"]["num_classes"] = 1
        model = LOFOP(config, image_size=SIZE, device="cpu")
        with pytest.raises(ModelError, match="more classes"):
            model.train(data_format="coco", train_source=shapes / "ann.json",
                        image_root=shapes / "images", epochs=1, workers=0,
                        checkpoint_dir=tmp_path)


class TestOnnxModel:
    @staticmethod
    def test_onnx_files_open_on_the_runtime_with_stored_names(exported):
        _, path = exported
        model = LOFOP(path)
        assert type(model) is OnnxModel and isinstance(model, LOFOP)
        assert model.class_names == NAMES and model.image_size == SIZE

    @staticmethod
    def test_predictions_match_the_pytorch_model(exported):
        detector, path = exported
        image = scene(120, 80)
        [torch_result] = detector.predict(image, conf=0.02)
        [onnx_result] = LOFOP(path).predict(image, conf=0.02)
        assert len(onnx_result) == len(torch_result) > 0
        assert onnx_result.names == torch_result.names
        for a, b in zip(onnx_result.boxes, torch_result.boxes):
            assert a == pytest.approx(b, abs=1e-3)
        assert onnx_result.orig_shape == torch_result.orig_shape == (80, 120)
        assert set(onnx_result.speed) == {"preprocess_ms", "inference_ms", "postprocess_ms"}

    @staticmethod
    def test_accepts_paths_arrays_and_streams(exported, tmp_path):
        numpy = pytest.importorskip("numpy")
        _, path = exported
        model = LOFOP(path, device="cpu")
        file = tmp_path / "frame.png"
        scene().save(file)
        array = numpy.asarray(scene())
        results = model.predict([file, array, scene()], conf=0.02)
        assert len(results) == 3
        assert results[0].source == str(file) and results[1].source is None
        assert results[0].boxes == results[1].boxes == results[2].boxes

    @staticmethod
    def test_pytorch_only_operations_explain_themselves(exported):
        model = LOFOP(exported[1])
        for call in (model.train, model.export, model.evaluate, model.fuse):
            with pytest.raises(LofopError, match="needs a PyTorch model"):
                call()

    @staticmethod
    def test_summary_lists_the_graph(exported, capsys):
        text = LOFOP(exported[1]).summary(ascii=False)
        assert text in capsys.readouterr().out
        lines = text.splitlines()
        assert lines[0].startswith(f'Model: "{exported[1].name}" (detect, input: (1, 3, ')
        assert lines[1].startswith("┏") and "┃ Layer (type)" in lines[2]
        assert any(line.startswith("│ images (Input)") and "(None, 3, " in line for line in lines)
        assert any(line.startswith("│ scores (Output)") for line in lines)
        assert " Trainable params: 0 (0.00 B)" in lines
        assert any(line.startswith(" Total params: ") for line in lines)
        assert "┏" not in LOFOP(exported[1]).summary(ascii=True)

    @staticmethod
    def test_rejects_nms_free_mode(exported):
        with pytest.raises(LofopError, match="nms_mode"):
            LOFOP(exported[1], nms_mode="free")

    @staticmethod
    def test_runs_without_torch(exported, tmp_path):
        # The deployment promise: LOFOP("x.onnx") needs no PyTorch at all.
        image = tmp_path / "img.png"
        scene().save(image)
        script = (
            "import sys\n"
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] == 'torch':\n"
            "            raise ImportError('torch blocked for this test')\n"
            "sys.meta_path.insert(0, Block())\n"
            "from lofop import LOFOP, Results\n"
            "import lofop.deploy.exporters, lofop.deploy.postprocess, lofop.api\n"
            f"model = LOFOP({str(exported[1])!r})\n"
            f"[result] = model.predict({str(image)!r}, conf={{'cat': 0.02, 'dog': 0.02}})\n"
            "assert isinstance(result, Results) and result.class_names == ['cat', 'dog']\n"
            "assert 'torch' not in sys.modules\n"
            "print('ok', len(result))\n"
        )
        run = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, check=False)
        assert run.returncode == 0, run.stderr
        assert run.stdout.startswith("ok")


class TestConfidence:
    @staticmethod
    def test_per_class_thresholds_by_name_and_index():
        model = stub(tiny())
        [result] = model.predict(scene(), conf={"cat": 0.5}, score_threshold=0.1)
        assert result.scores == pytest.approx([0.9, 0.4]) and result.names == ["cat", "dog"]
        [by_index] = model.predict(scene(), conf={1: 0.5}, score_threshold=0.1)
        assert by_index.names == ["cat", "cat"]

    @staticmethod
    def test_decode_threshold_is_the_lowest_needed():
        model = tiny()
        seen = []
        model.model.predict = lambda images: seen.append(model.model.score_threshold) or [
            {"boxes": torch.zeros((0, 4)), "scores": torch.zeros(0),
             "labels": torch.zeros(0, dtype=torch.long)}
        ]
        model.predict(scene(), conf={"cat": 0.3, "dog": 0.7}, score_threshold=0.5)
        model.predict(scene(), conf=0.6)
        assert seen == [0.3, 0.6]
        assert model.model.score_threshold == 0.01  # restored after each call

    @staticmethod
    def test_invalid_conf_is_rejected():
        model = tiny()
        with pytest.raises(LofopError, match="Unknown class"):
            model.predict(scene(), conf={"horse": 0.5})
        with pytest.raises(LofopError, match=r"\[0, 1\]"):
            model.predict(scene(), conf={"cat": 1.5})
        with pytest.raises(LofopError, match="not both"):
            model.predict(scene(), conf=0.3, score_threshold=0.4)

    @staticmethod
    def test_onnx_model_applies_per_class_thresholds(exported):
        model = LOFOP(exported[1])
        [everything] = model.predict(scene(), conf=0.02)
        [no_dogs] = model.predict(scene(), conf={"dog": 1.0}, score_threshold=0.02)
        assert no_dogs.names == [name for name in everything.names if name != "dog"]


class TestStreaming:
    @staticmethod
    def test_stream_is_lazy(tmp_path):
        model = stub(tiny())
        pulled = []

        def frames():
            for index in range(3):
                pulled.append(index)
                yield scene()

        stream = model.predict(frames(), stream=True)
        assert isinstance(stream, types.GeneratorType) and pulled == []
        next(stream)
        assert pulled == [0]
        assert len(list(stream)) == 2

    @staticmethod
    def test_folders_globs_and_batches(tmp_path):
        folder = tmp_path / "images"
        folder.mkdir()
        for name in ("b.png", "a.jpg", "notes.txt"):
            (folder / name).write_bytes(b"") if name.endswith(".txt") else scene().save(
                folder / name)
        model = stub(tiny())
        assert [r.source for r in model.predict(folder)] == [
            str(folder / "a.jpg"), str(folder / "b.png")]
        assert len(model.predict(str(folder / "*.png"))) == 1
        assert len(model.predict(torch.rand(4, 3, SIZE, SIZE))) == 4

    @staticmethod
    def test_save_names_files_after_their_source(tmp_path):
        folder = tmp_path / "in"
        folder.mkdir()
        scene().save(folder / "street.jpg")
        model = stub(tiny())
        out = tmp_path / "out"
        [first] = model.predict(folder, save=True, save_dir=out)
        [second] = model.predict(folder / "street.jpg", save=True, save_dir=out)
        assert first.save_path == out / "street.jpg"
        assert second.save_path == out / "street_1.jpg"

    @staticmethod
    def test_track_names_identities(tmp_path):
        model = stub(tiny())
        frames = list(model.track([scene()] * 4, confirm_after=2))
        assert frames[-1].tracker_ids and frames[-1].class_names == NAMES
        assert frames[-1].orig_shape == (64, 96)

    @staticmethod
    def test_sources_errors():
        with pytest.raises(LofopError, match="not found"):
            list(iter_sources("missing/file.png"))
        with pytest.raises(LofopError, match="Unsupported"):
            list(iter_sources(3.5))

    @staticmethod
    def test_video_without_opencv_explains(tmp_path):
        try:
            import cv2  # noqa: F401
        except ModuleNotFoundError:
            video = tmp_path / "clip.mp4"
            video.write_bytes(b"")
            with pytest.raises(LofopError, match="OpenCV"):
                list(iter_sources(video))
        else:
            pytest.skip("OpenCV is installed")


class TestCallbacks:
    @staticmethod
    def test_predict_events_in_order():
        model = stub(tiny())
        log = []
        for topic in ("predict.start", "predict.result", "predict.end"):
            model.add_callback(topic, lambda event: log.append(event.topic))
        model.predict([scene(), scene()])
        assert log == ["predict.start", "predict.result", "predict.result", "predict.end"]

    @staticmethod
    def test_events_still_reach_the_framework_bus():
        from lofop.registries import EVENTS

        first, second = stub(tiny()), stub(tiny())
        mine, framework = [], []
        first.add_callback("predict.result", lambda event: mine.append(1))
        subscription = EVENTS.subscribe("predict.result", lambda event: framework.append(1))
        try:
            first.predict(scene())
            second.predict(scene())
        finally:
            EVENTS.unsubscribe(subscription)
        assert mine == [1]          # a model's callbacks fire for that model only
        assert framework == [1, 1]  # framework-wide subscribers see every model

    @staticmethod
    def test_callback_must_be_callable():
        with pytest.raises(LofopError, match="callable"):
            tiny().add_callback("predict.end", None)


class TestTrainConfig:
    @staticmethod
    def test_defaults_match_the_trainer():
        trainer_defaults = {
            name: param.default for name, param in inspect.signature(Trainer).parameters.items()
            if param.default is not inspect.Parameter.empty
        }
        for name, value in TrainConfig().trainer_kwargs().items():
            assert trainer_defaults[name] == value, name

    @staticmethod
    def test_keywords_aliases_and_extras():
        base = TrainConfig(epochs=5)
        config = TrainConfig.from_kwargs(base, imgsz=320, batch=4, project="x", min_delta=0.1)
        assert (config.image_size, config.batch_size, config.checkpoint_dir) == (320, 4, "x")
        assert config.epochs == 5 and config.extra == {"min_delta": 0.1}
        assert base.image_size is None  # the base is not mutated
        assert config.trainer_kwargs()["min_delta"] == 0.1
        assert {f.name for f in dataclasses.fields(TrainConfig)} >= {"data", "epochs", "extra"}


class TestExporters:
    @staticmethod
    def test_builtin_formats_are_registered():
        assert {"onnx", "openvino", "litert", "tflite", "torch_export",
                "torchscript"} <= set(EXPORTERS)
        assert get_exporter("TFLITE").format == "litert"
        assert exporter_for_path("m.onnx") == "onnx"
        assert exporter_for_path("m.xml") == "openvino"
        assert exporter_for_path("m.bin") is None
        with pytest.raises(LofopError, match="Unknown export format"):
            get_exporter("bin")

    @staticmethod
    def test_unsupported_options_name_the_formats_that_have_them():
        with pytest.raises(LofopError, match="does not support half") as info:
            get_exporter("onnx").check(ExportConfig(half=True))
        assert info.value.context["formats_that_do"] == ["openvino"]
        with pytest.raises(LofopError, match="dynamic"):
            tiny().export("m.tflite", dynamic=True)
        with pytest.raises(LofopError, match="no registered format does"):
            tiny().export("m.xml", int8=True)

    @staticmethod
    def test_plugins_register_new_formats(tmp_path):
        calls = []

        class TextExporter(Exporter):
            format = "test-text"
            suffix = ".txt"
            supports_half = True

            def export(self, model, path, config, **metadata):
                calls.append((config.half, config.image_size, metadata["class_names"]))
                path.write_text(type(model).__name__)
                return path

        EXPORTERS.register(TextExporter, name="test-text", override=True)
        try:
            path = tiny().export(tmp_path / "m.txt", half=True)
            assert path.read_text() == "LofopDetect"
            assert calls == [(True, SIZE, NAMES)]
        finally:
            EXPORTERS._components.pop("test-text", None)

    @staticmethod
    def test_default_path_and_config_object(tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        model = tiny()
        path = model.export(config=ExportConfig(dynamic=True, verify=False))
        assert path == Path("runs/export/model.onnx") and path.is_file()

    @staticmethod
    def test_legacy_keywords_still_work(tmp_path):
        path = tiny().export(tmp_path / "m.onnx", opset=17, verify=False, image_size=SIZE)
        assert path.is_file()


class TestCliCheckpoints:
    @staticmethod
    def test_cli_training_checkpoints_reopen_with_lofop(shapes, tmp_path):
        import yaml

        from lofop.cli import main

        config = {
            **TINY,
            "data": {"format": "coco", "train_source": str(shapes / "ann.json"),
                     "image_root": str(shapes / "images"), "image_size": SIZE},
            "training": {"epochs": 1, "batch_size": 2, "workers": 0, "amp": False,
                         "device": "cpu", "checkpoint_dir": str(tmp_path / "run")},
        }
        path = tmp_path / "train.yaml"
        path.write_text(yaml.safe_dump(config))
        assert main(["train", "--config", str(path)]) == 0
        model = LOFOP(tmp_path / "run" / "last.pt", device="cpu")
        assert model.class_names == ["box", "disc"] and model.image_size == SIZE
