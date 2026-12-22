"""train() / evaluate() for the RT-DETR and RF-DETR adapters.

RT-DETR trains a tiny randomly initialised ``transformers`` model on the
synthetic shapes dataset; RF-DETR uses a stand-in with rfdetr's train()
interface, so no pretrained weights are downloaded.
"""

import json
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from test_adapters import FakeRF  # noqa: E402

from lofop import LOFOP  # noqa: E402
from lofop.cli import main as cli_main  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.models.adapter_training import (  # noqa: E402
    match_classes,
    retarget_rtdetr,
    write_rfdetr_dataset,
)


def tiny_rtdetr(names=("cat", "dog", "car")):
    config = transformers.RTDetrConfig(
        num_labels=len(names), id2label=dict(enumerate(names)),
        label2id={n: i for i, n in enumerate(names)},
        decoder_layers=1, encoder_layers=1, num_queries=20, use_pretrained_backbone=False,
        backbone_config=transformers.RTDetrResNetConfig(
            layer_type="basic", depths=[1, 1, 1, 1], hidden_sizes=[16, 32, 64, 128],
            embedding_size=16, out_features=["stage2", "stage3", "stage4"]),
        encoder_in_channels=[32, 64, 128], encoder_hidden_dim=64, d_model=64,
        decoder_in_channels=[64, 64, 64], encoder_ffn_dim=128, decoder_ffn_dim=128,
    )
    torch.manual_seed(0)
    return transformers.RTDetrForObjectDetection(config)


def rtdetr_adapter(names=("cat", "dog", "car")):
    processor = transformers.RTDetrImageProcessor(size={"height": 64, "width": 64})
    return LOFOP("rtdetr-l", hf_model=tiny_rtdetr(names), processor=processor, device="cpu")


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    root = tmp_path_factory.mktemp("shapes")
    train = generate_shapes_dataset(root / "train", num_images=8, image_size=64)
    val = generate_shapes_dataset(root / "val", num_images=4, image_size=64, seed=1)
    return train, val


# -- class matching ------------------------------------------------------------------


def test_match_classes_is_by_name_and_case_insensitive():
    assert match_classes(["person", "Car", "dog"], ["car", "truck", "PERSON"]) == {0: 2, 1: 0}
    assert match_classes(["a"], ["b"]) == {}


def test_match_classes_knows_the_voc_names_of_coco_classes():
    """The names in the RT-DETR and D-FINE checkpoints against COCO's own."""
    checkpoint = ["motorbike", "aeroplane", "sofa", "pottedplant", "diningtable", "tvmonitor"]
    coco = ["airplane", "motorcycle", "potted plant", "couch", "tv", "dining table"]
    assert match_classes(checkpoint, coco) == {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
    assert match_classes(coco, checkpoint) == {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
    # An exact name wins, and no dataset class is given twice.
    assert match_classes(["sofa", "couch"], ["couch"]) == {1: 0}
    assert match_classes(["sofa", "couch"], ["couch", "sofa"]) == {0: 1, 1: 0}
    assert match_classes(["", "person"], ["-", "person"]) == {1: 1}


def test_retarget_keeps_rows_of_shared_classes():
    model = tiny_rtdetr(("cat", "dog", "car"))
    same, kept = retarget_rtdetr(model, ["cat", "dog", "car"])
    assert same is model and kept == 3
    new, kept = retarget_rtdetr(model, ["horse", "dog"])
    assert kept == 1 and new.config.num_labels == 2
    assert new.config.id2label == {0: "horse", 1: "dog"}
    old_state, new_state = model.state_dict(), new.state_dict()
    for key in ("model.decoder.class_embed.0.weight", "model.enc_score_head.bias"):
        assert torch.equal(new_state[key][1], old_state[key][1])  # dog kept
        assert new_state[key].shape[0] == 2
    embed = "model.denoising_class_embed.weight"
    assert torch.equal(new_state[embed][2], old_state[embed][3])  # padding row
    box = "model.decoder.bbox_embed.0.layers.2.weight"
    assert torch.equal(new_state[box], old_state[box])  # class-free weights carried


def test_retarget_keeps_rows_across_voc_and_coco_names():
    model = tiny_rtdetr(("cat", "sofa", "tvmonitor"))
    new, kept = retarget_rtdetr(model, ["tv", "couch"])
    key = "model.decoder.class_embed.0.weight"
    assert kept == 2
    assert torch.equal(new.state_dict()[key], model.state_dict()[key][[2, 1]])


# -- RT-DETR training ------------------------------------------------------------------


def test_rtdetr_train_saves_reloadable_checkpoints(shapes, tmp_path):
    train, val = shapes
    model = rtdetr_adapter()
    seen = []
    for topic in ("train.start", "train.epoch_end", "checkpoint.saved", "train.end"):
        model.add_callback(topic, lambda event, topic=topic: seen.append(topic))
    metrics = model.train(train_data=train, val_data=val, epochs=2, batch_size=4,
                          workers=0, device="cpu", output_dir=tmp_path / "run")
    assert metrics is not None and 0.0 <= metrics.map50 <= 1.0
    assert model.class_names == ["box", "disc"] and model.hf_model.config.num_labels == 2
    assert seen[0] == "train.start" and seen[-1] == "train.end"
    assert seen.count("train.epoch_end") == 2
    for folder in ("best", "last"):
        assert (tmp_path / "run" / folder / "config.json").exists()
        assert (tmp_path / "run" / folder / "preprocessor_config.json").exists()
    record = json.loads((tmp_path / "run" / "best" / "lofop.json").read_text())
    assert record["class_names"] == ["box", "disc"] and record["image_size"] == 64
    reloaded = LOFOP("rtdetr-l", weights=tmp_path / "run" / "best", device="cpu")
    assert reloaded.class_names == ["box", "disc"] and reloaded.image_size == 64
    [result] = reloaded.predict(str(val.image_path(val.samples[0])), conf=0.0)
    assert set(result.names) <= {"box", "disc"}


def test_rtdetr_eval_interval(shapes, tmp_path, monkeypatch):
    """Skipped epochs report no metrics, are never the best, and the last one counts."""
    from lofop.models import adapter_training
    from lofop.training import DetectionMetrics

    scores = iter([0.3, 0.2, 0.1])
    monkeypatch.setattr(adapter_training, "evaluate_adapter", lambda *_, **__:
                        DetectionMetrics(0.0, next(scores), 0.0, 0.0, {}))
    train, val = shapes
    model = rtdetr_adapter()
    epochs, saved = [], []
    model.add_callback("train.epoch_end", lambda event: epochs.append(
        event["metrics"] and event["metrics"]["map50_95"]))
    model.add_callback("checkpoint.saved", lambda event: saved.append(event["epoch"]))
    metrics = model.train(train_data=train, val_data=val, epochs=5, eval_interval=2,
                          batch_size=8, workers=0, device="cpu", output_dir=tmp_path / "run")
    assert epochs == [None, 0.3, None, 0.2, 0.1] and saved == [1]
    assert metrics.map50_95 == 0.3
    with pytest.raises(LofopError, match="eval_interval"):
        model.train(train_data=train, device="cpu", eval_interval=0)


def test_rtdetr_training_reduces_the_loss(shapes, tmp_path):
    train, _ = shapes
    model = rtdetr_adapter(("box", "disc"))
    losses = []
    model.add_callback("train.epoch_end", lambda event: losses.append(event["loss"]))
    model.train(train_data=train, epochs=6, batch_size=4, lr=1e-3, lr_backbone=1e-3,
                workers=0, device="cpu", output_dir=tmp_path / "run")
    assert losses[-1] < losses[0]


def test_stop_training_ends_after_the_current_batch(shapes, tmp_path):
    train, val = shapes
    model = rtdetr_adapter()
    batches = []

    def stop(event):
        batches.append(event["batch"])
        model.stop_training()

    model.add_callback("train.batch_end", stop)
    stopped = []
    model.add_callback("train.stopped", lambda event: stopped.append(event["epoch"]))
    model.train(train_data=train, val_data=val, epochs=5, batch_size=2, workers=0,
                device="cpu", output_dir=tmp_path / "run")
    assert batches == [0] and stopped == [0]


def test_training_needs_cuda_unless_cpu_is_explicit(shapes, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = rtdetr_adapter()
    with pytest.raises(LofopError, match="device='cpu'"):
        model.train(train_data=shapes[0], epochs=1)
    with pytest.raises(LofopError, match="CUDA is not available"):
        model.train(train_data=shapes[0], epochs=1, device="cuda")


def test_rtdetr_train_rejects_bad_options(shapes):
    model = rtdetr_adapter()
    with pytest.raises(LofopError, match="multiple of 32"):
        model.train(train_data=shapes[0], device="cpu", imgsz=100)
    with pytest.raises(LofopError, match="Unknown train"):
        model.train(train_data=shapes[0], device="cpu", mosaic=True)
    with pytest.raises(LofopError, match="at least 1"):
        model.train(train_data=shapes[0], device="cpu", epochs=0)
    with pytest.raises(LofopError, match="needs data="):
        model.train(device="cpu")


# -- evaluation ------------------------------------------------------------------------


def test_evaluate_scores_by_class_name(shapes):
    _, val = shapes
    model = LOFOP("rfdetr-nano", rf_model=FakeRF(), device="cpu")
    with pytest.raises(LofopError, match="knows none of the dataset's classes"):
        model.evaluate(val)
    model.class_names = ["disc", "box"]  # the stand-in's ids 0/1, in a different order
    metrics = model.evaluate(val, verbose=False)
    assert set(metrics.per_class_ap50) <= {0, 1}
    assert 0.0 <= metrics.map50_95 <= metrics.map50 <= 1.0
    with pytest.raises(LofopError, match="needs data="):
        model.evaluate()


def test_evaluate_matches_a_perfect_predictor(shapes):
    """A model that returns the ground truth scores mAP 1.0."""
    _, val = shapes
    model = LOFOP("rfdetr-nano", rf_model=FakeRF(), device="cpu")
    model.class_names = ["box", "disc"]
    truth = {str(val.image_path(s)): s for s in val.samples}
    index = val.category_index()

    def predict(source, conf=None):
        sample = truth[source]
        boxes = [list(a.bbox) for a in sample.annotations]
        return [types.SimpleNamespace(
            boxes=boxes, scores=[0.9] * len(boxes),
            labels=[index[a.category_id] for a in sample.annotations])]

    model.predict = predict
    metrics = model.evaluate(val, verbose=False)
    assert metrics.map50 == pytest.approx(1.0) and metrics.map50_95 == pytest.approx(1.0)


# -- RF-DETR training ------------------------------------------------------------------


class TrainableRF(FakeRF):
    def __init__(self):
        super().__init__()
        self.trained = None

    def train(self, **options):
        self.trained = options
        self.class_names = list(options["class_names"])


def test_rfdetr_train_writes_its_dataset_and_adopts_the_classes(shapes, tmp_path):
    train, val = shapes
    rf = TrainableRF()
    model = LOFOP("rfdetr-nano", rf_model=rf, device="cpu")
    metrics = model.train(train_data=train, val_data=val, epochs=3, batch_size=2, workers=0,
                          device="cpu", output_dir=tmp_path / "run", imgsz=384,
                          tensorboard=False)
    options = rf.trained
    assert options["epochs"] == 3 and options["batch_size"] == 2
    assert options["device"] == "cpu" and options["resolution"] == 384
    assert options["tensorboard"] is False and options["class_names"] == ["box", "disc"]
    root = Path(options["dataset_dir"])
    for folder in ("train", "valid", "test"):
        coco = json.loads((root / folder / "_annotations.coco.json").read_text())
        assert [c["name"] for c in coco["categories"]] == ["box", "disc"]
        assert all(Path(image["file_name"]).is_absolute() for image in coco["images"])
        assert all(Path(image["file_name"]).exists() for image in coco["images"])
    assert model.class_names == ["box", "disc"] and metrics is not None


def test_rfdetr_train_needs_a_val_split(shapes, tmp_path):
    model = LOFOP("rfdetr-nano", rf_model=TrainableRF(), device="cpu")
    with pytest.raises(LofopError, match="val split"):
        model.train(train_data=shapes[0], device="cpu", output_dir=tmp_path)


def test_rfdetr_segmentation_needs_polygons(shapes, tmp_path):
    train, val = shapes
    with pytest.raises(LofopError, match="polygon masks"):
        write_rfdetr_dataset(train, val, tmp_path, segment=True)


# -- CLI -------------------------------------------------------------------------------


def test_cli_train_and_evaluate_need_a_model(capsys):
    assert cli_main(["evaluate", "--data", "coco128"]) != 0
    assert "--model" in capsys.readouterr().err
    assert cli_main(["train"]) != 0
    assert "--config" in capsys.readouterr().err
    assert cli_main(["train", "--model", "lofop-n", "--data", "x.yaml"]) != 0
    assert "RT-DETR / RF-DETR" in capsys.readouterr().err
