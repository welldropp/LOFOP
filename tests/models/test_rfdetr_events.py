"""RF-DETR training on the LOFOP event bus: epochs, checkpoints, stopping.

The runs are real rfdetr runs with random weights, on the CPU.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
rfdetr = pytest.importorskip("rfdetr")
lightning = pytest.importorskip("pytorch_lightning")

from test_adapter_training import TrainableRF  # noqa: E402

from lofop import LOFOP  # noqa: E402
from lofop.core.events import EventBus  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.data import save_dataset  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.mlops import load_run, track  # noqa: E402
from lofop.mlops.lightning import active_callbacks, can_follow, follow  # noqa: E402
from lofop.models import adapter_training  # noqa: E402

TOPICS = ("train.start", "train.epoch_end", "checkpoint.saved", "train.stopped", "train.end")


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    root = tmp_path_factory.mktemp("shapes")
    return (generate_shapes_dataset(root / "train", num_images=4, image_size=64),
            generate_shapes_dataset(root / "val", num_images=2, image_size=64, seed=1))


# -- a plain Lightning run -----------------------------------------------------------


class Line(lightning.LightningModule):
    """Fits a line; logs a loss and a validation score, as rfdetr does."""

    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1)

    def training_step(self, batch, _):
        loss = self.layer(batch[0]).square().mean()
        self.log("train/loss", loss, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, _):
        self.log("val/score", 0.5 + self.current_epoch / 10)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)

    def loader(self):
        return torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(torch.ones(8, 1)), batch_size=2)

    train_dataloader = val_dataloader = loader


def fit(tmp_path, stop=lambda seen: False, epochs=2, **options):
    events, seen = EventBus(), []
    for topic in (*TOPICS, "train.batch_end"):
        events.subscribe(topic, lambda event, topic=topic: seen.append((topic, event)))
    with follow(events, output_dir=tmp_path, metric_names={"map50": "val/score", "f1": "val/f1"},
                stop_requested=lambda: stop(seen)) as follower:
        checkpoints = lightning.callbacks.ModelCheckpoint(
            dirpath=tmp_path, save_last=True, every_n_epochs=1)
        lightning.Trainer(max_epochs=epochs, accelerator="cpu", logger=False,
                          enable_progress_bar=False, enable_model_summary=False,
                          callbacks=[checkpoints], **options).fit(Line())
    follower.report_checkpoints()
    return follower, seen


def test_lightning_finds_the_callback_only_while_a_run_is_followed(tmp_path):
    assert can_follow()  # the package's entry point is installed
    assert active_callbacks() == []
    with follow(EventBus(), output_dir=tmp_path, metric_names={},
                stop_requested=lambda: False) as follower:
        assert active_callbacks() == [follower]
    assert active_callbacks() == []
    trainer = lightning.Trainer(accelerator="cpu", logger=False, enable_checkpointing=False,
                                enable_progress_bar=False)
    assert not any("lofop" in type(callback).__module__ for callback in trainer.callbacks)


def test_epochs_batches_and_checkpoints_are_reported(tmp_path):
    follower, seen = fit(tmp_path)
    assert follower.attached and not follower.stopped
    epochs = [event for topic, event in seen if topic == "train.epoch_end"]
    assert [event["epoch"] for event in epochs] == [0, 1]
    assert [event["metrics"] for event in epochs] == [
        {"map50": pytest.approx(0.5)}, {"map50": pytest.approx(0.6)}]
    assert epochs[1]["loss"] < epochs[0]["loss"]
    batches = [event for topic, event in seen if topic == "train.batch_end"]
    assert [(event["epoch"], event["batch"]) for event in batches] == [
        (epoch, batch) for epoch in range(2) for batch in range(4)]
    assert all(event["batches"] == 4 and event["loss"] > 0 for event in batches)
    saved = [(Path(event["path"]).name, event["epoch"]) for topic, event in seen
             if topic == "checkpoint.saved"]
    assert saved.count(("last.ckpt", 0)) == saved.count(("last.ckpt", 1)) == 1


def test_an_epoch_without_validation_reports_no_metrics(tmp_path):
    _, seen = fit(tmp_path, epochs=3, check_val_every_n_epoch=3)
    metrics = [event["metrics"] for topic, event in seen if topic == "train.epoch_end"]
    assert metrics == [None, None, {"map50": pytest.approx(0.7)}]


def test_a_stop_request_ends_the_run_after_the_batch(tmp_path):
    def after_the_sixth_batch(seen):
        return sum(topic == "train.batch_end" for topic, _ in seen) >= 6

    follower, seen = fit(tmp_path, after_the_sixth_batch, epochs=5)
    assert follower.stopped and follower.epoch == 1
    assert sum(topic == "train.batch_end" for topic, _ in seen) == 6
    assert [event["epoch"] for topic, event in seen if topic == "train.epoch_end"] == [0, 1]


# -- rfdetr itself -------------------------------------------------------------------


def test_an_rfdetr_run_is_recorded_and_can_be_stopped(shapes, tmp_path):
    train, val = shapes
    model = LOFOP("rfdetr-nano", device="cpu", rf_model=rfdetr.RFDETRNano(
        pretrain_weights=None, num_classes=2, resolution=64, dec_layers=1, device="cpu"))
    seen = []
    for topic in TOPICS:
        model.events.subscribe(topic, lambda event, topic=topic: seen.append((topic, event)))
    model.events.subscribe(
        "train.batch_end", lambda event: model.stop_training() if event["epoch"] == 1 else None)
    with track(tmp_path / "runs", events=model.events) as run:
        metrics = model.train(train_data=train, val_data=val, epochs=4, batch_size=2, workers=0,
                              device="cpu", output_dir=tmp_path / "out", progress_bar=None,
                              tensorboard=False)
    record, history = load_run(tmp_path / "runs", run.record.run_id)
    assert record["status"] == "completed" and record["epochs_planned"] == 4
    assert [entry["epoch"] for entry in history] == [1, 2]  # stopped in the second of four
    assert all(entry["loss"] > 0 and 0 <= entry["map50"] <= 1 for entry in history)
    names = {Path(path).name for path in record["checkpoints"]}
    assert {"last.ckpt", "checkpoint_best_total.pth"} <= names
    assert all(Path(path).exists() for path in record["checkpoints"])
    topics = [topic for topic, _ in seen]
    assert topics[0] == "train.start" and topics[-2:] == ["train.stopped", "train.end"]
    assert metrics is not None and model.class_names == ["box", "disc"]


def test_a_stopped_rfdetr_run_resumes(shapes, tmp_path):
    options = {"train_data": shapes[0], "val_data": shapes[1], "epochs": 2, "batch_size": 4,
               "workers": 0, "device": "cpu", "output_dir": tmp_path, "progress_bar": None,
               "tensorboard": False}
    reported = []
    for resume in (None, str(tmp_path / "last.ckpt")):
        model = LOFOP("rfdetr-nano", device="cpu", rf_model=rfdetr.RFDETRNano(
            pretrain_weights=None, num_classes=2, resolution=64, dec_layers=1, device="cpu"))
        model.events.subscribe("train.epoch_end", lambda event: reported.append(event["epoch"]))
        if resume is None:
            model.events.subscribe("train.batch_end", lambda event, m=model: m.stop_training())
        model.train(**options, resume=resume)
    assert reported == [0, 1]  # one epoch each: the second run went on after the first


TWO_PROCESSES = """
import os, sys
import rfdetr
from lofop import LOFOP
from lofop.data import load_dataset
if __name__ == "__main__":
    root = sys.argv[1]
    data = load_dataset("coco", f"{root}/data.json", image_root=f"{root}/images")
    model = LOFOP("rfdetr-nano", device="cpu", rf_model=rfdetr.RFDETRNano(
        pretrain_weights=None, num_classes=2, resolution=64, dec_layers=1, device="cpu"))
    epochs = []
    model.events.subscribe("train.epoch_end", lambda event: epochs.append(event["epoch"]))
    model.train(train_data=data, val_data=data, epochs=1, batch_size=2, workers=0, device="cpu",
                output_dir=f"{root}/out", progress_bar=None, tensorboard=False,
                devices=2, strategy="ddp")
    import torch.distributed as dist
    with open(f"{root}/rank{os.environ.get('LOCAL_RANK', 0)}.txt", "w") as file:
        file.write(f"{dist.get_world_size()} {epochs}")
"""


def test_rfdetr_trains_in_two_processes_and_reports_once(tmp_path):
    data = generate_shapes_dataset(tmp_path / "images", num_images=4, image_size=64)
    save_dataset(data, "coco", tmp_path / "data.json")
    script = tmp_path / "train.py"
    script.write_text(TWO_PROCESSES)
    done = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True,
                          text=True, timeout=300, env={**os.environ, "OMP_NUM_THREADS": "1"})
    assert done.returncode == 0, done.stderr[-2000:]
    assert (tmp_path / "rank0.txt").read_text() == "2 [0]"
    assert (tmp_path / "rank1.txt").read_text() == "2 []"  # the main process tells


# -- when rfdetr cannot be followed --------------------------------------------------


def test_stopping_says_so_when_the_run_cannot_be_reached(shapes, tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(adapter_training, "rfdetr_unfollowed", lambda: "rfdetr is too old")
    errors = []

    class Running(TrainableRF):
        def train(self, **options):
            with pytest.raises(LofopError, match="cannot stop .* rfdetr is too old") as error:
                model.stop_training()
            errors.append(error)
            super().train(**options)

    model = LOFOP("rfdetr-nano", rf_model=Running(), device="cpu")
    with caplog.at_level("WARNING", logger="lofop"):
        model.train(train_data=shapes[0], val_data=shapes[1], epochs=1, device="cpu",
                    output_dir=tmp_path)
    assert len(errors) == 1
    assert "reported no epochs" in caplog.text and "rfdetr is too old" in caplog.text


@pytest.mark.parametrize(("release", "reason"), [("1.5.2", "1.6"), ("1.13.2", None)])
def test_rfdetr_releases_before_the_lightning_trainer_are_named(monkeypatch, release, reason):
    monkeypatch.setattr("importlib.metadata.version", lambda name: release)
    found = adapter_training.rfdetr_unfollowed()
    assert found is None if reason is None else reason in found
