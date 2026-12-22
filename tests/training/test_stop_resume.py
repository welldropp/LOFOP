"""Stopping and resuming training: the resumed run equals an uninterrupted one.

Also covers the per-batch ``train.batch_end`` event, the target / loss hooks,
and ``Detector.stop_training`` / ``train(resume=...)``.
"""

import threading

import pytest

torch = pytest.importorskip("torch")

from lofop.core.events import EventBus  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.models import ApexHead, DeltaFusion, LofopDetect, RidgeNet  # noqa: E402
from lofop.training import DetectionTorchDataset, Trainer  # noqa: E402


def tiny_model():
    torch.manual_seed(0)
    backbone = RidgeNet(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1))
    neck = DeltaFusion(in_channels=backbone.out_channels, width=32)
    head = ApexHead(num_classes=2, width=32, num_convs=1)
    return LofopDetect(backbone, neck, head, score_threshold=0.05)


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    root = tmp_path_factory.mktemp("shapes_resume")
    return generate_shapes_dataset(root / "train", num_images=16, image_size=64, seed=3)


@pytest.fixture
def train_ds(shapes):
    # No augmentation: every batch is a pure function of the sample order,
    # so two runs that see the same order must end with the same weights.
    return DetectionTorchDataset(shapes, image_size=64, augment=False)


def make_trainer(train_ds, directory, bus=None, **kwargs):
    options = dict(epochs=3, batch_size=4, lr=0.02, warmup_epochs=1.0, workers=0,
                   device="cpu", seed=7, events=bus or EventBus(),
                   checkpoint_dir=directory)
    options.update(kwargs)
    return Trainer(tiny_model(), train_ds, **options)


def stop_after(bus, trainer, topic, count, *, immediate):
    seen = {"n": 0}

    def handler(event):
        seen["n"] += 1
        if seen["n"] == count:
            trainer.request_stop(immediate=immediate)

    bus.subscribe(topic, handler)


def assert_same_weights(a, b):
    left, right = a.state_dict(), b.state_dict()
    assert left.keys() == right.keys()
    for key in left:
        assert torch.allclose(left[key].float(), right[key].float(), atol=1e-6), key


@pytest.mark.parametrize("immediate, topic, count", [
    (False, "train.epoch_end", 1),   # stop after epoch 0
    (True, "train.batch_end", 6),    # stop mid-epoch 1 (4 batches per epoch)
])
def test_resumed_run_matches_uninterrupted_run(train_ds, tmp_path, immediate, topic, count):
    reference = make_trainer(train_ds, tmp_path / "reference")
    reference.fit()

    bus = EventBus()
    stopped = []
    bus.subscribe("train.stopped", lambda event: stopped.append(dict(event.payload)))
    first = make_trainer(train_ds, tmp_path / "run", bus=bus)
    stop_after(bus, first, topic, count, immediate=immediate)
    first.fit()
    assert first.stopped and len(stopped) == 1
    expected_next = 2 if immediate else 0
    assert stopped[0]["next_batch"] == expected_next

    second = make_trainer(train_ds, tmp_path / "run", seed=999)  # seed comes from the checkpoint
    epoch = second.resume()
    assert (epoch, second.start_batch) == ((1, 2) if immediate else (1, 0))
    assert second.seed == 7
    second.fit()
    assert not second.stopped
    assert_same_weights(second.model, reference.model)
    assert_same_weights(second.ema.module, reference.ema.module)
    assert second.scheduler.last_epoch == reference.scheduler.last_epoch


def test_checkpoint_holds_schedule_and_position(train_ds, tmp_path):
    trainer = make_trainer(train_ds, tmp_path / "run", epochs=1)
    trainer.fit()
    payload = torch.load(tmp_path / "run" / "last.pt", weights_only=True)
    assert payload["scheduler"]["last_epoch"] == 4
    assert payload["trainer"]["next_batch"] == 0
    assert payload["trainer"]["seed"] == 7
    assert "scaler" not in payload  # AMP is off on the CPU


def test_stop_on_the_last_epoch_is_a_normal_finish(train_ds, tmp_path):
    bus = EventBus()
    trainer = make_trainer(train_ds, tmp_path / "run", bus=bus, epochs=1)
    trainer.request_stop()
    trainer.fit()
    assert not trainer.stopped


def test_batch_end_event_reports_every_batch(train_ds, tmp_path):
    bus = EventBus()
    events = []
    bus.subscribe("train.batch_end", lambda event: events.append(dict(event.payload)))
    make_trainer(train_ds, tmp_path / "run", bus=bus, epochs=2).fit()
    assert len(events) == 8
    assert [e["batch"] for e in events[:4]] == [0, 1, 2, 3]
    first = events[0]
    assert first["batches"] == 4 and first["images"] == 4
    assert {"total", "cls", "box"} <= set(first["losses"])
    assert first["lr"] > 0 and first["seconds"] >= 0 and first["memory_mb"] is None


def test_hooks_rewrite_targets_and_add_losses(train_ds, tmp_path):
    calls = {"targets": 0, "loss": 0}

    def target_hook(images, targets):
        calls["targets"] += 1
        assert images.shape[0] == len(targets)
        return targets

    def loss_hook(model, images, targets, losses):
        calls["loss"] += 1
        extra = 0.0 * sum(p.sum() for p in model.parameters())
        losses["distill"] = extra + 0.5
        losses["total"] = losses["total"] + losses["distill"]
        return losses

    bus = EventBus()
    totals = []
    bus.subscribe("train.batch_end", lambda event: totals.append(event["losses"]))
    make_trainer(train_ds, tmp_path / "run", bus=bus, epochs=1,
                 target_hook=target_hook, loss_hook=loss_hook).fit()
    assert calls == {"targets": 4, "loss": 4}
    assert all(abs(t["distill"] - 0.5) < 1e-6 for t in totals)


def test_old_checkpoints_still_resume(train_ds, tmp_path):
    trainer = make_trainer(train_ds, tmp_path / "run", epochs=2)
    trainer.fit()
    path = tmp_path / "run" / "last.pt"
    payload = torch.load(path, weights_only=True)
    for key in ("scheduler", "trainer"):
        payload.pop(key)
    torch.save(payload, path)
    again = make_trainer(train_ds, tmp_path / "run", epochs=3)
    assert again.resume() == 2 and again.start_batch == 0


@pytest.mark.parametrize("name", ["lofop-n", "lf-detr-n"])
def test_detector_stop_training_and_resume(shapes, tmp_path, name):
    from lofop import LOFOP

    model = LOFOP(name, num_classes=2, image_size=64, device="cpu")
    model.stop_training()  # nothing running: ignored
    options = dict(train_data=shapes, epochs=3, batch_size=4, workers=0,
                   checkpoint_dir=tmp_path / "run")

    def stop_when_first_epoch_ends(event):
        threading.Thread(target=model.stop_training).start()

    sub = model.events.subscribe("train.epoch_end", stop_when_first_epoch_ends, once=True)
    model.train(**options)
    assert model.trainer.stopped
    payload = torch.load(tmp_path / "run" / "last.pt", weights_only=False)
    assert payload["epoch"] in (0, 1)
    model.events.unsubscribe(sub)

    resumed = LOFOP(name, num_classes=2, image_size=64, device="cpu")
    resumed.train(**options, resume=True)
    assert resumed.trainer.start_epoch == payload["epoch"] + 1
    assert not resumed.trainer.stopped
    assert torch.load(tmp_path / "run" / "last.pt", weights_only=False)["epoch"] == 2
