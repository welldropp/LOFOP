"""Fast validation: vectorised matching, loader workers, eval_interval, patient ranks.

None of it may change a result, so the matching is held against a plain
loop-by-loop evaluator, bit for bit.
"""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from lofop import Detector  # noqa: E402
from lofop.core.events import EventBus  # noqa: E402
from lofop.data import save_dataset  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.models import adapter_training  # noqa: E402
from lofop.models.losses import pairwise_iou  # noqa: E402
from lofop.training import (  # noqa: E402
    DetectionMetrics,
    DetectionTorchDataset,
    Trainer,
    evaluate_detections,
    torch_data,
)

# -- the matching, written as plainly as possible ------------------------------------


def crowd_share(box, crowds):
    if not len(crowds):
        return 0.0
    box, crowds = box.double(), crowds.double()
    inside = (torch.minimum(box[2:], crowds[:, 2:]) - torch.maximum(box[:2], crowds[:, :2]))
    area = (box[2:] - box[:2]).clamp(min=0).prod()
    return float((inside.clamp(min=0).prod(dim=1) / area.clamp(min=1e-12)).max())


def greedy(ious, threshold):
    """The object each detection takes (or None); detections come best first."""
    taken = []
    for row in ious:
        best, at = threshold, None
        for index, iou in enumerate(row):
            if index not in taken and float(iou) >= best:
                best, at = float(iou), index
        taken.append(at)
    return taken


def plain_ap(predictions, targets, label, threshold):
    scored, total = [], 0
    for found, target in zip(predictions, targets):
        objects = target["boxes"][target["labels"] == label]
        crowds = target.get("crowd_boxes", torch.zeros(0, 4))
        crowds = crowds[target["crowd_labels"] == label] if len(crowds) else crowds
        total += len(objects)
        of_class = found["labels"] == label
        order = found["scores"][of_class].argsort(descending=True, stable=True)
        boxes, scores = found["boxes"][of_class][order], found["scores"][of_class][order]
        for box, score, at in zip(boxes, scores.tolist(), greedy(
                pairwise_iou(boxes.double(), objects.double()), threshold)):
            if at is not None or crowd_share(box, crowds) < threshold:
                scored.append((score, at is not None))
    scored.sort(key=lambda pair: -pair[0])
    precisions, recalls, hits = [], [], 0
    for count, (_, right) in enumerate(scored, 1):
        hits += right
        precisions.append(hits / count)
        recalls.append(hits / total)
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])
    area = 0.0
    for point in range(101):
        reached = [p for p, r in zip(precisions, recalls) if r >= point * 0.01]
        area += reached[0] if reached else 0.0
    return area / 101.0


def plain_confusion(predictions, targets, classes, confidence):
    size = len(classes)
    matrix = [[0] * (size + 1) for _ in range(size + 1)]
    for found, target in zip(predictions, targets):
        keep = found["scores"] >= confidence
        order = found["scores"][keep].argsort(descending=True, stable=True)
        boxes, labels = found["boxes"][keep][order], found["labels"][keep][order].tolist()
        truth = target["labels"].tolist()
        taken = greedy(pairwise_iou(boxes, target["boxes"]), 0.5)
        for box, label, at in zip(boxes, labels, taken):
            crowds = target.get("crowd_boxes", torch.zeros(0, 4))
            crowds = crowds[target["crowd_labels"] == label] if len(crowds) else crowds
            if at is not None:
                matrix[classes.index(truth[at])][classes.index(label)] += 1
            elif crowd_share(box, crowds) < 0.5:
                matrix[size][classes.index(label)] += 1
        for index, label in enumerate(truth):
            if index not in taken:
                matrix[classes.index(label)][size] += 1
    return matrix


def made_up(seed, images, classes, detections, crowds):
    """Objects with noisy, doubled and stray detections; scores repeat."""
    rng = torch.Generator().manual_seed(seed)

    def boxes(count, low, high):
        corner = torch.rand(count, 2, generator=rng) * 80
        return torch.cat([corner, corner + low + torch.rand(count, 2, generator=rng) * high], 1)

    predictions, targets = [], []
    for _ in range(images):
        count = int(torch.randint(0, 7, (1,), generator=rng))
        objects = boxes(count, 8, 40)
        labels = torch.randint(0, classes, (count,), generator=rng)
        target = {"boxes": objects, "labels": labels}
        if crowds and count > 1:
            target["crowd_boxes"], target["crowd_labels"] = boxes(2, 30, 40), labels[:2]
        near = torch.arange(count).repeat(3)
        found = torch.cat([objects[near] + torch.randn(len(near), 4, generator=rng) * 2.5,
                           objects, boxes(detections, 4, 50)])
        scores = torch.randint(1, 20, (len(found),), generator=rng) / 20
        targets.append(target)
        predictions.append({"boxes": found, "scores": scores, "labels": torch.cat([
            labels[near], labels, torch.randint(0, classes + 1, (detections,), generator=rng)])})
    return predictions, targets


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("crowds", [False, True])
def test_the_vectorised_matching_changes_nothing(seed, crowds):
    predictions, targets = made_up(seed, images=1 + seed, classes=1 + seed % 3,
                                   detections=6 * (seed % 4), crowds=crowds)
    metrics = evaluate_detections(predictions, targets)
    labels = sorted({c for t in targets for c in t["labels"].tolist()})
    aps = [[plain_ap(predictions, targets, c, t) for c in labels]
           for t in [0.5 + i * ((0.95 - 0.5) / 9) for i in range(9)] + [0.95]]
    assert metrics.per_class_ap50 == dict(zip(labels, aps[0]))
    flat = [ap for row in aps for ap in row]
    assert metrics.map50_95 == (sum(flat) / len(flat) if flat else 0.0)
    assert metrics.map75 == (sum(aps[5]) / len(labels) if labels else None)
    seen = sorted({c for p in predictions for c in p["labels"].tolist()} | set(labels))
    assert metrics.confusion_classes == [*seen, -1]
    assert metrics.confusion_matrix == plain_confusion(predictions, targets, seen, 0.25)


def test_a_large_validation_set_is_quick():
    """Minutes with a loop over images, classes and thresholds; about a second now."""
    import time

    rng = torch.Generator().manual_seed(0)
    corner = torch.rand(1500, 100, 2, generator=rng) * 500
    boxes = torch.cat([corner, corner + 20 + torch.rand(1500, 100, 2, generator=rng) * 90], 2)
    labels = torch.randint(0, 80, (1500, 100), generator=rng)
    scores = torch.rand(1500, 100, generator=rng)
    start = time.perf_counter()
    metrics = evaluate_detections(
        [{"boxes": b, "scores": s, "labels": c} for b, s, c in zip(boxes, scores, labels)],
        [{"boxes": b[:7] + 2, "labels": c[:7]} for b, c in zip(boxes, labels)])
    assert metrics.recall > 0.7
    assert time.perf_counter() - start < 15


# -- loader workers ------------------------------------------------------------------


@pytest.fixture
def loaders(monkeypatch):
    """The worker counts of every evaluation loader that is built."""
    from torch.utils import data

    seen, original = [], data.DataLoader

    def spy(*args, **kwargs):
        seen.append(kwargs.get("num_workers", 0))
        return original(*args, **kwargs)

    monkeypatch.setattr(data, "DataLoader", spy)
    return seen


@pytest.fixture(scope="module")
def shapes(tmp_path_factory):
    return generate_shapes_dataset(tmp_path_factory.mktemp("shapes"), num_images=10,
                                   image_size=64, seed=1)


@pytest.mark.parametrize("protocol", ["lofop", "coco"])
def test_workers_do_not_change_the_result(shapes, loaders, protocol):
    torch.manual_seed(0)
    detector = Detector("lofop-n", num_classes=2, image_size=64, device="cpu")
    alone, helped = (detector.evaluate(shapes, conf=0.0, verbose=False, protocol=protocol,
                                       workers=workers, batch_size=4) for workers in (0, 2))
    assert loaders == [0, 2] and alone == helped


def test_adapters_read_images_ahead(shapes, loaders):
    class Adapter:
        name, class_names = "fake", [c.name for c in shapes.categories]
        seen = []

        def predict(self, image, conf):
            from lofop.deploy.postprocess import as_pil_image

            image = as_pil_image(image)
            self.seen.append(image.tobytes())
            level = image.getpixel((32, 32))[0]
            return [SimpleNamespace(boxes=[[0, 0, level, 40]], scores=[level / 255], labels=[0])]

    results = [adapter_training.evaluate_adapter(Adapter(), shapes, verbose=False, workers=w)
               for w in (0, 2)]
    assert loaders == [2] and results[0] == results[1]
    assert Adapter.seen[:10] == Adapter.seen[10:]


def test_the_default_number_of_workers(monkeypatch):
    import multiprocessing
    import shutil

    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(multiprocessing, "get_start_method", lambda *_: "fork")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=8 << 30))
    assert torch_data.evaluation_workers(5000, 8, 640) == 4
    assert torch_data.evaluation_workers(63, 8, 640) == 0  # not worth it
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=64 << 20))
    assert torch_data.evaluation_workers(5000, 8, 640) == 0  # a default container
    monkeypatch.setattr(shutil, "disk_usage", lambda _: SimpleNamespace(free=8 << 30))
    monkeypatch.setattr(multiprocessing, "get_start_method", lambda *_: "spawn")
    assert torch_data.evaluation_workers(5000, 8, 640) == 0


def test_the_trainer_evaluates_with_its_workers(shapes, tmp_path, monkeypatch):
    from lofop.training import trainer as module

    seen, original = [], module.DataLoader
    monkeypatch.setattr(module, "DataLoader", lambda *a, **k: (
        seen.append(k["num_workers"]), original(*a, **k))[1])
    data = DetectionTorchDataset(shapes, image_size=64)
    model = Detector("lofop-n", num_classes=2, image_size=64, device="cpu").model
    trainer = Trainer(model, data, data, epochs=1, workers=2, device="cpu",
                      checkpoint_dir=tmp_path)
    with_workers = trainer.evaluate()
    trainer.workers = 0
    assert trainer.evaluate() == with_workers
    assert seen == [2, 2, 0]  # training, evaluation, evaluation


# -- eval_interval -------------------------------------------------------------------


def fit(tmp_path, shapes, scores, **options):
    """Train with an evaluation that reports ``scores`` in turn; what happened."""
    data = DetectionTorchDataset(shapes, image_size=64)
    model = Detector("lofop-n", num_classes=2, image_size=64, device="cpu").model
    trainer = Trainer(model, data, data, batch_size=5, workers=0, device="cpu",
                      checkpoint_dir=tmp_path, events=EventBus(), **options)
    evaluated, epochs, values = [], [], iter(scores)
    trainer.events.subscribe("train.epoch_end", lambda e: epochs.append(
        (e["epoch"], e["metrics"] and e["metrics"]["map50_95"])))
    trainer.evaluate = lambda: (evaluated.append(len(epochs)),
                                DetectionMetrics(0.0, next(values), 0.0, 0.0, {}))[1]
    return trainer, trainer.fit(), evaluated, epochs


def test_eval_interval_skips_epochs_but_not_the_last(shapes, tmp_path):
    trainer, metrics, evaluated, epochs = fit(tmp_path, shapes, [0.2, 0.1, 0.3], epochs=5,
                                              eval_interval=2)
    assert evaluated == [1, 3, 4] and metrics.map50_95 == 0.3
    assert epochs == [(0, None), (1, 0.2), (2, None), (3, 0.1), (4, 0.3)]
    last = torch.load(tmp_path / "last.pt", weights_only=False)
    best = torch.load(tmp_path / "best.pt", weights_only=False)
    assert last["epoch"] == best["epoch"] == 4 and best["metric"] == 0.3


def test_an_epoch_without_evaluation_is_never_the_best(shapes, tmp_path):
    trainer, *_ = fit(tmp_path, shapes, [0.2, 0.1], epochs=3, eval_interval=2)
    assert trainer.best_value == 0.2
    assert torch.load(tmp_path / "best.pt", weights_only=False)["epoch"] == 1
    assert torch.load(tmp_path / "last.pt", weights_only=False)["epoch"] == 2


def test_patience_still_counts_epochs(shapes, tmp_path):
    _, _, evaluated, epochs = fit(tmp_path, shapes, [0.5, 0.4, 0.3, 0.2, 0.1], epochs=10,
                                  eval_interval=2, patience=3)
    assert evaluated == [1, 3, 5] and len(epochs) == 6  # 4 epochs after the best at epoch 1


def test_a_stopped_run_ends_with_an_evaluation(shapes, tmp_path):
    data = DetectionTorchDataset(shapes, image_size=64)
    model = Detector("lofop-n", num_classes=2, image_size=64, device="cpu").model
    trainer = Trainer(model, data, data, epochs=9, eval_interval=9, batch_size=5, workers=0,
                      device="cpu", checkpoint_dir=tmp_path)
    trainer.request_stop()
    assert trainer.fit() is not None and trainer.stopped


def test_eval_interval_must_be_positive(shapes, tmp_path):
    data = DetectionTorchDataset(shapes, image_size=64)
    model = Detector("lofop-n", num_classes=2, image_size=64, device="cpu").model
    with pytest.raises(ValueError, match="eval_interval"):
        Trainer(model, data, data, eval_interval=0, device="cpu", checkpoint_dir=tmp_path)


def test_train_takes_eval_interval(shapes, tmp_path):
    detector = Detector("lofop-n", num_classes=2, image_size=64, device="cpu")
    seen = []
    detector.events.subscribe("eval.end", seen.append)
    detector.train(data=shapes, val_data=shapes, epochs=3, eval_interval=3, batch_size=5,
                   workers=0, checkpoint_dir=tmp_path)
    assert len(seen) == 1


# -- waiting for rank 0 --------------------------------------------------------------


def test_ranks_wait_for_a_long_evaluation(tmp_path):
    """Rank 0 evaluates and saves for longer than a collective may take."""
    worker = Path(__file__).with_name("_ddp_slow_eval_worker.py")
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=os.pathsep.join(
        [str(Path(__file__).parents[2]), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
         str(worker), str(tmp_path), "6", "8"],
        env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    ranks = [torch.load(tmp_path / f"rank{r}.pt", weights_only=True) for r in (0, 1)]
    assert [r["calls"] for r in ranks] == [["evaluate"] * 2, []]  # only rank 0 evaluates
    assert ranks[0]["best"] == ranks[1]["best"] == pytest.approx(0.2)
    for key, value in ranks[0]["weights"].items():
        assert torch.equal(value, ranks[1]["weights"][key]), key


def test_the_command_line_passes_the_options(shapes, tmp_path, monkeypatch):
    from lofop import cli

    seen = {}
    metrics = DetectionMetrics(0.1, 0.1, 0.1, 0.1, {})

    class Model:
        def __init__(self, *_, **__):
            pass

        def train(self, *_, **kwargs):
            seen["train"] = kwargs
            return metrics

        def evaluate(self, *_, **kwargs):
            seen["evaluate"] = kwargs
            return metrics

    monkeypatch.setattr("lofop.LOFOP", Model)
    save_dataset(shapes, "coco", tmp_path / "a.json")
    assert cli.main(["train", "--model", "rtdetr-l", "--data", "x", "--eval-interval", "5"]) == 0
    assert cli.main(["evaluate", "--model", "rtdetr-l", "--data", "x", "--workers", "3"]) == 0
    assert seen["train"]["eval_interval"] == 5 and seen["evaluate"]["workers"] == 3
