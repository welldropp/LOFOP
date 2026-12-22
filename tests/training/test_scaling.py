"""Trainer scaling features: gradient accumulation, DDP, SyncBatchNorm, close-mosaic."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402
from torch.utils.data import Dataset as TorchDataset  # noqa: E402

from lofop.core.events import EventBus  # noqa: E402
from lofop.training import Trainer  # noqa: E402
from lofop.training.trainer import revert_sync_batchnorm  # noqa: E402


class ToyData(TorchDataset):
    """Fixed images with empty targets; mimics DetectionTorchDataset's contract."""

    def __init__(self, count=8, mosaic_probability=0.5):
        generator = torch.Generator().manual_seed(0)
        self.images = torch.rand(count, 3, 4, 4, generator=generator)
        self.mosaic_probability = mosaic_probability
        self.seen_mosaic = []

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        self.seen_mosaic.append(self.mosaic_probability)
        return self.images[index], {"boxes": torch.zeros((0, 4)),
                                    "labels": torch.zeros((0,), dtype=torch.long)}


class ToyModel(nn.Module):
    """Loss = mean over the batch of a linear score: per-sample gradients add up."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.linear = nn.Linear(48, 1)
        self.steps = 0

    def compute_losses(self, images, targets):
        loss = (self.linear(images.flatten(1)) ** 2).mean()
        return {"total": loss}

    @torch.no_grad()
    def predict(self, images):
        return []


def train(tmp_path, **kwargs):
    model = ToyModel()
    options = {"epochs": 1, "lr": 0.1, "weight_decay": 0.0, "warmup_epochs": 0,
               "workers": 0, "amp": False, "device": "cpu", "events": EventBus(),
               "checkpoint_dir": tmp_path}
    options.update(kwargs)
    data = options.pop("data", ToyData())
    trainer = Trainer(model, data, **options)
    trainer.fit()
    return model, trainer


class TestGradientAccumulation:
    @staticmethod
    def test_accumulated_step_equals_one_large_batch(tmp_path):
        # 8 samples: one optimizer step either way, over all of them. The
        # batch order differs (shuffle) but a summed full-epoch gradient does not.
        big, _ = train(tmp_path / "a", batch_size=8)
        accumulated, trainer = train(tmp_path / "b", batch_size=2, grad_accum_steps=4)
        for a, b in zip(big.parameters(), accumulated.parameters()):
            assert torch.allclose(a, b, atol=1e-6)
        assert trainer.scheduler.last_epoch == 1

    @staticmethod
    def test_partial_final_group_is_scaled_by_its_own_size(tmp_path, monkeypatch):
        # 10 samples, batch 2, accum 4 -> groups of 4 and 1 micro-batches. Each
        # backward loss is the micro-batch loss divided by its own group size,
        # so every optimizer step applies a mean gradient, not a shrunk one.
        raw, scaled = [], []
        compute = ToyModel.compute_losses

        def record(self, images, targets):
            losses = compute(self, images, targets)
            raw.append(float(losses["total"].detach()))
            return losses

        original = torch.Tensor.backward

        def spy(self, *args, **kwargs):
            scaled.append(float(self.detach()))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(ToyModel, "compute_losses", record)
        monkeypatch.setattr(torch.Tensor, "backward", spy)
        _, trainer = train(tmp_path, batch_size=2, grad_accum_steps=4, data=ToyData(count=10))
        monkeypatch.undo()
        ratios = [r / s for r, s in zip(raw, scaled)]
        assert ratios == pytest.approx([4.0, 4.0, 4.0, 4.0, 1.0], rel=1e-5)
        assert trainer.scheduler.last_epoch == 2  # one scheduler step per group
    @staticmethod
    def test_optimizer_steps_once_per_group(tmp_path, monkeypatch):
        steps = []
        original = torch.optim.SGD.step
        monkeypatch.setattr(torch.optim.SGD, "step",
                            lambda self, *a, **k: steps.append(1) or original(self, *a, **k))
        train(tmp_path, batch_size=2, grad_accum_steps=2, data=ToyData(count=10), epochs=2)
        # 5 micro-batches per epoch -> groups of 2, 2, 1 -> 3 steps per epoch.
        assert len(steps) == 6

    @staticmethod
    def test_rejects_invalid_steps(tmp_path):
        with pytest.raises(ValueError, match="grad_accum_steps"):
            Trainer(ToyModel(), ToyData(), grad_accum_steps=0, device="cpu",
                    checkpoint_dir=tmp_path)

    @staticmethod
    def test_trainer_model_is_the_detector(tmp_path):
        model, trainer = train(tmp_path, batch_size=4)
        assert trainer.model is model and trainer._unwrapped is model
        assert not trainer.distributed


class TestCloseMosaic:
    @staticmethod
    def test_mosaic_turns_off_for_final_epochs(tmp_path):
        bus = EventBus()
        closed = []
        bus.subscribe("train.close_mosaic", lambda event: closed.append(event["epoch"]))
        data = ToyData(count=4)
        train(tmp_path, batch_size=2, epochs=4, close_mosaic_epochs=2, data=data, events=bus)
        assert closed == [2]
        assert data.mosaic_probability == 0.0
        per_epoch = [data.seen_mosaic[i * 4:(i + 1) * 4] for i in range(4)]
        assert per_epoch[0] == per_epoch[1] == [0.5] * 4
        assert per_epoch[2] == per_epoch[3] == [0.0] * 4

    @staticmethod
    def test_disabled_by_default(tmp_path):
        data = ToyData(count=4)
        train(tmp_path, batch_size=2, epochs=2, data=data)
        assert data.mosaic_probability == 0.5


class TestSyncBatchNorm:
    @staticmethod
    def test_revert_restores_plain_batchnorm_with_statistics():
        model = nn.Sequential(
            nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Sequential(nn.BatchNorm2d(4)),
        )
        with torch.no_grad():
            model[1].running_mean.uniform_()
            model[1].weight.uniform_()
        reference = {k: v.clone() for k, v in model.state_dict().items()}
        synced = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        assert isinstance(synced[1], nn.SyncBatchNorm)
        reverted = revert_sync_batchnorm(synced)
        assert type(reverted[1]) is nn.BatchNorm2d and type(reverted[2][0]) is nn.BatchNorm2d
        for key, value in reverted.state_dict().items():
            assert torch.equal(value, reference[key])

    @staticmethod
    def test_not_applied_on_cpu_or_single_process(tmp_path):
        _, trainer = train(tmp_path, batch_size=4)
        assert not trainer._sync_bn


def _gloo_available():
    return torch.distributed.is_available() and torch.distributed.is_gloo_available()


@pytest.mark.skipif(not _gloo_available(), reason="needs torch.distributed with gloo")
class TestDistributed:
    @staticmethod
    def test_two_process_ddp_keeps_ranks_in_sync(tmp_path):
        from lofop.data import save_dataset
        from lofop.data.synthetic import generate_shapes_dataset

        dataset = generate_shapes_dataset(tmp_path / "images", num_images=8, image_size=64,
                                          seed=5)
        save_dataset(dataset, "coco", tmp_path / "ann.json")
        worker = Path(__file__).with_name("_ddp_worker.py")
        env = dict(os.environ, OMP_NUM_THREADS="1",
                   PYTHONPATH=os.pathsep.join([str(Path(__file__).parents[2]),
                                               os.environ.get("PYTHONPATH", "")]))
        result = subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone",
             "--nproc_per_node", "2",
             str(worker), str(tmp_path / "ann.json"),
             str(tmp_path / "images"), str(tmp_path)],
            env=env, capture_output=True, text=True, timeout=300,
        )
        assert result.returncode == 0, result.stderr[-3000:]
        rank0 = torch.load(tmp_path / "rank0.pt", weights_only=True)
        rank1 = torch.load(tmp_path / "rank1.pt", weights_only=True)
        assert rank0["world"] == 2
        # DDP averaged gradients: both replicas hold identical weights (BN running
        # statistics are local buffers on CPU, where SyncBatchNorm is not used).
        for key, value in rank0["params"].items():
            assert torch.equal(value, rank1["params"][key]), key
        assert any(not torch.equal(value, rank0["initial"][key])
                   for key, value in rank0["params"].items())
        # Only rank 0 writes checkpoints.
        assert rank0["saved"] and rank1["saved"] == []
        assert (tmp_path / "ckpt" / "last.pt").is_file()

    @pytest.mark.parametrize("models", [("lofop-n", "lofop-n-v1", "lofop-seg"),
                                        ("lofop-pos", "lf-detr-n", "lf-detr-seg")])
    def test_batches_without_objects_do_not_stop_training(self, tmp_path, models):
        """Objects, none, objects on one rank only, objects: every step must work."""
        worker = Path(__file__).with_name("_ddp_empty_worker.py")
        env = dict(os.environ, OMP_NUM_THREADS="1",
                   PYTHONPATH=os.pathsep.join([str(Path(__file__).parents[2]),
                                               os.environ.get("PYTHONPATH", "")]))
        result = subprocess.run(
            [sys.executable, "-m", "torch.distributed.run", "--standalone",
             "--nproc_per_node", "2", str(worker), str(tmp_path), *models],
            env=env, capture_output=True, text=True, timeout=300,
        )
        assert result.returncode == 0, result.stderr[-3000:]
        rank0 = torch.load(tmp_path / "rank0.pt", weights_only=True)
        rank1 = torch.load(tmp_path / "rank1.pt", weights_only=True)
        assert set(rank0) == set(models)
        for name in models:
            for key, value in rank0[name].items():
                assert torch.isfinite(value).all() and torch.equal(value, rank1[name][key]), key
