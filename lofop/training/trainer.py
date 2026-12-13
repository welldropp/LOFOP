"""Training engine for LOFOP detectors.

One `Trainer` owns the loop: AMP autocast, gradient clipping, warmup+cosine
learning-rate schedule, EMA weights, periodic evaluation with the EMA copy,
and atomic checkpointing with resume. Lifecycle events are emitted on the
LOFOP event bus (``train.start``, ``train.epoch_end``, ``eval.end``,
``checkpoint.saved``, ``train.end``) so trackers and plugins observe training
without the trainer knowing about them.

Scaling out:

* **Gradient accumulation** (``grad_accum_steps``): gradients of several
  micro-batches are summed before one optimizer step, so a single GPU trains
  with the effective batch of a larger machine.
* **Multi-GPU** (``torchrun``): when launched under torchrun (``WORLD_SIZE`` >
  1) the trainer joins the process group itself, pins each process to its
  ``LOCAL_RANK`` GPU, converts BatchNorm to SyncBatchNorm (CUDA only), shards
  the data with a DistributedSampler and wraps the loss computation in
  DistributedDataParallel. Only rank 0 evaluates, writes checkpoints and logs
  metrics; the validation metric is broadcast so every rank takes the same
  early-stopping decision. The test suite runs this path on CPU with two gloo
  processes.
"""

from __future__ import annotations

import math
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, distributed

from lofop.core.events import EventBus
from lofop.core.logging import get_logger
from lofop.models.blocks import has_folded
from lofop.registries import EVENTS, OPTIMIZERS
from lofop.training.checkpoint import CheckpointManager
from lofop.training.ema import ModelEMA
from lofop.training.evaluator import (
    DetectionMetrics,
    evaluate_detections,
    evaluation_threshold,
)
from lofop.training.schedulers import build_scheduler
from lofop.training.torch_data import DetectionTorchDataset, detection_collate

logger = get_logger(__name__)

if "SGD" not in OPTIMIZERS:
    OPTIMIZERS.register(torch.optim.SGD, name="SGD", aliases=("sgd",))
    OPTIMIZERS.register(torch.optim.AdamW, name="AdamW", aliases=("adamw",))


class _LossModule(nn.Module):
    """Routes ``compute_losses`` through ``forward``.

    DistributedDataParallel synchronizes gradients only for computations that
    go through the wrapped module's ``forward``; calling ``compute_losses`` on
    the bare model would silently skip the all-reduce.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images, targets):
        return self.model.compute_losses(images, targets)


def setup_distributed(device: str | None = None) -> tuple[bool, int, torch.device | None]:
    """Join the torchrun process group when launched under torchrun.

    Returns ``(distributed, rank, device)``: ``device`` is this process's GPU
    (``cuda:LOCAL_RANK``) when CUDA is used, else ``None``. A process group
    that is already initialized is reused as is.
    """
    dist = torch.distributed
    if not dist.is_available():
        return False, 0, None
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if not dist.is_initialized():
        if world <= 1:
            return False, 0, None
        use_cuda = torch.cuda.is_available() and (device is None or device.startswith("cuda"))
        dist.init_process_group("nccl" if use_cuda else "gloo")
    use_cuda = torch.cuda.is_available() and (device is None or device.startswith("cuda"))
    local_device = None
    if use_cuda:
        local_device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(local_device)
    return True, dist.get_rank(), local_device


def revert_sync_batchnorm(module: nn.Module) -> nn.Module:
    """Replace every SyncBatchNorm in ``module`` by an equivalent BatchNorm2d.

    Inverse of ``nn.SyncBatchNorm.convert_sync_batchnorm``: parameters and
    running statistics are kept, so the model evaluates, fuses and exports
    exactly like one trained without synchronization.
    """
    converted = module
    if isinstance(module, nn.SyncBatchNorm):
        converted = nn.BatchNorm2d(
            module.num_features, module.eps, module.momentum, module.affine,
            module.track_running_stats,
        ).to(next(iter(module.buffers()), torch.empty(0)).device)
        if module.affine:
            with torch.no_grad():
                converted.weight.copy_(module.weight)
                converted.bias.copy_(module.bias)
        if module.track_running_stats:
            converted.running_mean = module.running_mean
            converted.running_var = module.running_var
            converted.num_batches_tracked = module.num_batches_tracked
        converted.train(module.training)
    for name, child in module.named_children():
        converted.add_module(name, revert_sync_batchnorm(child))
    return converted


def warmup_cosine_lr(step: int, *, warmup_steps: int, total_steps: int) -> float:
    """LR multiplier: linear warmup then cosine decay to 5% of peak."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    span = max(total_steps - warmup_steps, 1)
    progress = min((step - warmup_steps) / span, 1.0)
    return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))


class Trainer:
    """Trains a LOFOP detector on canonical datasets.

    Args:
        model: Detector exposing ``compute_losses(images, targets)`` and
            ``predict(images)`` (e.g. ``LofopDetect``).
        train_data: Torch-facing training dataset.
        val_data: Optional evaluation dataset (no augmentation).
        epochs: Total epochs.
        batch_size: Per-process batch size.
        lr: Peak learning rate.
        optimizer: Name in the optimizer registry (``"SGD"``, ``"AdamW"``).
        weight_decay: L2 regularization.
        warmup_epochs: Linear warmup duration.
        scheduler: Name in the scheduler registry (``"warmup_cosine"``,
            ``"warmup_linear"``, ``"constant"``, ``"step"``).
        scheduler_kwargs: Extra keyword arguments for the scheduler factory
            (e.g. ``{"min_factor": 0.1}`` or ``{"milestones": [0.6, 0.9]}``).
        amp: Mixed precision (effective on CUDA; no-op on CPU).
        workers: DataLoader worker processes.
        checkpoint_dir: Where ``last.pt``/``best.pt`` are written.
        patience: Stop early after this many epochs without validation-metric
            improvement (``None`` disables early stopping).
        min_delta: Minimum metric gain that counts as an improvement.
        events: Event bus (defaults to the framework bus).
        device: Compute device; auto-selects CUDA when available. Under
            torchrun with CUDA each process uses ``cuda:LOCAL_RANK``.
        grad_accum_steps: Micro-batches whose gradients are summed per
            optimizer step; the effective batch is ``batch_size x
            grad_accum_steps x world size``. Each micro-batch loss is divided
            by its group size, so the update matches one large batch whose
            loss is the mean of the micro-batch losses.
        close_mosaic_epochs: Turn mosaic off for this many final epochs (sets
            the training dataset's ``mosaic_probability`` to 0), so the model
            finishes on images that look like deployment input.
        sync_batchnorm: Under multi-GPU CUDA training, convert BatchNorm to
            SyncBatchNorm so statistics span the global batch (reverted to
            BatchNorm2d when training ends). Ignored on CPU and single GPU.
        find_unused_parameters: Passed to DistributedDataParallel; needed
            only for models with branches that skip some parameters.
        checkpoint_extra: JSON-like data stored under ``"extra"`` in every
            checkpoint. :class:`lofop.Detector` stores the model's config and
            class names here, so ``LOFOP("best.pt")`` rebuilds the model.
    """

    def __init__(
        self,
        model: nn.Module,
        train_data: DetectionTorchDataset,
        val_data: DetectionTorchDataset | None = None,
        *,
        epochs: int = 100,
        batch_size: int = 16,
        lr: float = 0.01,
        optimizer: str = "SGD",
        weight_decay: float = 5e-4,
        warmup_epochs: float = 1.0,
        scheduler: str = "warmup_cosine",
        scheduler_kwargs: dict | None = None,
        amp: bool = True,
        workers: int = 2,
        checkpoint_dir: str | Path = "runs/train",
        patience: int | None = None,
        min_delta: float = 0.0,
        events: EventBus | None = None,
        device: str | None = None,
        grad_accum_steps: int = 1,
        close_mosaic_epochs: int = 0,
        sync_batchnorm: bool = True,
        find_unused_parameters: bool = False,
        checkpoint_extra: dict | None = None,
    ) -> None:
        if grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
        if has_folded(model):
            raise ValueError(
                "The model was fused for inference (batch-norms folded, RepConv branches "
                "merged) and cannot be trained; train the unfused model and fuse afterwards"
            )
        self.checkpoint_extra = dict(checkpoint_extra) if checkpoint_extra else None
        self.distributed, self.rank, local_device = setup_distributed(device)
        self.device = local_device or torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.grad_accum_steps = grad_accum_steps
        self.close_mosaic_epochs = close_mosaic_epochs
        self._sync_bn = (
            self.distributed and sync_batchnorm and self.device.type == "cuda"
        )
        if self._sync_bn:
            model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        self.model = model.to(self.device)
        self._engine: nn.Module = _LossModule(self.model)
        if self.distributed:
            self._engine = nn.parallel.DistributedDataParallel(
                self._engine,
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                find_unused_parameters=find_unused_parameters,
            )
        self.epochs = epochs
        self.events = events or EVENTS
        self.train_data = train_data

        sampler = distributed.DistributedSampler(train_data) if self.distributed else None
        drop_last = len(train_data) > batch_size
        self.train_loader = DataLoader(
            train_data, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
            num_workers=workers, collate_fn=detection_collate, drop_last=drop_last,
        )
        self.val_data = val_data

        opt_kwargs = {"momentum": 0.9} if optimizer.lower() == "sgd" else {}
        self.optimizer = OPTIMIZERS.get(optimizer)(
            self._unwrapped.parameters(), lr=lr, weight_decay=weight_decay, **opt_kwargs
        )
        steps_per_epoch = max(math.ceil(len(self.train_loader) / grad_accum_steps), 1)
        self.scheduler = build_scheduler(
            scheduler, self.optimizer,
            warmup_steps=int(warmup_epochs * steps_per_epoch),
            total_steps=epochs * steps_per_epoch,
            **(scheduler_kwargs or {}),
        )
        self.amp = amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler(enabled=self.amp)
        self.ema = ModelEMA(self._unwrapped)
        self.checkpoints = CheckpointManager(checkpoint_dir)
        self.start_epoch = 0
        self.patience = patience
        self.min_delta = min_delta

    @property
    def _unwrapped(self) -> nn.Module:
        """The detector being trained (kept for callers of the old name)."""
        return self.model

    def resume(self, path: str | Path | None = None) -> int:
        """Restore model/EMA/optimizer state; returns the epoch to resume at."""
        payload = self.checkpoints.load(path)
        self._unwrapped.load_state_dict(payload["model"])
        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if "ema" in payload:
            self.ema.load_state_dict(payload["ema"])
        self.start_epoch = int(payload["epoch"]) + 1
        logger.info("Resumed from epoch %d", self.start_epoch)
        return self.start_epoch

    def fit(self) -> DetectionMetrics | None:
        """Run the training loop; returns the final evaluation metrics."""
        self.events.emit("train.start", epochs=self.epochs, device=str(self.device))
        try:
            metrics = self._fit_epochs()
        finally:
            if self._sync_bn:
                revert_sync_batchnorm(self.model)
                revert_sync_batchnorm(self.ema.module)
        self.events.emit("train.end", metrics=metrics.__dict__ if metrics else None)
        return metrics

    def _fit_epochs(self) -> DetectionMetrics | None:
        metrics: DetectionMetrics | None = None
        best_value = -math.inf
        epochs_without_gain = 0
        for epoch in range(self.start_epoch, self.epochs):
            if self.distributed:
                self.train_loader.sampler.set_epoch(epoch)
            self._maybe_close_mosaic(epoch)
            epoch_loss = self._train_epoch(epoch)
            metrics = None
            if self.val_data is not None and self._is_main_process:
                metrics = self.evaluate()
            metric_value = metrics.map50_95 if metrics else -epoch_loss
            if self.distributed:
                metric_value = self._broadcast(metric_value)
            if self._is_main_process:
                path = self.checkpoints.save(
                    self._unwrapped, epoch=epoch, optimizer=self.optimizer,
                    ema_state=self.ema.state_dict(), metric=metric_value,
                    extra=self.checkpoint_extra,
                )
                self.events.emit("checkpoint.saved", epoch=epoch, path=str(path))
            self.events.emit(
                "train.epoch_end", epoch=epoch, loss=epoch_loss,
                metrics=metrics.__dict__ if metrics else None,
            )
            if metric_value > best_value + self.min_delta:
                best_value, epochs_without_gain = metric_value, 0
            else:
                epochs_without_gain += 1
            if self.patience is not None and epochs_without_gain >= self.patience:
                logger.info(
                    "Early stopping at epoch %d: no improvement for %d epochs",
                    epoch, epochs_without_gain,
                )
                self.events.emit("train.early_stop", epoch=epoch, best=best_value)
                break
        return metrics

    def _maybe_close_mosaic(self, epoch: int) -> None:
        """Switch mosaic off for the last ``close_mosaic_epochs`` epochs."""
        if self.close_mosaic_epochs <= 0 or epoch < self.epochs - self.close_mosaic_epochs:
            return
        if getattr(self.train_data, "mosaic_probability", 0.0) > 0.0:
            self.train_data.mosaic_probability = 0.0
            logger.info("Closing mosaic augmentation for the final %d epochs (from epoch %d)",
                        self.close_mosaic_epochs, epoch)
            self.events.emit("train.close_mosaic", epoch=epoch)

    def _broadcast(self, value: float) -> float:
        """Rank 0's value on every rank."""
        tensor = torch.tensor([value], dtype=torch.float64, device=self.device)
        torch.distributed.broadcast(tensor, src=0)
        return float(tensor.item())

    def _train_epoch(self, epoch: int) -> float:
        self._engine.train()
        total, batches = 0.0, 0
        num_batches = len(self.train_loader)
        accum = self.grad_accum_steps
        start = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        for index, (images, targets) in enumerate(self.train_loader):
            images = images.to(self.device, non_blocking=True)
            targets = [
                {key: value.to(self.device) for key, value in target.items()}
                for target in targets
            ]
            group_start = index - index % accum
            group_size = min(accum, num_batches - group_start)
            step_now = index - group_start == group_size - 1
            # Skip the gradient all-reduce on all but the last micro-batch of
            # a group: the sum is reduced once, when the optimizer steps.
            sync = (
                self._engine.no_sync() if self.distributed and not step_now else nullcontext()
            )
            with sync:
                with torch.autocast(self.device.type, enabled=self.amp):
                    loss = self._engine(images, targets)["total"]
                self.scaler.scale(loss / group_size).backward()
            if step_now:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.ema.update(self.model)
            total += float(loss.detach())
            batches += 1
        mean_loss = total / max(batches, 1)
        if self._is_main_process:
            logger.info(
                "epoch %d: loss %.4f (%d batches, %.1fs, lr %.5f)",
                epoch, mean_loss, batches, time.perf_counter() - start,
                self.optimizer.param_groups[0]["lr"],
            )
        return mean_loss

    @torch.no_grad()
    def evaluate(self, batch_size: int = 8) -> DetectionMetrics:
        """Evaluate the EMA weights on the validation dataset."""
        loader = DataLoader(
            self.val_data, batch_size=batch_size, collate_fn=detection_collate,
        )
        model = self.ema.module.to(self.device)
        predictions, targets = [], []
        with evaluation_threshold(model):
            for images, batch_targets in loader:
                for result in model.predict(images.to(self.device)):
                    predictions.append({key: value.cpu() for key, value in result.items()})
                targets.extend(batch_targets)
        metrics = evaluate_detections(predictions, targets)
        logger.info(
            "eval: mAP50 %.4f, mAP50-95 %.4f, P %.4f, R %.4f",
            metrics.map50, metrics.map50_95, metrics.precision, metrics.recall,
        )
        self.events.emit("eval.end", metrics=metrics.__dict__)
        return metrics

    @property
    def _is_main_process(self) -> bool:
        return self.rank == 0
