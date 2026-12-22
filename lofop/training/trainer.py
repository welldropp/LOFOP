"""Training engine for LOFOP detectors.

One `Trainer` owns the loop: AMP autocast, gradient clipping, warmup+cosine
learning-rate schedule, EMA weights, periodic evaluation with the EMA copy,
and atomic checkpointing with resume. Lifecycle events are emitted on the
LOFOP event bus (``train.start``, ``train.batch_end``, ``train.epoch_end``,
``eval.end``, ``checkpoint.saved``, ``train.stopped``, ``train.end``) so
trackers and plugins observe training without the trainer knowing about them.

Stopping and resuming: :meth:`Trainer.request_stop` (safe to call from another
thread) ends the run after the current epoch, or at the next optimizer step
with ``immediate=True``; either way ``last.pt`` holds the model, optimizer,
learning-rate schedule, AMP scaler, EMA weights and position, and
:meth:`Trainer.resume` continues from exactly there. Single-process runs draw
each epoch's sample order from a seed, so a run resumed in the middle of an
epoch sees the same remaining batches it would have seen.

Hooks: ``target_hook(images, targets)`` may rewrite each batch's targets (for
example, adding a teacher model's detections) and ``loss_hook(model, images,
targets, losses)`` may add loss terms (for example, distillation) before the
backward pass.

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
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler, distributed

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
    with_mask_iou,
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


TargetHook = Callable[[torch.Tensor, list], list]
LossHook = Callable[[nn.Module, torch.Tensor, list, dict], dict]


class _EpochSampler(Sampler[int]):
    """Shuffled indices drawn from ``seed + epoch``, optionally skipping a prefix.

    The order of an epoch depends only on the seed and the epoch number, so a
    run resumed mid-epoch can skip the samples it already trained on and see
    exactly the rest of that epoch.
    """

    def __init__(self, size: int, seed: int) -> None:
        self.size, self.seed = size, seed
        self.epoch, self.skip = 0, 0

    def set_epoch(self, epoch: int, skip: int = 0) -> None:
        self.epoch, self.skip = epoch, skip

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator)
        return iter(order[self.skip:].tolist())

    def __len__(self) -> int:
        return max(self.size - self.skip, 0)


class _StopRun(Exception):
    """Raised inside the epoch loop when an immediate stop was requested."""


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


def _patient_group() -> Any:
    """A process group for waiting on rank 0, or ``None`` (the default group).

    While rank 0 evaluates or saves, the other ranks wait. A collective of
    the default group gives up after 10 minutes under NCCL, and a large
    validation set can take longer. This group communicates over the CPU
    (gloo) and waits a day; a process that dies still ends the wait at once,
    because its connections close.
    """
    dist = torch.distributed
    if not dist.is_gloo_available():
        return None
    return dist.new_group(backend="gloo", timeout=timedelta(days=1))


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


def parameter_groups(
    model: nn.Module, *, lr: float, weight_decay: float, no_decay_norm_bias: bool = True,
    backbone_lr_scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Optimizer parameter groups: decay / no-decay, backbone / the rest.

    With ``no_decay_norm_bias``, parameters with at most one dimension
    (normalization weights, biases, layer scales) get no weight decay.
    Parameters under ``model.backbone`` train at ``lr * backbone_lr_scale``
    (with a scale of 1 they share the other groups). Groups keep a fixed
    order, so a resumed run's optimizer state matches.
    """
    backbone = getattr(model, "backbone", None)
    backbone_ids = ({id(p) for p in backbone.parameters()}
                    if isinstance(backbone, nn.Module) and backbone_lr_scale != 1.0 else set())
    buckets: dict[tuple[bool, bool], list[nn.Parameter]] = {}
    for parameter in model.parameters():
        in_backbone = id(parameter) in backbone_ids
        no_decay = no_decay_norm_bias and parameter.ndim <= 1
        buckets.setdefault((in_backbone, no_decay), []).append(parameter)
    groups = []
    for key in sorted(buckets):
        in_backbone, no_decay = key
        groups.append({
            "params": buckets[key],
            "lr": lr * (backbone_lr_scale if in_backbone else 1.0),
            "weight_decay": 0.0 if no_decay else weight_decay,
        })
    return groups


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
        workers: DataLoader worker processes, for training and evaluation.
        checkpoint_dir: Where ``last.pt``/``best.pt`` are written.
        patience: Stop early after this many epochs without validation-metric
            improvement (``None`` disables early stopping).
        min_delta: Minimum metric gain that counts as an improvement.
        eval_interval: Evaluate on ``val_data`` every this many epochs, and
            always after the last one (default: every epoch). Epochs without
            an evaluation write ``last.pt`` only; ``patience`` still counts
            epochs.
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
        target_hook: ``fn(images, targets) -> targets``, called for every
            batch after it reaches the device (e.g. to add pseudo-labels).
        loss_hook: ``fn(model, images, targets, losses) -> losses``, called
            inside autocast after the model's losses; return the dict with any
            extra terms added to ``"total"`` (e.g. a distillation loss). Extra
            keys appear in ``train.batch_end``.
        seed: Seed of the per-epoch sample order (single-process runs);
            defaults to PyTorch's initial seed, so ``torch.manual_seed``
            keeps runs reproducible. Saved in checkpoints and restored on
            resume.
        momentum: SGD momentum (default 0.9). Ignored by other optimizers.
        nesterov: Nesterov momentum for SGD.
        no_decay_norm_bias: Exempt normalization weights, biases and other
            one-dimensional parameters (layer scales) from weight decay;
            decay then regularizes only convolution and linear weights.
        backbone_lr_scale: Learning-rate factor of the parameters under
            ``model.backbone`` (the DETR ``finetune`` recipe uses 0.1).
        clip_grad_norm: Maximum gradient norm per optimizer step (default
            10.0); ``None`` or 0 disables clipping.

    The defaults of the last five keep the optimizer exactly as before (one
    parameter group); :func:`lofop.training.recipes.resolve_recipe` sets them
    for the recipes ``Detector.train(recipe=...)`` offers.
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
        target_hook: TargetHook | None = None,
        loss_hook: LossHook | None = None,
        seed: int | None = None,
        momentum: float | None = None,
        nesterov: bool = False,
        no_decay_norm_bias: bool = False,
        backbone_lr_scale: float = 1.0,
        clip_grad_norm: float | None = 10.0,
        eval_interval: int = 1,
    ) -> None:
        if grad_accum_steps < 1:
            raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
        if eval_interval < 1:
            raise ValueError(f"eval_interval must be >= 1, got {eval_interval}")
        if has_folded(model):
            raise ValueError(
                "The model was fused for inference (batch-norms folded, RepConv branches "
                "merged) and cannot be trained; train the unfused model and fuse afterwards"
            )
        self.checkpoint_extra = dict(checkpoint_extra) if checkpoint_extra else None
        self.distributed, self.rank, local_device = setup_distributed(device)
        self._patient_group = _patient_group() if self.distributed else None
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

        self.batch_size = batch_size
        self.workers = workers
        self.eval_interval = int(eval_interval)
        self.seed = int(seed if seed is not None else torch.initial_seed() % 2**31)
        seed = self.seed
        sampler: Sampler[int] = (
            distributed.DistributedSampler(train_data, seed=seed) if self.distributed
            else _EpochSampler(len(train_data), seed)
        )
        drop_last = len(train_data) > batch_size
        self.train_loader = DataLoader(
            train_data, batch_size=batch_size, sampler=sampler,
            num_workers=workers, collate_fn=detection_collate, drop_last=drop_last,
        )
        self.batches_per_epoch = len(self.train_loader)
        self.target_hook = target_hook
        self.loss_hook = loss_hook
        self._stop = threading.Event()
        self._stop_immediate = False
        self.val_data = val_data

        opt_kwargs: dict[str, Any] = {}
        if optimizer.lower() == "sgd":
            opt_kwargs["momentum"] = 0.9 if momentum is None else float(momentum)
            if nesterov:
                opt_kwargs["nesterov"] = True
        if backbone_lr_scale <= 0:
            raise ValueError(f"backbone_lr_scale must be > 0, got {backbone_lr_scale}")
        params: Any = self._unwrapped.parameters()
        if no_decay_norm_bias or backbone_lr_scale != 1.0:
            params = parameter_groups(
                self._unwrapped, lr=lr, weight_decay=weight_decay,
                no_decay_norm_bias=no_decay_norm_bias, backbone_lr_scale=backbone_lr_scale,
            )
        self.clip_grad_norm = float(clip_grad_norm) if clip_grad_norm else None
        self.optimizer = OPTIMIZERS.get(optimizer)(
            params, lr=lr, weight_decay=weight_decay, **opt_kwargs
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
        self.start_batch = 0
        self.best_value = -math.inf
        self.epochs_without_gain = 0
        self.stopped = False
        self.patience = patience
        self.min_delta = min_delta

    @property
    def _unwrapped(self) -> nn.Module:
        """The detector being trained (kept for callers of the old name)."""
        return self.model

    def resume(self, path: str | Path | None = None) -> int:
        """Restore the full training state; returns the epoch to resume at.

        Restores the model, optimizer, learning-rate schedule, AMP scaler,
        EMA weights and early-stopping counters (checkpoints written before
        LOFOP 1.3.1 hold no schedule or scaler; those restart). A checkpoint
        written by an immediate stop resumes in the middle of its epoch, at
        the next batch (:attr:`start_batch`).
        """
        payload = self.checkpoints.load(path)
        self._unwrapped.load_state_dict(payload["model"])
        if "optimizer" in payload:
            self.optimizer.load_state_dict(payload["optimizer"])
        if "ema" in payload:
            self.ema.load_state_dict(payload["ema"])
        if "scheduler" in payload:
            self.scheduler.load_state_dict(payload["scheduler"])
        if "scaler" in payload and self.amp:
            self.scaler.load_state_dict(payload["scaler"])
        state = payload.get("trainer") or {}
        self.best_value = float(state.get("best_value", -math.inf))
        self.epochs_without_gain = int(state.get("epochs_without_gain", 0))
        if "seed" in state and not self.distributed:
            self.seed = self.train_loader.sampler.seed = int(state["seed"])
        next_batch = int(state.get("next_batch", 0))
        if 0 < next_batch < self.batches_per_epoch and not self.distributed:
            self.start_epoch, self.start_batch = int(payload["epoch"]), next_batch
            logger.info("Resumed in epoch %d at batch %d", self.start_epoch, next_batch)
        else:
            self.start_epoch, self.start_batch = int(payload["epoch"]) + 1, 0
            logger.info("Resumed from epoch %d", self.start_epoch)
        return self.start_epoch

    def request_stop(self, *, immediate: bool = False) -> None:
        """Ask the running :meth:`fit` to stop; safe to call from any thread.

        By default the current epoch finishes (with its evaluation and
        checkpoint). With ``immediate=True`` training stops after the next
        optimizer step and saves a mid-epoch checkpoint (multi-GPU runs
        always finish the epoch). :meth:`resume` continues from either.
        """
        self._stop_immediate = immediate and not self.distributed
        self._stop.set()

    @property
    def stop_requested(self) -> bool:
        """Whether :meth:`request_stop` was called for this run."""
        return self._stop.is_set()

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
        for epoch in range(self.start_epoch, self.epochs):
            if self.distributed:
                self.train_loader.sampler.set_epoch(epoch)
            else:
                skip = self.start_batch if epoch == self.start_epoch else 0
                self.train_loader.sampler.set_epoch(epoch, skip * self.batch_size)
            self._maybe_close_mosaic(epoch)
            try:
                epoch_loss = self._train_epoch(epoch)
            except _StopRun as stop:
                self._save(epoch, metric=None, next_batch=int(stop.args[0]))
                self.stopped = True
                self.events.emit("train.stopped", epoch=epoch, next_batch=int(stop.args[0]),
                                 path=str(self.checkpoints.directory / "last.pt"))
                return metrics
            metrics, metric_value = None, None
            judged = self.val_data is None or self._evaluates_after(epoch)
            if judged:
                if self.val_data is not None and self._is_main_process:
                    metrics = self.evaluate()
                metric_value = metrics.map50_95 if metrics else -epoch_loss
                if self.distributed:
                    metric_value = self._broadcast(metric_value)
            if judged and metric_value > self.best_value + self.min_delta:
                self.best_value, self.epochs_without_gain = metric_value, 0
            else:
                self.epochs_without_gain += 1
            self._save(epoch, metric=metric_value, next_batch=0)
            self.events.emit(
                "train.epoch_end", epoch=epoch, loss=epoch_loss,
                metrics=metrics.__dict__ if metrics else None,
            )
            if self.distributed:  # rank 0 may still have been saving or logging
                torch.distributed.barrier(group=self._patient_group)
            if (judged and self.patience is not None
                    and self.epochs_without_gain >= self.patience):
                logger.info(
                    "Early stopping at epoch %d: no improvement for %d epochs",
                    epoch, self.epochs_without_gain,
                )
                self.events.emit("train.early_stop", epoch=epoch, best=self.best_value)
                break
            if self._stop.is_set() and epoch + 1 < self.epochs:
                self.stopped = True
                self.events.emit("train.stopped", epoch=epoch, next_batch=0,
                                 path=str(self.checkpoints.directory / "last.pt"))
                break
        return metrics

    def _save(self, epoch: int, *, metric: float | None, next_batch: int) -> None:
        """Write ``last.pt`` (and ``best.pt`` on improvement) with the full state."""
        if not self._is_main_process:
            return
        state = {
            "scheduler": self.scheduler.state_dict(),
            "trainer": {
                "best_value": self.best_value, "epochs_without_gain": self.epochs_without_gain,
                "next_batch": next_batch, "seed": self.seed,
            },
        }
        if self.amp:
            state["scaler"] = self.scaler.state_dict()
        path = self.checkpoints.save(
            self._unwrapped, epoch=epoch, optimizer=self.optimizer,
            ema_state=self.ema.state_dict(), metric=metric,
            extra=self.checkpoint_extra, state=state,
        )
        self.events.emit("checkpoint.saved", epoch=epoch, path=str(path))

    def _maybe_close_mosaic(self, epoch: int) -> None:
        """Switch mosaic (and mixup) off for the last ``close_mosaic_epochs`` epochs."""
        if self.close_mosaic_epochs <= 0 or epoch < self.epochs - self.close_mosaic_epochs:
            return
        if getattr(self.train_data, "mixup_probability", 0.0) > 0.0:
            self.train_data.mixup_probability = 0.0
        if getattr(self.train_data, "mosaic_probability", 0.0) > 0.0:
            self.train_data.mosaic_probability = 0.0
            logger.info("Closing mosaic augmentation for the final %d epochs (from epoch %d)",
                        self.close_mosaic_epochs, epoch)
            self.events.emit("train.close_mosaic", epoch=epoch)

    def _evaluates_after(self, epoch: int) -> bool:
        """Whether ``epoch`` ends with an evaluation; the same answer on every rank."""
        return ((epoch + 1) % self.eval_interval == 0 or epoch + 1 >= self.epochs
                or (not self.distributed and self._stop.is_set()))

    def _broadcast(self, value: float) -> float:
        """Rank 0's value on every rank, however long rank 0 takes to have it."""
        on_cpu = self._patient_group is not None
        tensor = torch.tensor([value], dtype=torch.float64,
                              device="cpu" if on_cpu else self.device)
        torch.distributed.broadcast(tensor, src=0, group=self._patient_group)
        return float(tensor.item())

    def _train_epoch(self, epoch: int) -> float:
        self._engine.train()
        total, batches = 0.0, 0
        num_batches = len(self.train_loader)
        offset = self.batches_per_epoch - num_batches  # batches already done (resume)
        accum = self.grad_accum_steps
        start = last = time.perf_counter()
        report = bool(self.events.listeners("train.batch_end"))
        self.optimizer.zero_grad(set_to_none=True)
        for index, (images, targets) in enumerate(self.train_loader):
            images = images.to(self.device, non_blocking=True)
            targets = [
                {key: value.to(self.device) for key, value in target.items()}
                for target in targets
            ]
            if self.target_hook is not None:
                targets = self.target_hook(images, targets)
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
                    losses = self._engine(images, targets)
                    if self.loss_hook is not None:
                        losses = self.loss_hook(self.model, images, targets, dict(losses))
                    loss = losses["total"]
                self.scaler.scale(loss / group_size).backward()
            if step_now:
                self.scaler.unscale_(self.optimizer)
                if self.clip_grad_norm:
                    nn.utils.clip_grad_norm_(self.model.parameters(),
                                             max_norm=self.clip_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.ema.update(self.model)
            total += float(loss.detach())
            batches += 1
            if report:
                now = time.perf_counter()
                self.events.emit(
                    "train.batch_end", epoch=epoch, batch=offset + index,
                    batches=self.batches_per_epoch,
                    losses={key: float(value.detach()) for key, value in losses.items()},
                    lr=self.optimizer.param_groups[0]["lr"], images=int(images.shape[0]),
                    seconds=now - last,
                    memory_mb=(torch.cuda.memory_allocated(self.device) / 2**20
                               if self.device.type == "cuda" else None),
                )
                last = now
            if step_now and self._stop_immediate and self._stop.is_set():
                if index + 1 < num_batches:
                    raise _StopRun(offset + index + 1)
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
            num_workers=self.workers,
        )
        model = self.ema.module.to(self.device)
        predictions, targets = [], []
        with evaluation_threshold(model):
            for images, batch_targets in loader:
                for result, target in zip(model.predict(images.to(self.device)), batch_targets):
                    result = with_mask_iou(result, target)
                    predictions.append({key: value.cpu() if torch.is_tensor(value) else value
                                        for key, value in result.items()})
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
