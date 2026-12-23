"""Training recipes: tested settings per model family, turned on with one word.

``Detector.train(data=..., recipe="coco")`` applies the settings below; every
keyword passed to ``train()`` still wins, and ``recipe_options`` overrides
single recipe values. Without ``recipe`` nothing here runs, so plain
``train()`` behaves exactly as before.

Two recipes:

* ``"coco"`` -- training from scratch on a large dataset (COCO, Objects365,
  your own tens of thousands of images).
* ``"finetune"`` -- continuing from trained weights on a smaller dataset:
  lower learning rate, lighter augmentation.

Per family:

* **CNN detectors** (``lofop-*``, segmentation and pose included): SGD with
  Nesterov momentum 0.937, weight decay on convolution weights only, 3
  warmup epochs, mosaic + random zoom/shift, mixup on larger models,
  copy-paste for segmentation, stochastic depth on larger backbones, and
  mosaic/mixup switched off for the final epochs.
* **Query detectors** (``lf-detr-*``, ``lofop-q-*``): AdamW at 2e-4, weight
  decay 1e-4 on weights only, gradient clipping at 0.1 -- the optimizer
  setting transformer detectors need -- with mosaic at 0.5 and random
  zoom/shift. The backbone trains at the full rate with ``"coco"``, which
  starts from random weights, and at 0.1x with ``"finetune"``, where it is
  already trained.

Model size is read from the parameter count: below 3.5 M (``n``-class
models) regularization stays light, because small detectors underfit large
datasets rather than overfit them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from torch import nn

from lofop.core.exceptions import LofopError
from lofop.core.logging import get_logger

logger = get_logger(__name__)

RECIPES = ("coco", "finetune")

#: Keys of a recipe that configure the training dataset.
DATASET_KEYS = ("strong_augment", "mosaic_probability", "affine_scale", "affine_translate",
                "mixup_probability", "copy_paste_probability")


@dataclass
class Recipe:
    """Resolved settings of one recipe for one model.

    Attributes:
        name: ``"coco"`` or ``"finetune"``.
        family: ``"cnn"`` or ``"query"``.
        size: ``"tiny"`` (< 3.5 M parameters), ``"small"`` (< 8 M) or ``"large"``.
        trainer: :class:`~lofop.training.Trainer` keyword arguments.
        dataset: :class:`~lofop.training.DetectionTorchDataset` keyword arguments.
        drop_path: Peak stochastic-depth rate (see :func:`attach_drop_path`).
    """

    name: str
    family: str
    size: str
    trainer: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, Any] = field(default_factory=dict)
    drop_path: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """Everything the recipe sets, flat (stored in checkpoints)."""
        return {"recipe": self.name, "family": self.family, "size": self.size,
                **self.trainer, **self.dataset, "drop_path": self.drop_path}


def _family(model: nn.Module) -> str:
    from lofop.models import LofopQuery

    return "query" if isinstance(model, LofopQuery) else "cnn"


def _size(model: nn.Module) -> str:
    count = sum(p.numel() for p in model.parameters())
    return "tiny" if count < 3_500_000 else "small" if count < 8_000_000 else "large"


def resolve_recipe(name: str, model: nn.Module, *, epochs: int,
                   options: dict[str, Any] | None = None) -> Recipe:
    """The settings of recipe ``name`` for ``model``, for a run of ``epochs``.

    ``options`` replaces single values (a trainer or dataset key, or
    ``drop_path``); an unknown key raises :class:`LofopError`.
    """
    if name not in RECIPES:
        raise LofopError(f"Unknown training recipe {name!r}", context={"recipes": list(RECIPES)})
    family, size = _family(model), _size(model)
    pick = {"tiny": 0, "small": 1, "large": 2}[size]
    close = max(0, min(15, epochs // 10))
    if family == "cnn":
        if name == "coco":
            trainer = {"optimizer": "SGD", "lr": 0.01, "momentum": 0.937, "nesterov": True,
                       "weight_decay": 5e-4, "no_decay_norm_bias": True, "warmup_epochs": 3.0,
                       "close_mosaic_epochs": close, "clip_grad_norm": 10.0}
            dataset = {"strong_augment": True, "mosaic_probability": 1.0,
                       "affine_scale": (0.5, 1.5), "affine_translate": 0.1,
                       "mixup_probability": (0.0, 0.05, 0.15)[pick],
                       "copy_paste_probability": (0.1, 0.1, 0.3)[pick]}
            drop_path = (0.0, 0.05, 0.1)[pick]
        else:
            trainer = {"optimizer": "SGD", "lr": 0.002, "momentum": 0.937, "nesterov": True,
                       "weight_decay": 5e-4, "no_decay_norm_bias": True, "warmup_epochs": 1.0,
                       "close_mosaic_epochs": close, "clip_grad_norm": 10.0}
            dataset = {"strong_augment": True, "mosaic_probability": 0.5,
                       "affine_scale": (0.7, 1.3), "affine_translate": 0.1,
                       "mixup_probability": 0.0, "copy_paste_probability": 0.1}
            drop_path = 0.0
    else:
        lr = 2e-4 if name == "coco" else 1e-4
        trainer = {"optimizer": "AdamW", "lr": lr, "weight_decay": 1e-4,
                   "no_decay_norm_bias": True,
                   # 0.1x protects a trained backbone; from scratch it must learn too.
                   "backbone_lr_scale": 1.0 if name == "coco" else 0.1,
                   "warmup_epochs": 2.0 if name == "coco" else 1.0,
                   "close_mosaic_epochs": close, "clip_grad_norm": 0.1}
        dataset = {"strong_augment": True, "mosaic_probability": 0.5,
                   "affine_scale": (0.5, 1.5) if name == "coco" else (0.7, 1.3),
                   "affine_translate": 0.1,
                   "mixup_probability": (0.0, 0.05, 0.1)[pick] if name == "coco" else 0.0,
                   "copy_paste_probability": 0.1}
        drop_path = 0.0
    recipe = Recipe(name, family, size, trainer, dataset, drop_path)
    for key, value in (options or {}).items():
        if key == "drop_path":
            recipe.drop_path = float(value)
        elif key in recipe.dataset or key in DATASET_KEYS:
            recipe.dataset[key] = value
        elif key in recipe.trainer or key in ("momentum", "nesterov", "backbone_lr_scale"):
            recipe.trainer[key] = value
        else:
            raise LofopError(f"recipe_options has an unknown key {key!r}",
                             context={"known": sorted([*recipe.trainer, *recipe.dataset,
                                                       "drop_path"])})
    return recipe


class DropPathHooks:
    """Stochastic depth on residual blocks, as removable forward hooks.

    While the model trains, each block's residual branch is skipped for a
    random part of the batch (rate ``p``) and kept, scaled by ``1 / (1 - p)``,
    for the rest. Rates grow linearly with depth to ``rate`` at the last
    block. In eval mode the hooks do nothing, and they add no parameters, so
    checkpoints, ``fuse()`` and export are unchanged. Call :meth:`remove`
    when training ends.
    """

    def __init__(self, model: nn.Module, rate: float) -> None:
        self.handles: list[Any] = []
        self.rates: list[float] = []
        blocks = _residual_blocks(model)
        if rate <= 0 or not blocks:
            return
        for index, block in enumerate(blocks):
            block_rate = rate * index / max(len(blocks) - 1, 1)
            if block_rate <= 0:
                continue
            self.rates.append(block_rate)
            self.handles.append(block.register_forward_hook(_drop_path_hook(block_rate)))

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def __len__(self) -> int:
        return len(self.handles)


def attach_drop_path(model: nn.Module, rate: float) -> DropPathHooks:
    """Add stochastic depth (peak ``rate``) to the residual blocks of ``model.backbone``."""
    return DropPathHooks(model, rate)


def _residual_blocks(model: nn.Module) -> list[nn.Module]:
    from lofop.models.blocks import FusedMBConv, NeXtBlock

    backbone = getattr(model, "backbone", None)
    if not isinstance(backbone, nn.Module):
        return []
    return [m for m in backbone.modules()
            if isinstance(m, NeXtBlock) or (isinstance(m, FusedMBConv) and m.use_residual)]


def _drop_path_hook(rate: float):
    keep = 1.0 - rate

    def hook(module: nn.Module, inputs: tuple, output: Any) -> Any:
        if not module.training:
            return None
        x = inputs[0]
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep) / keep
        return x + (output - x) * mask

    return hook
