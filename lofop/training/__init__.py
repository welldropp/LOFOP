"""LOFOP training subsystem: torch data bridge, trainer, EMA, checkpoints,
and detection evaluation. Requires the ``lofop[models]`` extra (PyTorch)."""

from lofop.core.exceptions import missing_dependency

try:
    import torch  # noqa: F401  (checked first so a missing extra gets a clear error)
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise missing_dependency("PyTorch", "models", feature="lofop.training") from exc

from lofop.training.checkpoint import CheckpointManager
from lofop.training.coco import evaluate_coco
from lofop.training.ema import ModelEMA
from lofop.training.evaluator import (
    EVAL_SCORE_THRESHOLD,
    DetectionMetrics,
    evaluate_detections,
    evaluation_threshold,
    with_mask_iou,
)
from lofop.training.hooks import TensorBoardHook, attach_tensorboard
from lofop.training.recipes import RECIPES, Recipe, attach_drop_path, resolve_recipe
from lofop.training.schedulers import build_scheduler
from lofop.training.torch_data import (
    DetectionTorchDataset,
    detection_collate,
    image_to_tensor,
    tensor_to_image,
)
from lofop.training.trainer import Trainer, parameter_groups, warmup_cosine_lr

__all__ = [
    "EVAL_SCORE_THRESHOLD",
    "evaluation_threshold",
    "Trainer",
    "warmup_cosine_lr",
    "parameter_groups",
    "RECIPES",
    "Recipe",
    "resolve_recipe",
    "attach_drop_path",
    "build_scheduler",
    "TensorBoardHook",
    "attach_tensorboard",
    "DetectionTorchDataset",
    "detection_collate",
    "image_to_tensor",
    "tensor_to_image",
    "ModelEMA",
    "CheckpointManager",
    "DetectionMetrics",
    "evaluate_detections",
    "evaluate_coco",
    "with_mask_iou",
]
