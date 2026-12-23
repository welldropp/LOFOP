"""LOFOP Python SDK: the high-level, one-import API.

Everything the framework can do -- build a detector, train it, run inference
on images, evaluate, export -- through one documented class::

    from lofop import LOFOP

    model = LOFOP("lofop-s", num_classes=2)
    model.train(data="data.yaml", epochs=50, imgsz=640)
    for result in model.predict("photos/", stream=True):
        print(result.names, result.scores, result.speed)
    model.export(format="onnx")

    deployed = LOFOP("runs/export/model.onnx")   # torch-free, same interface

:class:`Detector` is the PyTorch model class ``LOFOP(...)`` returns for
variant names, configs and ``.pt`` checkpoints; ``LOFOP("x.onnx")`` returns
an :class:`~lofop.api.OnnxModel` instead. Both share ``predict``/``track``
and return :class:`~lofop.deploy.postprocess.Results`.

The SDK wraps the lower layers (registries, configs, trainer, deploy) without
hiding them: ``Detector.model`` is the underlying torch module, and every
lower-level API remains public for users who need more control. Requires the
``lofop[models]`` extra (PyTorch). Full guide: docs/sdk.md.
"""

from __future__ import annotations

import contextlib
import dataclasses
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Union

from lofop.core.exceptions import missing_dependency

try:
    import torch  # checked first so a missing extra gets a clear error
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise missing_dependency("PyTorch", "models", feature="lofop.Detector") from exc

from PIL import Image

import lofop.models  # noqa: F401  (registers model components)
from lofop.api import LOFOP, OnnxModel, write_new_image
from lofop.capabilities import check_training
from lofop.core.config import Config
from lofop.core.device import resolve_device
from lofop.core.exceptions import DataError, LofopError, ModelError
from lofop.core.logging import get_logger
from lofop.data.dataset import Dataset
from lofop.data.visualize import tile_images
from lofop.deploy.exporters import ExportConfig, prepare_export
from lofop.deploy.postprocess import Detections, Results, render_annotations
from lofop.models.blocks import has_folded
from lofop.models.detector import LofopDetect
from lofop.models.query_detector import LofopQuery
from lofop.ops.preprocess import (
    LetterboxMeta,
    letterbox_geometry,
    nonempty_boxes,
    unletterbox_boxes,
)
from lofop.registries import HUB
from lofop.training.torch_data import letterbox_image, letterbox_tensor, tensor_to_image
from lofop.version import __version__
from lofop.zoo import CONFIG_DIR, EXCLUDED_FAMILIES, NATIVE_MODELS, native_variant, public_name

__all__ = [
    "LOFOP", "Detector", "OnnxModel", "TrainConfig", "ExportConfig",
    "Results", "Detections", "load_checkpoint_state",
]

_CONFIG_DIR = CONFIG_DIR
# Config stems of every native variant (lofop.zoo maps public names to these).
_VARIANTS = tuple(dict.fromkeys(NATIVE_MODELS.values()))

# Every model the SDK can drive. LofopQuery is not a LofopDetect subclass --
# it is a separate set-prediction model with the same predict/train contract.
_DETECTOR_TYPES = (LofopDetect, LofopQuery)

_CHECKPOINT_SUFFIXES = (".pt", ".pth")
_DEFAULT_NUM_CLASSES = 80
_DEFAULT_IMAGE_SIZE = 640
# Version of the "lofop" record stored in checkpoints.
_CHECKPOINT_FORMAT = 1

ImageSource = Union[str, Path, "Image.Image", torch.Tensor]

logger = get_logger(__name__)

# Earlier private names, kept for code that reached into the module.
_render_annotations = render_annotations
_write_new_file = write_new_image


@dataclass
class TrainConfig:
    """Training options for :meth:`Detector.train`, with IDE-visible defaults.

    Every field can also be passed to ``train()`` as a keyword argument;
    ``imgsz``, ``batch`` and ``project`` are accepted as aliases of
    ``image_size``, ``batch_size`` and ``checkpoint_dir``. Keywords that are
    not fields go to :class:`~lofop.training.Trainer` through ``extra``.

    Attributes:
        data: Training data: a :class:`~lofop.data.Dataset`; a mapping or
            YAML file with ``format``, ``train_source`` (or ``train``),
            optional ``val_source`` (or ``val``), ``image_root``,
            ``image_size`` and ``strong_augment`` -- the ``data:`` section of
            a training config, which may also be given whole.
        val_data: Validation :class:`~lofop.data.Dataset`, with ``data`` as a
            dataset.
        data_format, train_source, val_source, image_root, train_data: The
            earlier way to name the data; still accepted.
        image_size: Train (and from then on predict) at this resolution;
            defaults to the detector's.
        strong_augment: Mosaic + colour jitter on top of the default flip.
        epochs, batch_size, lr, optimizer, weight_decay, warmup_epochs,
        scheduler, amp, workers, patience, eval_interval, grad_accum_steps,
        close_mosaic_epochs, sync_batchnorm, checkpoint_dir: As for
            :class:`~lofop.training.Trainer`.
        resume: Continue an interrupted run: ``True`` for
            ``checkpoint_dir/last.pt``, or a checkpoint path. Restores the
            weights, optimizer, learning-rate schedule, AMP scaler, EMA and
            position (see :meth:`Detector.stop_training`).
        recipe: Tested settings for this model family, see
            :mod:`lofop.training.recipes`: ``"coco"`` (training from scratch
            on a large dataset) or ``"finetune"`` (continuing from trained
            weights). Sets the optimizer, regularization and augmentation;
            every keyword passed to ``train()`` still wins. ``None`` (the
            default) trains exactly as without recipes.
        recipe_options: Replaces single recipe values, e.g.
            ``{"mixup_probability": 0.1, "drop_path": 0.05}``.
        extra: Further :class:`~lofop.training.Trainer` keyword arguments.
    """

    data: Any = None
    val_data: Dataset | None = None
    train_data: Dataset | None = None
    data_format: str | None = None
    train_source: str | Path | None = None
    val_source: str | Path | None = None
    image_root: str | Path | None = None
    image_size: int | None = None
    strong_augment: bool | None = None
    epochs: int = 100
    batch_size: int = 16
    lr: float = 0.01
    optimizer: str = "SGD"
    weight_decay: float = 5e-4
    warmup_epochs: float = 1.0
    scheduler: str = "warmup_cosine"
    amp: bool = True
    workers: int = 2
    patience: int | None = None
    grad_accum_steps: int = 1
    close_mosaic_epochs: int = 0
    sync_batchnorm: bool = True
    checkpoint_dir: str | Path = "runs/train"
    resume: bool | str | Path | None = None
    recipe: str | None = None
    recipe_options: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    eval_interval: int = 1

    # Keyword aliases accepted by train() and from_kwargs().
    ALIASES = {"imgsz": "image_size", "batch": "batch_size", "project": "checkpoint_dir"}
    # Fields handed to the Trainer under the same name.
    TRAINER_FIELDS = (
        "epochs", "batch_size", "lr", "optimizer", "weight_decay", "warmup_epochs",
        "scheduler", "amp", "workers", "patience", "eval_interval", "grad_accum_steps",
        "close_mosaic_epochs", "sync_batchnorm", "checkpoint_dir",
    )

    @classmethod
    def from_kwargs(cls, base: TrainConfig | None = None, **kwargs: Any) -> TrainConfig:
        """A copy of ``base`` (or the defaults) with ``kwargs`` applied.

        Unknown keys land in ``extra`` and reach the Trainer unchanged.
        """
        config = dataclasses.replace(base) if base is not None else cls()
        names = {item.name for item in dataclasses.fields(cls)} - {"extra"}
        extra = dict(config.extra)
        for key, value in kwargs.items():
            key = cls.ALIASES.get(key, key)
            if key in names:
                setattr(config, key, value)
            else:
                extra[key] = value
        config.extra = extra
        return config

    def trainer_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for :class:`~lofop.training.Trainer`."""
        kwargs = {name: getattr(self, name) for name in self.TRAINER_FIELDS}
        kwargs.update(self.extra)
        return kwargs


def _resolve_model_spec(model: str | Path | Config | dict) -> Config:
    """Turn a variant name / YAML path / mapping into a full model config."""
    if isinstance(model, (Config, dict)):
        cfg = model if isinstance(model, Config) else Config(model)
        return cfg if "model" in cfg else Config({"model": cfg.to_dict()})
    name = str(model)
    if Path(name).suffix.lower() in (".yaml", ".yml"):
        path = Path(name)
        if not path.is_file():
            raise LofopError("Model config not found", context={"path": name})
        return Config.load(path, resolve=False)
    stem = native_variant(name)
    if stem is None:
        raise LofopError(
            f"Unknown model {model!r}",
            context={
                "variants": [n for n in NATIVE_MODELS if "-v1" not in n],
                "aliases": "earlier names such as lofop-detect-s, lofop-detect-ex still work",
            },
        )
    return Config.load(_CONFIG_DIR / f"{stem}.yaml", resolve=False)


def _source_image(source: ImageSource) -> Image.Image:
    """The original-resolution RGB image behind one predict input."""
    from lofop.data.pixels import array_to_image, to_rgb

    if isinstance(source, torch.Tensor):
        return tensor_to_image(source).convert("RGB")
    if isinstance(source, Image.Image):
        return to_rgb(source)
    if getattr(source, "ndim", None) in (2, 3):  # an HWC array (e.g. a video frame)
        return array_to_image(source)
    from lofop.data.orientation import open_image

    try:
        return open_image(source)
    except OSError as exc:
        raise DataError(f"Cannot load image: {exc}", context={"path": str(source)}) from exc


def _read_checkpoint(path: str | Path) -> tuple[dict, dict | None]:
    """``(best weights, LOFOP record or None)`` from a checkpoint file."""
    path = Path(path)
    if not path.is_file():
        raise ModelError("Checkpoint not found", context={"path": str(path)})
    # weights_only=True: a checkpoint holds tensors and plain data only, so a
    # crafted file cannot run code while it is read.
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # pickle.UnpicklingError, RuntimeError, EOFError, ...
        raise ModelError(
            "Cannot read this checkpoint: the file is damaged, is not a PyTorch checkpoint, "
            "or holds objects other than tensors and plain data",
            context={"path": str(path), "reason": (str(exc) or type(exc).__name__)
                     .splitlines()[0][:200]},
        ) from exc
    record = None
    if isinstance(payload, dict):
        record = payload.get("lofop") or (payload.get("extra") or {}).get("lofop")
    if isinstance(payload, dict) and "ema" in payload:
        return payload["ema"]["module"], record
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"], record
    return payload, record


def _checked_image_size(value: Any) -> int:
    """``value`` as an input size: one positive whole number."""
    try:
        size = int(value)
        usable = size == float(value) and size > 0
    except (TypeError, ValueError):
        usable = False
    if not usable:
        raise ModelError("image_size must be one positive whole number, such as 640 (images "
                         "are letterboxed to a square)", context={"image_size": value})
    return size


@contextlib.contextmanager
def _explain_image_size(size: int):
    """Turn the tensor-shape error of an unusable input size into one that names it.

    Which sizes work depends on the architecture: multiples of 32 always do,
    others only in some families, so nothing is refused up front.
    """
    try:
        yield
    except RuntimeError as exc:
        if size % 32 == 0 or "size of tensor" not in str(exc):
            raise
        near = max(32, round(size / 32) * 32)
        raise ModelError(f"This model cannot run at image_size={size}; use a multiple of 32, "
                         f"such as {near}", context={"reason": str(exc).splitlines()[0]}) from exc


def load_checkpoint_state(path: str | Path) -> dict:
    """Read a LOFOP training checkpoint and return the best weights in it.

    Prefers the EMA weights (they evaluate higher) and falls back to the raw
    model weights, so ``best.pt``/``last.pt`` from :class:`~lofop.training.Trainer`
    and plain ``state_dict`` files all load.
    """
    return _read_checkpoint(path)[0]


def _hub_weights(model: Any, *, pretrained: bool, checkpoint: Any) -> Any:
    """``model``, or the hub checkpoint it names (``"lofop-n.pt"``, ``pretrained=True``)."""
    from lofop.weights import pretrained_weights, resolve_weights

    if not isinstance(model, (str, Path)):
        if pretrained:
            raise ModelError("pretrained=True needs a variant name, e.g. LOFOP('lofop-n', "
                             "pretrained=True)")
        return model
    suffix = Path(str(model)).suffix.lower()
    if suffix in _CHECKPOINT_SUFFIXES:
        return resolve_weights(model) or model
    if not pretrained:
        return model
    stem = native_variant(model) if not suffix else None
    if stem is None:
        raise ModelError(
            "pretrained=True needs a variant name, e.g. LOFOP('lofop-n', pretrained=True)",
            context={"model": str(model)},
        )
    if checkpoint is not None:
        raise ModelError("Pass pretrained=True or checkpoint=, not both")
    return pretrained_weights(public_name(stem), ".pt")


def _refuse_removed_backbone(cfg: Config) -> None:
    """Explain a config or checkpoint built on the removed LF-BACKV3 backbone."""
    backbone = cfg.model.get("backbone")
    if hasattr(backbone, "get") and backbone.get("type") == "backbone/LFBackV3":
        raise ModelError(
            f"This model {EXCLUDED_FAMILIES['lf-backv3']}. LOFOP 1.3.2 still opens "
            "checkpoints trained with it",
        )


def _is_checkpoint_path(model: Any) -> bool:
    """A ``.pt``/``.pth`` file to load -- or, missing, one that names no variant."""
    if not isinstance(model, (str, Path)):
        return False
    if Path(str(model)).suffix.lower() not in _CHECKPOINT_SUFFIXES:
        return False
    return Path(str(model)).is_file() or native_variant(model) is None


def _hub_name(data: Any) -> str | None:
    """``data`` as a dataset-hub name (``"coco128"``), when it is one and not a file."""
    from lofop.data.hub import DATASETS

    if isinstance(data, str) and not Path(data).exists() and data in DATASETS:
        return data
    return None


def _refuse_unknown_options(extra: dict[str, Any]) -> None:
    """Name a misspelled ``train()`` option before any data is loaded."""
    import difflib
    import inspect

    from lofop.training import Trainer

    known = set(inspect.signature(Trainer).parameters) - {"model", "train_data", "val_data"}
    unknown = sorted(set(extra) - known)
    if not unknown:
        return
    known |= {item.name for item in dataclasses.fields(TrainConfig)} | set(TrainConfig.ALIASES)
    close = [name for key in unknown for name in difflib.get_close_matches(key, known, n=1)]
    hint = f"; did you mean {', '.join(close)}?" if close else ""
    raise LofopError(f"Unknown train() option(s): {', '.join(unknown)}{hint}",
                     context={"options": sorted(known - {"extra"})})


def _data_spec(data: Any, splits: tuple[str, ...] = ("train", "val")) -> Config:
    """A ``data:`` mapping from a hub name, a mapping, a data YAML, or a training config.

    A dataset-hub name resolves to its prepared copy; small datasets
    (``coco128``) download on first use, large ones must be downloaded first
    (see :func:`lofop.data.resolve_dataset`).
    """
    from lofop.data.hub import expand_data

    if _hub_name(data) is not None:
        return Config(expand_data(data, splits))
    if isinstance(data, (str, Path)):
        spec = Config.load(Path(data))
    else:
        spec = data if isinstance(data, Config) else Config(dict(data))
    nested = spec.get("data") if "data" in spec else None
    if isinstance(nested, Config):
        spec = nested
    elif isinstance(nested, str):  # ``data: coco128`` in a training config
        return _data_spec(nested, splits)
    if "dataset" in spec:  # ``{"dataset": "coco", "image_size": 640}``
        spec = Config(expand_data(spec.to_dict(), splits))
    return spec


def _load_split(data: Any, split: str) -> Dataset:
    """One split of ``data`` (a hub name or a ``data:`` mapping / YAML) as a Dataset."""
    from lofop.data import load_dataset

    spec = _data_spec(data, splits=(split,))
    source = spec.get(f"{split}_source", spec.get(split))
    if not source:
        raise LofopError(f"The data has no {split!r} split",
                         context={"keys": sorted(spec.to_dict())})
    root = spec.get(f"{split}_image_root") or spec.get("image_root")
    return load_dataset(spec.get("format", "coco"), source,
                        **({"image_root": root} if root else {}))


def _refuse_fused_training(model: Any) -> None:
    """Raise when ``model`` has been fused for inference."""
    if has_folded(model):
        raise LofopError(
            "This model was fused for inference (fuse() folded its batch-norms and "
            "merged its RepConv branches), so it cannot be trained. Train the unfused "
            "model, or rebuild it from its unfused checkpoint, and call fuse() afterwards"
        )


def _load_weights(model: Any, state: dict, *, fused: bool, source: Any) -> None:
    """Load ``state`` into ``model``, fusing the model first for fused checkpoints.

    Checkpoints saved before LOFOP recorded ``fused`` are recognised by their
    keys: when a plain load fails, the model is fused and the load retried.

    Weights without an NMS-free head's one-to-one branch (a bare
    ``state_dict`` from LOFOP 1.3, loaded into ``lofop-n``-style
    architectures that now have the branch) load into everything else; the
    model then decodes its trained one-to-many branch with NMS
    (``nms_mode="greedy"``), and a warning says that NMS-free decoding needs
    more training.
    """
    if fused:
        model.fuse()
    try:
        model.load_state_dict(state)
        return
    except RuntimeError as exc:
        error = exc
    if _lacks_one_to_one_branch(model, state):
        model.load_state_dict(state, strict=False)
        model.nms_mode = "greedy"
        logger.warning(
            "%s has no weights for the NMS-free one-to-one branch (saved by "
            "LOFOP 1.3 or earlier, or trained with nms_free off); decoding its one-to-many "
            "branch with NMS. Fine-tune it before using nms_mode='one_to_one'.", source,
        )
        return
    if not fused and not has_folded(model):
        model.fuse()
        try:
            model.load_state_dict(state)
            return
        except RuntimeError:
            pass
    raise ModelError(
        "The checkpoint's weights do not fit this architecture: "
        + str(error).splitlines()[0],
        context={"checkpoint": str(source)},
    ) from error


def _check_keypoints(dataset: Dataset, expected: int) -> None:
    """Refuse to train a pose model on a dataset without its number of keypoints."""
    from lofop.training.torch_data import keypoint_counts

    counts = sorted(keypoint_counts(dataset))
    if not counts:
        raise LofopError(
            "Pose training needs keypoints, and no object of this dataset has any. Label them "
            "(COCO \"keypoints\"), or train boxes with LOFOP('lofop-n')",
            context={"dataset": dataset.name})
    if counts != [expected]:
        raise LofopError(
            f"This pose model predicts {expected} keypoints per object and the dataset has "
            f"{' or '.join(map(str, counts))}; build it to match with "
            f"LOFOP(..., num_keypoints={counts[0]})", context={"dataset": dataset.name})


#: State-dict prefixes of the one-to-one branch: boxes and classes, masks, keypoints.
_ONE_TO_ONE_KEYS = ("head.one_to_one.", "mask_head.o2o_", "keypoint_head.o2o_")


def _lacks_one_to_one_branch(model: Any, state: dict) -> bool:
    """Whether ``state`` fits ``model`` but for its one-to-one head branch."""
    head = getattr(model, "head", None)
    if not getattr(head, "nms_free", False) or not isinstance(state, dict):
        return False
    expected = model.state_dict()
    missing = set(expected) - set(state)
    if set(state) - set(expected) or not missing:
        return False
    if not all(key.startswith(_ONE_TO_ONE_KEYS) for key in missing):
        return False
    return all(
        getattr(value, "shape", None) == expected[key].shape for key, value in state.items()
    )


def _model_name(model: Any) -> str:
    """A display name for what ``Detector(model)`` was given."""
    if isinstance(model, (str, Path)):
        stem = native_variant(model)
        if stem is not None and not Path(str(model)).is_file():
            return public_name(stem)
        return Path(str(model)).stem
    if isinstance(model, torch.nn.Module):
        return type(model).__name__
    spec = model.get("model") if hasattr(model, "get") else None
    kind = spec.get("type") if hasattr(spec, "get") else None
    return str(kind).rsplit("/", 1)[-1] if kind else "model"


def _dataset_class_names(torch_ds: Any, dataset: Dataset) -> list[str]:
    """Class names in the label order ``torch_ds`` trains with."""
    index_of = torch_ds.class_index
    names_by_index = {index_of[c.id]: c.name for c in dataset.categories if c.id in index_of}
    return [names_by_index.get(i, str(i)) for i in range(len(index_of))]


class Detector(LOFOP):
    """A LOFOP object detector with a task-level API (PyTorch).

    Args:
        model: What to build. One of:

            * a variant name -- detection ``"lofop-n" | "lofop-s" |
              "lofop-m" | "lofop-ex"``, segmentation ``"lofop-seg" |
              "lofop-s-seg" | "lofop-ex-seg"``, pose ``"lofop-pos" |
              "lofop-s-pose" | "lofop-ex-pose"``, edge ``"lofop-mb-n" |
              "lofop-mb-s"``, NMS-free ``"lofop-q-n" | "lofop-q-s" |
              "lofop-mbq-n"`` (see :func:`lofop.zoo.list_models`). Short
              forms (``"s"``, ``"n-seg"``) and the earlier
              ``"lofop-detect-*"`` names still work. Append ``-v1``
              (``"lofop-s-v1"``) for the LOFOP 1.2 architecture, which
              checkpoints trained before 1.3 need. A name with a ``.pt``
              suffix (``"lofop-n.pt"``) loads that file when it exists, else
              the cached or downloaded hub weights (:mod:`lofop.weights`);
            * a path to a model config YAML;
            * a ``.pt`` checkpoint written by this SDK or by a training run
              (LOFOP 1.3 or later): the architecture, class names and image
              size are read from it;
            * a :class:`~lofop.core.config.Config`/dict with a ``model`` spec;
            * an already-built :class:`~lofop.models.LofopDetect` module.
        num_classes: Object categories the head predicts (default: the
            number of ``class_names`` when given, else 80).
            Ignored when ``model`` is a built module or a checkpoint.
        checkpoint: Optional path to trained weights (``best.pt``,
            ``last.pt``, or a bare ``state_dict``) for the architecture
            ``model`` names; EMA weights are used automatically when present.
        class_names: Optional label names, used to attach names to
            predictions; defaults to the checkpoint's, else ``"class_<i>"``.
        image_size: Inference resolution (default 640, or the checkpoint's).
            Images are letterboxed to this square -- the same transform
            training, ``lofop.runtime`` and the C++ SDK use -- and results
            are mapped back to original pixels.
        device: ``"cpu"`` / ``"cuda"``; auto-selects CUDA when available.
        num_keypoints: Keypoints per instance for pose variants (default 17,
            the COCO person skeleton). Ignored by detection/segmentation
            models.
        pretrained: Load the variant's released weights from the LOFOP hub
            (``LOFOP("lofop-n", pretrained=True)`` is ``LOFOP("lofop-n.pt")``);
            raises :class:`LofopError` when they have not been published.
        nms_mode: Duplicate-removal strategy of the CNN variants.
            ``"greedy"`` (the default) is class-aware NMS, ``"soft"`` decays
            scores instead (better in crowds), and ``"free"`` keeps 3x3 score
            peaks. ``"one_to_one"`` needs no NMS: it keeps the top-scoring
            locations of the one-to-one head branch that ``lofop-n/s/m/ex``,
            their seg / pose variants and ``lofop-mb-n/s`` also train.
            Checkpoints remember the mode.

    Attributes:
        model: The underlying :class:`LofopDetect` torch module -- fully
            accessible for anything the SDK does not cover.
        events: This detector's :class:`~lofop.core.events.EventBus`; see
            :meth:`add_callback`.
    """

    def __init__(
        self,
        model: str | Path | Config | dict | LofopDetect | LofopQuery = "lofop-s",
        *,
        num_classes: int | None = None,
        checkpoint: str | Path | None = None,
        class_names: Sequence[str] | None = None,
        image_size: int | None = None,
        device: str | None = None,
        num_keypoints: int | None = None,
        nms_mode: str | None = None,
        pretrained: bool = False,
    ) -> None:
        model = _hub_weights(model, pretrained=pretrained, checkpoint=checkpoint)
        self.device = resolve_device(device)
        self.dtype = torch.float32
        self.trainer = None  # the Trainer of the latest train() call
        self._training = False
        self._stop_request: bool | None = None
        self._init_events()
        record: dict | None = None
        state: dict | None = None
        self.name = _model_name(model)
        if _is_checkpoint_path(model):
            if checkpoint is not None:
                raise ModelError("Pass a checkpoint as model or as checkpoint=, not both")
            state, record = _read_checkpoint(model)
            if not record or "config" not in record:
                raise ModelError(
                    f"{model} does not record its architecture (it was saved before "
                    "LOFOP 1.3 or outside the SDK); name the architecture and pass the "
                    "file as checkpoint=, e.g. Detector('s-v1', checkpoint=..., num_classes=N)",
                    context={"checkpoint": str(model)},
                )
            checkpoint = model
            self.name = str(record.get("model_name") or self.name)
            model = record["config"]
            num_classes = None  # the stored config already fixes the head
        self.image_size = _checked_image_size(
            image_size or (record or {}).get("image_size") or _DEFAULT_IMAGE_SIZE
        )
        self.model_config: dict | None = None
        if isinstance(model, _DETECTOR_TYPES):
            self.model = model
        else:
            cfg = _resolve_model_spec(model)
            if num_classes is None and class_names is not None and record is None:
                num_classes = len(class_names)  # the names fix the head size
            if num_classes is not None or "num_classes" not in cfg:
                cfg.num_classes = num_classes or _DEFAULT_NUM_CLASSES
            if num_keypoints is not None and "num_keypoints" in cfg:
                cfg.num_keypoints = num_keypoints
            cfg.resolve()
            _refuse_removed_backbone(cfg)
            self.model_config = {"model": cfg.model.to_dict()}
            self.model = HUB.build(cfg.model)
        stored_names = (record or {}).get("class_names")
        if class_names is None and stored_names:
            class_names = stored_names
        if class_names is not None and len(class_names) != self.model.head.num_classes:
            raise ModelError(
                "class_names length must match num_classes",
                context={"names": len(class_names), "classes": self.model.head.num_classes},
            )
        self.class_names = list(class_names) if class_names else [
            f"class_{i}" for i in range(self.model.head.num_classes)
        ]
        if nms_mode is not None:
            if isinstance(self.model, LofopQuery):
                raise ModelError(
                    "nms_mode does not apply to the NMS-free query variants; "
                    "they never run a suppression pass",
                    context={"model": type(self.model).__name__},
                )
            if nms_mode not in LofopDetect._NMS_MODES:
                raise ModelError(
                    "Unknown nms_mode",
                    context={"got": nms_mode, "known": list(LofopDetect._NMS_MODES)},
                )
            self.model.nms_mode = nms_mode
        if checkpoint is not None:
            _load_weights(
                self.model,
                state if state is not None else load_checkpoint_state(checkpoint),
                fused=bool((record or {}).get("fused")),
                source=checkpoint,
            )
            logger.info("Loaded weights from %s", checkpoint)
        self.model.to(self.device).eval()

    @classmethod
    def load(cls, path: str | Path, **kwargs: Any) -> Detector:
        """Rebuild a detector from a checkpoint that records its architecture.

        Same as ``Detector(path, **kwargs)``; see :class:`Detector`.
        """
        return cls(path, **kwargs)

    # -- inference ---------------------------------------------------------

    @property
    def default_conf(self) -> float:
        return float(self.model.score_threshold)

    def _infer(self, image: Any, score_threshold: float) -> Results:
        old_threshold = self.model.score_threshold
        self.model.score_threshold = score_threshold
        try:
            return self._predict_one(image)
        finally:
            self.model.score_threshold = old_threshold

    def _predict_one(self, source: ImageSource) -> Results:
        start = time.perf_counter()
        original = None if isinstance(source, torch.Tensor) else _source_image(source)
        tensor, meta = (
            letterbox_tensor(source.detach().cpu(), self.image_size)
            if original is None else letterbox_image(original, self.image_size)
        )
        batch = tensor.unsqueeze(0).to(self.device, dtype=self.dtype)
        prepared = time.perf_counter()
        with _explain_image_size(self.image_size):
            raw = _as_float32(self.model.predict(batch)[0])
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        inferred = time.perf_counter()
        # Same inverse geometry, same kernel, same zero-area rule as
        # lofop.runtime and the C++ SDK.
        mapped = unletterbox_boxes(raw["boxes"].cpu().tolist(), meta)
        keep = nonempty_boxes(mapped)
        boxes = [mapped[i] for i in keep]
        index = torch.as_tensor(keep, dtype=torch.long)
        scores = raw["scores"].cpu()[index].tolist()
        labels = raw["labels"].cpu()[index].tolist()
        width, height = meta.width, meta.height
        masks = None
        if "masks" in raw:
            masks = _masks_in_original_pixels(raw["masks"].cpu()[index], meta, self.image_size)
        keypoints = None
        if "keypoints" in raw:  # pose: undo padding and scale
            keypoints = raw["keypoints"].cpu()[index].clone()
            keypoints[..., 0] = (keypoints[..., 0] - meta.pad_left) / meta.scale
            keypoints[..., 1] = (keypoints[..., 1] - meta.pad_top) / meta.scale
            keypoints = keypoints.tolist()
        done = time.perf_counter()
        return Results(
            boxes=boxes, scores=scores, labels=labels, masks=masks, keypoints=keypoints,
            class_names=self.class_names, orig_shape=(height, width),
            speed={
                "preprocess_ms": (prepared - start) * 1e3,
                "inference_ms": (inferred - prepared) * 1e3,
                "postprocess_ms": (done - inferred) * 1e3,
            },
            orig_img=original if original is not None else source,
            source=str(source) if isinstance(source, (str, Path)) else None,
        )

    def _load_image(self, source: ImageSource) -> tuple[torch.Tensor, LetterboxMeta]:
        """Letterbox one input exactly as training and the deployment runtimes do."""
        if isinstance(source, torch.Tensor):
            return letterbox_tensor(source.detach().cpu(), self.image_size)
        return letterbox_image(_source_image(source), self.image_size)

    # -- training / evaluation ----------------------------------------------

    def train(self, config: TrainConfig | Any = None, /, **kwargs: Any):
        """Train this detector; the trained (EMA) weights replace the current ones.

        Pass a :class:`TrainConfig`, flat keyword arguments, or both (the
        keywords win)::

            det.train("coco128", epochs=100)              # the data first, or as data=
            det.train(data="data.yaml", epochs=100, imgsz=640)
            det.train(TrainConfig(data=dataset, epochs=50), lr=0.02)

        Data comes from ``data``: a dataset-hub name (``"coco128"``,
        ``"coco"``, ``"voc"``, ``"objects365"``; see
        :func:`lofop.data.download_dataset`), a :class:`~lofop.data.Dataset`,
        or a ``data:`` mapping / YAML (``format``, ``train_source``,
        ``val_source``, ``image_root``, or per split ``train_image_root`` /
        ``val_image_root``), or, as before, from
        ``train_data``/``val_data`` or ``data_format`` + ``train_source``.
        When the detector still has placeholder class names it adopts the
        dataset's, so predictions and saved checkpoints carry real names.

        Every checkpoint the run writes records the architecture and class
        names, so ``LOFOP("runs/train/best.pt")`` rebuilds this detector.
        Callbacks added with :meth:`add_callback` receive the Trainer's
        events. Keywords that are not :class:`TrainConfig` fields pass to
        :class:`~lofop.training.Trainer`.

        Returns:
            The final :class:`~lofop.training.DetectionMetrics`, or ``None``
            when no validation data was provided.
        """
        if config is not None and not isinstance(config, TrainConfig):
            if kwargs.get("data") is not None:
                raise LofopError("train() got its data twice: as the first argument and as data=")
            kwargs["data"], config = config, None
        check_training("LOFOP", kwargs, kwargs.get("device", getattr(config, "device", None)))
        kwargs.pop("devices", None)  # one: the Trainer's only way outside torchrun
        _refuse_fused_training(self.model)
        self.trainer = None  # this run's Trainer, once built (stop_training)
        self._training, self._stop_request = True, None
        try:
            return self._train(config, **kwargs)
        finally:
            self._training, self._stop_request = False, None

    def _train(self, config: TrainConfig | None, **kwargs: Any):
        from lofop.data import load_dataset
        from lofop.training import DetectionTorchDataset, Trainer

        if self.dtype != torch.float32:
            logger.warning(
                "Training runs in float32 (with AMP on GPUs); converting the %s model "
                "back to float32 -- call .half() again after training", self.dtype,
            )
            self.float()
        cfg = TrainConfig.from_kwargs(config, **kwargs)
        _refuse_unknown_options(cfg.extra)
        train_data, val_data = cfg.train_data, cfg.val_data
        data_format, train_source, val_source = cfg.data_format, cfg.train_source, cfg.val_source
        image_root, strong_augment = cfg.image_root, cfg.strong_augment
        train_root = val_root = None
        image_size = cfg.image_size
        if isinstance(cfg.data, Dataset):
            train_data = cfg.data
        elif cfg.data is not None:
            spec = _data_spec(cfg.data)
            data_format = spec.get("format", data_format)
            train_source = spec.get("train_source", spec.get("train", train_source))
            val_source = spec.get("val_source", spec.get("val", val_source))
            image_root = spec.get("image_root", image_root)
            train_root = spec.get("train_image_root")
            val_root = spec.get("val_image_root")
            image_size = image_size or spec.get("image_size")
            if strong_augment is None:
                strong_augment = spec.get("strong_augment")
        if train_data is None:
            if not (data_format and train_source):
                raise LofopError(
                    "Provide data (a Dataset or a data YAML/mapping), train_data, "
                    "or data_format + train_source",
                )
            def roots(split_root: Any) -> dict[str, Any]:
                chosen = split_root or image_root
                return {"image_root": chosen} if chosen else {}

            train_data = load_dataset(data_format, train_source, **roots(train_root))
            if val_source:
                val_data = load_dataset(data_format, val_source, **roots(val_root))
        if image_size:
            self.image_size = _checked_image_size(image_size)
        recipe = None
        dataset_options: dict[str, Any] = {}
        if cfg.recipe:
            recipe = self._apply_recipe(cfg, config, kwargs)
            dataset_options = {k: v for k, v in recipe.dataset.items() if k != "strong_augment"}
            if strong_augment is None:
                strong_augment = recipe.dataset.get("strong_augment")
        extras = self._task_extras()
        if extras["include_keypoints"]:
            _check_keypoints(train_data, self.model.keypoint_head.num_keypoints)
        train_ds = DetectionTorchDataset(
            train_data, image_size=self.image_size, augment=True,
            strong_augment=bool(strong_augment), **extras, **dataset_options,
        )
        self._adopt_dataset_classes(train_ds, train_data)
        val_ds = (
            DetectionTorchDataset(val_data, image_size=self.image_size,
                                  evaluation_masks=extras["include_masks"])
            if val_data is not None else None
        )
        trainer_kwargs = cfg.trainer_kwargs()
        trainer_kwargs.setdefault("device", str(self.device))
        trainer_kwargs.setdefault("events", self.events)
        if "checkpoint_extra" not in trainer_kwargs:
            record = self._checkpoint_record()
            if recipe is not None:
                record["recipe"] = recipe.as_dict()
            trainer_kwargs["checkpoint_extra"] = {"lofop": record}
        trainer = Trainer(self.model, train_ds, val_ds, **trainer_kwargs)
        if cfg.resume:
            trainer.resume(None if cfg.resume is True else cfg.resume)
        self.trainer = trainer
        if self._stop_request is not None:
            trainer.request_stop(immediate=self._stop_request)
        drop_path = None
        if recipe is not None and recipe.drop_path > 0:
            from lofop.training.recipes import attach_drop_path

            drop_path = attach_drop_path(self.model, recipe.drop_path)
        try:
            with _explain_image_size(self.image_size):
                metrics = trainer.fit()
        finally:
            if drop_path is not None:
                drop_path.remove()
        self.model.load_state_dict(trainer.ema.module.state_dict())
        self.model.to(self.device).eval()
        return metrics

    def _apply_recipe(self, cfg: TrainConfig, base: TrainConfig | None,
                      kwargs: dict[str, Any]) -> Any:
        """Fill ``cfg`` with the recipe's trainer settings the caller did not set."""
        from lofop.training.recipes import resolve_recipe

        recipe = resolve_recipe(cfg.recipe, self.model, epochs=cfg.epochs,
                                options=cfg.recipe_options)
        explicit = {TrainConfig.ALIASES.get(key, key) for key in kwargs}
        if base is not None:
            defaults = TrainConfig()
            explicit |= {item.name for item in dataclasses.fields(TrainConfig)
                         if getattr(base, item.name) != getattr(defaults, item.name)}
            explicit |= set(base.extra)
        explicit -= set(cfg.recipe_options)  # recipe_options are the caller's choice too
        fields = {item.name for item in dataclasses.fields(TrainConfig)}
        for key, value in recipe.trainer.items():
            if key in explicit and key not in cfg.recipe_options:
                continue
            if key in fields:
                setattr(cfg, key, value)
            else:
                cfg.extra[key] = value
        logger.info("Training recipe %r (%s, %s model): %s", recipe.name, recipe.family,
                    recipe.size, {**recipe.trainer, **recipe.dataset,
                                  "drop_path": recipe.drop_path})
        return recipe

    def stop_training(self, *, immediate: bool = False) -> None:
        """Stop a :meth:`train` call running on another thread, resumably.

        The run finishes its current epoch (``immediate=True``: its current
        optimizer step), saves ``last.pt`` with the full training state and
        returns; ``train(..., resume=True)`` continues it with the same
        learning-rate schedule, AMP scaler, EMA weights and sample order.
        Called before ``train`` has built its trainer, the request applies
        as soon as it has.
        """
        if not self._training:
            return  # nothing to stop
        self._stop_request = immediate
        if self.trainer is not None:
            self.trainer.request_stop(immediate=immediate)

    def _adopt_dataset_classes(self, torch_ds: Any, dataset: Dataset) -> None:
        """Check the dataset fits the head; take its names over placeholders."""
        names = _dataset_class_names(torch_ds, dataset)
        head_classes = self.model.head.num_classes
        if len(names) > head_classes:
            raise ModelError(
                "The dataset has more classes than the model predicts; build the "
                "detector with num_classes set to the dataset's class count",
                context={"dataset_classes": len(names), "model_classes": head_classes},
            )
        placeholders = [f"class_{i}" for i in range(head_classes)]
        if self.class_names == placeholders:
            self.class_names = names + placeholders[len(names):]

    def _checkpoint_record(self) -> dict[str, Any]:
        """What a checkpoint needs to rebuild this detector by itself."""
        record: dict[str, Any] = {
            "format": _CHECKPOINT_FORMAT,
            "lofop_version": __version__,
            "class_names": list(self.class_names),
            "image_size": self.image_size,
            "model_name": self.name,
        }
        if self.model_config is not None:
            record["config"] = self.model_config
            mode = getattr(self.model, "nms_mode", None)  # query models have none
            if mode is not None:
                record["config"] = {**self.model_config, "model": {
                    **self.model_config["model"], "nms_mode": mode}}
        if has_folded(self.model):
            record["fused"] = True  # reloading fuses the rebuilt model first
        return record

    def _task_extras(self) -> dict[str, bool]:
        """Target extras for this model's task, for :class:`DetectionTorchDataset`.

        Task variants pull their extra supervision from the same canonical
        dataset: segmentation rasterizes polygons, pose scales keypoints.
        """
        from lofop.models import LofopDETRSegment, LofopPose, LofopSegment

        return {
            "include_masks": isinstance(self.model, (LofopSegment, LofopDETRSegment)),
            "include_keypoints": isinstance(self.model, LofopPose),
        }

    def preview_batch(
        self,
        data_format: str = "coco",
        source: str | Path | Dataset | None = None,
        image_root: str | Path = "",
        batch_size: int = 4,
        strong_augment: bool = True,
        output_path: str | Path = "runs/preview/batch_preview.png",
        *,
        data: Any = None,
        split: str = "train",
    ) -> Path:
        """Render one augmented training batch, with its targets, to an image grid.

        Builds the same :class:`~lofop.training.DetectionTorchDataset` that
        :meth:`train` would -- this detector's ``image_size``, letterbox and
        task targets -- draws a random batch with its ground-truth boxes and
        class names (plus masks for segmentation and keypoints for pose
        models), and tiles the images into one picture. Use it to check
        labels and augmentation before committing to a long run.

        The dataset is validated first (:func:`lofop.data.validate_dataset`);
        any issues are logged as a warning and the preview still renders
        when it can.

        Args:
            data_format: Dataset format of ``source`` (``coco``/``yolo``/``voc``).
            source: Annotation source for that format, or an already-loaded
                canonical :class:`~lofop.data.Dataset`.
            image_root: Directory the annotation's image paths are relative to.
            batch_size: Images in the batch (capped at the dataset size).
            strong_augment: Preview the strong recipe (mosaic + color jitter)
                instead of the default flip-only one.
            output_path: Where the grid image is written; parent directories
                are created and an existing file at this path is replaced.
            data: Instead of ``data_format`` + ``source``: a dataset-hub name
                (``"coco128"``) or a ``data:`` mapping / YAML, as for
                :meth:`train`. A hub name in ``source`` works too.
            split: The split of ``data`` to preview.

        Returns:
            The path of the written image.
        """
        from torch.utils.data import DataLoader

        from lofop.data import load_dataset, validate_dataset
        from lofop.training import DetectionTorchDataset
        from lofop.training.torch_data import detection_collate

        if batch_size < 1:
            raise LofopError("batch_size must be >= 1", context={"batch_size": batch_size})
        if data is None and _hub_name(source) is not None:
            data, source = source, None
        if data is not None:
            source = _load_split(data, split)
        if isinstance(source, Dataset):
            dataset = source
        elif source is None:
            raise LofopError("preview_batch needs a source: an annotation path or a Dataset")
        else:
            kwargs = {"image_root": image_root} if image_root else {}
            dataset = load_dataset(data_format, source, **kwargs)
        report = validate_dataset(dataset)
        if report.issues:
            shown = "\n".join(f"  {issue}" for issue in report.issues[:10])
            more = len(report.issues) - 10
            if more > 0:
                shown += f"\n  ... and {more} more"
            logger.warning(
                "Dataset check found issues -- fix them before training: %s\n%s",
                report.summary(), shown,
            )
        torch_ds = DetectionTorchDataset(
            dataset, image_size=self.image_size, augment=True,
            strong_augment=strong_augment, **self._task_extras(),
        )
        if len(torch_ds) == 0:
            raise LofopError("Dataset has no samples to preview",
                             context={"dataset": dataset.name})
        loader = DataLoader(
            torch_ds, batch_size=min(batch_size, len(torch_ds)), shuffle=True,
            collate_fn=detection_collate,
        )
        images, targets = next(iter(loader))
        class_names = _dataset_class_names(torch_ds, dataset)
        size = self.image_size
        tiles = []
        for image, target in zip(images, targets):
            masks = None
            if "masks" in target and len(target["masks"]):
                masks = [
                    tensor_to_image(mask > 0.5).resize((size, size), Image.NEAREST)
                    for mask in target["masks"]
                ]
            keypoints = target["keypoints"].tolist() if "keypoints" in target else None
            tiles.append(_render_annotations(
                tensor_to_image(image), target["boxes"].tolist(), target["labels"].tolist(),
                scores=None, class_names=class_names, masks=masks, keypoints=keypoints,
            ))
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tile_images(tiles).save(path)
        logger.info("Saved a %d-image batch preview to %s", len(tiles), path)
        return path

    def evaluate(self, val_data: Any = None, *, batch_size: int = 8, split: str = "val",
                 data: Any = None, conf: float | None = None, verbose: bool = True,
                 protocol: str = "lofop", workers: int | None = None):
        """COCO-protocol evaluation on a canonical dataset.

        ``val_data`` (or ``data=``, the keyword every LOFOP model family
        takes) is a :class:`~lofop.data.Dataset`, a dataset-hub name
        (``"coco"`` evaluates on its ``val`` split; see ``split``) or a
        ``data:`` mapping / YAML, as for :meth:`train`. ``conf`` is the
        lowest score kept (default: the model's threshold, capped at 0.05,
        as for every family); ``verbose`` logs a one-line summary. Both match
        the adapter and OCR models' ``evaluate``, so one call works for all.

        ``protocol="coco"`` scores by the official COCO protocol, for numbers
        to compare with published ones: scores from 0.001, the best 100
        detections per image, boxes in original pixels, and AP by object
        size (``map75``, ``map_small``, ``map_medium``, ``map_large``).
        A segmentation model is scored on its masks too (``mask_map50_95``,
        ``mask_map50``, ...), when the dataset has outlines.
        pycocotools computes it when it is installed
        (``pip install "lofop[coco]"``); see :mod:`lofop.training.coco`.

        ``workers`` processes load the images (``0``: this process does).
        The default uses up to 4 for 64 images or more where that is safe;
        the result does not depend on it.

        Returns:
            :class:`~lofop.training.DetectionMetrics` (``map50``,
            ``map50_95``, ``precision``, ``recall``, ``per_class_ap50``).
        """
        from torch.utils.data import DataLoader

        from lofop.training import (
            DetectionTorchDataset,
            evaluate_coco,
            evaluate_detections,
            evaluation_threshold,
            with_mask_iou,
        )
        from lofop.training.evaluator import score_floor
        from lofop.training.torch_data import (
            LetterboxedImages,
            detection_collate,
            evaluation_workers,
        )

        floor = score_floor(protocol)
        if val_data is None:
            val_data = data
        if val_data is None:
            raise LofopError("evaluate() needs data= (a Dataset, hub name or data: YAML)")
        if not isinstance(val_data, Dataset):
            val_data = _load_split(val_data, split)
        coco = protocol == "coco"
        segment = self._task_extras()["include_masks"]
        samples = DetectionTorchDataset(val_data, image_size=self.image_size,
                                        evaluation_masks=segment and not coco)
        if workers is None:
            workers = evaluation_workers(len(samples), batch_size, self.image_size)
        loader = DataLoader(
            LetterboxedImages(samples) if coco else samples, batch_size=batch_size,
            num_workers=workers,
            collate_fn=LetterboxedImages.collate if coco else detection_collate,
        )
        predictions, targets = [], []
        start = time.perf_counter()
        # mAP needs the low-confidence tail; see EVAL_SCORE_THRESHOLD.
        threshold = (evaluation_threshold(self.model, floor) if conf is None
                     else _score_threshold(self.model, float(conf)))
        with torch.inference_mode(), threshold, _explain_image_size(self.image_size):
            for images, batch_targets in loader:
                results = self.model.predict(images.to(self.device, dtype=self.dtype))
                for result, target in zip(results, batch_targets):
                    result = _as_float32(result)
                    # COCO: the letterbox geometry came in place of the target.
                    result = (_in_original_pixels(result, target, self.image_size) if coco
                              else with_mask_iou(result, target))
                    predictions.append({k: v.cpu() if torch.is_tensor(v) else v
                                        for k, v in result.items()})
                targets.extend(batch_targets)
        if coco:
            metrics = evaluate_coco(predictions, val_data)
        else:
            metrics = evaluate_detections(predictions, targets)
        if verbose:
            logger.info("%s on %s (%d images, %.1fs): %s", self.name,
                        getattr(val_data, "name", "dataset"), len(val_data.samples),
                        time.perf_counter() - start, metrics.summary())
        return metrics

    # -- deployment ----------------------------------------------------------

    def export(
        self,
        path: str | Path | None = None,
        *,
        format: str | None = None,
        half: bool | None = None,
        int8: bool | None = None,
        dynamic: bool | None = None,
        config: ExportConfig | None = None,
        **kwargs: Any,
    ) -> Path:
        """Export through the :data:`~lofop.registries.EXPORTERS` registry.

        Args:
            path: Output file; defaults to ``runs/export/model<suffix>``.
            format: A registered format -- ``onnx`` (default),
                ``openvino``, ``litert``/``tflite``, ``torch_export``
                (``.pt2``), ``torchscript`` (PyTorch before 2.16), or one a
                plugin added; otherwise
                ``config.format``, else inferred from the path suffix.
                Detection, segmentation and pose variants all export.
            half: FP16 export (OpenVINO).
            int8: INT8 export, for plugin formats that support it.
            dynamic: Symbolic batch/height/width axes (ONNX, OpenVINO).
            config: An :class:`ExportConfig`; the arguments above override
                its fields.
            **kwargs: ``image_size``, ``opset``, ``verify`` and ``nms_free``
                set the config fields (``nms_free=True`` insists on an
                NMS-free graph: ``lofop-n/s/m/ex`` (seg and pose too) and
                ``lofop-mb-n/s`` then export their one-to-one branch instead
                of the dense graph for NMS; LF-DETR, its ``-seg`` variants
                and ``lofop-q-*`` always export one); ``fp16`` is an alias of
                ``half``; anything else goes
                to the exporter (``tolerance``, ``exporter="legacy"`` for
                PyTorch's older ONNX exporter, ...).

        Every export records the class names, image size, task, version and
        preprocessing contract in (or beside) the file, so
        ``LOFOP("model.onnx")`` returns named detections -- with masks or
        keypoints for seg / pose models -- with no extra setup.

        Raises:
            LofopError: For an unknown format, or an option it does not
                support (the error lists the formats that do).
        """
        # A CNN detector with both head branches can export either.
        dual = isinstance(self.model, LofopDetect) and self.model.head.nms_free
        exporter, cfg, target = prepare_export(
            path, format=format, half=half, int8=int8, dynamic=dynamic, config=config,
            default_image_size=self.image_size,
            nms_free_graph=None if dual else isinstance(self.model, LofopQuery), **kwargs,
        )
        mode = self.model.nms_mode if dual else None
        if dual and cfg.nms_free is not None and bool(cfg.nms_free) != self.model.nms_free:
            self.model.nms_mode = "one_to_one" if cfg.nms_free else "greedy"
        # Export from float32 weights on the CPU whatever this detector runs
        # at; half=True asks the exporter for FP16 where the format has it.
        model = self.model.cpu().float()
        try:
            with _explain_image_size(int(cfg.image_size)):
                return exporter.export(
                    model, target, cfg,
                    class_names=list(self.class_names), image_size=cfg.image_size,
                    version=__version__, lofop_version=__version__,
                )
        finally:
            if mode is not None:
                self.model.nms_mode = mode
            self.model.to(self.device, dtype=self.dtype)

    def save(self, path: str | Path) -> Path:
        """Write the weights and architecture; ``LOFOP(path)`` reloads them."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": self.model.state_dict(), "lofop": self._checkpoint_record()}, path)
        return path

    # -- device and precision ----------------------------------------------------

    def to(self, device: str | torch.device) -> Detector:
        """Move the model to ``device`` (``"cpu"``, ``"cuda"``, ``"cuda:1"``, ``"mps"``).

        Inputs follow automatically; returns ``self`` so calls chain::

            model = LOFOP("lofop-s").to("cuda").half()
        """
        self.device = resolve_device(device)
        self.model.to(self.device)
        return self

    def cuda(self, index: int | None = None) -> Detector:
        """Move the model to a CUDA GPU; ``index`` picks one (default: the current)."""
        return self.to("cuda" if index is None else f"cuda:{int(index)}")

    def cpu(self) -> Detector:
        """Move the model to the CPU."""
        return self.to("cpu")

    def half(self) -> Detector:
        """Run in FP16: half the weight memory, faster on GPUs with FP16 units.

        Inputs are cast to match; detections come back as float32 as always.
        On CPUs FP16 is mostly slower and is supported for compatibility.
        The weights are rounded to FP16: :meth:`float` converts them back but
        cannot restore the rounded-off precision (reload the checkpoint for
        that). :meth:`train` converts back to float32; :meth:`export` reads
        float32 weights (pass ``half=True`` to export for FP16 targets).
        """
        self.model.half()
        self.dtype = torch.float16
        return self

    def float(self) -> Detector:
        """Run in FP32, the default precision (after :meth:`half`: see its note)."""
        self.model.float()
        self.dtype = torch.float32
        return self

    def eval(self) -> Detector:
        """Put the model in inference mode; returns ``self`` for chaining."""
        self.model.eval()
        return self

    def compile(self, **kwargs: Any) -> Detector:
        """Compile the network with ``torch.compile``; returns ``self`` for chaining.

        ``kwargs`` go to ``torch.compile`` (``mode="max-autotune"``,
        ``backend=...``, ``dynamic=...``). The network's forward -- backbone,
        neck and head -- is compiled in place; decoding stays eager. The
        first prediction afterwards compiles (seconds to a minute); later
        ones at the same input size run the compiled code. Predictions match
        the uncompiled model to float rounding. Training, :meth:`export` and
        :meth:`save` use the module's ordinary forward, so compiling never
        gets in their way::

            model = LOFOP("lofop-s").cuda().half().compile()
        """
        self.model.compile(**kwargs)
        return self

    @property
    def compiled(self) -> bool:
        """Whether :meth:`compile` has been called on this detector's network."""
        return getattr(self.model, "_compiled_call_impl", None) is not None

    # -- introspection -------------------------------------------------------

    def fuse(self) -> Detector:
        """Fold every Conv2d + BatchNorm2d pair into one convolution, in place.

        Also merges RepConv branches. Fewer layers and no normalization pass at
        inference, with outputs equal to the unfused model up to float32
        rounding. Leaves the model in eval mode and is meant for inference and
        export: train, then fuse. A fused model saves and reloads as fused, but
        refuses :meth:`train`. Returns ``self`` so it chains
        (``Detector(...).fuse().export("m.onnx")``).
        """
        self.model.fuse()
        return self

    def optimize(self) -> Detector:
        """Apply CPU inference optimizations (channels_last); see
        :meth:`LofopDetect.optimize_for_inference`."""
        self.model.optimize_for_inference()
        return self

    @property
    def task(self) -> str:
        """``"detect"``, ``"segment"`` or ``"pose"``."""
        if hasattr(self.model, "mask_head"):
            return "segment"
        return "pose" if hasattr(self.model, "keypoint_head") else "detect"

    @property
    def fused(self) -> bool:
        """Whether :meth:`fuse` has nothing left to fold (batch-norms, RepConv branches)."""
        from lofop.models.blocks import is_fused

        return is_fused(self.model)

    def summary(
        self,
        input_size: int | tuple[int, int] | None = None,
        depth: int = 2,
        *,
        show_trainable: bool = False,
        ascii: bool | None = None,
    ) -> str:
        """Print and return a layer-by-layer summary, laid out like Keras 3's.

        Runs one dummy batch through :meth:`LofopDetect.predict` on this
        detector's device -- so task heads (segmentation masks, pose
        keypoints) are included -- and lists every submodule down to
        ``depth`` levels::

            Model: "lofop-n" (detect, input: (1, 3, 640, 640), device: cpu, fused: no)
            ┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
            ┃ Layer (type)              ┃ Output Shape           ┃       Param # ┃
            ┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
            │ backbone (RidgeNetV2)     │ [(None, 32, 80, 80),   │       722,144 │
            ...
             Total params: 1,811,423 (6.91 MB)
             Trainable params: 1,811,423 (6.91 MB)
             Non-trainable params: 0 (0.00 B)
             Compute: 4.36 GFLOPs | Edge Size: 3.45 MB (FP16) / 1.73 MB (INT8)

        Output shapes write the batch axis as ``None``, and a layer with
        several outputs (a feature pyramid) lists them one per line. The
        footer gives total, trainable and frozen parameters with their
        memory at the current precision, estimated GFLOPs
        (:func:`lofop.utils.count_flops`) and weight size at FP16 and INT8.

        Args:
            input_size: Dummy input side, or ``(height, width)``; defaults to
                this detector's ``image_size``.
            depth: Deepest nesting level listed (1 = top-level blocks).
            show_trainable: Add a ``Trainable`` column (``Y`` / ``N`` /
                ``partial``).
            ascii: ``True`` draws the borders with ``=`` and ``-``;
                ``None`` (default) does so only when standard output cannot
                print box-drawing characters.

        Returns:
            The summary text, exactly as printed. For the structured data use
            :func:`lofop.utils.summarize_model`.
        """
        from lofop.core.table import stream_supports_unicode
        from lofop.utils.model_summary import summarize_model

        result = summarize_model(
            self.model, input_size or self.image_size, depth=depth,
            forward=self.model.predict, device=self.device,
            name=self.name, task=self.task, fused=self.fused,
        )
        plain = (not stream_supports_unicode()) if ascii is None else ascii
        text = result.render(ascii=plain, show_trainable=show_trainable)
        print(text)
        return text

    @property
    def num_parameters(self) -> int:
        """Total parameter count of the underlying model."""
        return sum(p.numel() for p in self.model.parameters())

    def __repr__(self) -> str:
        precision = "" if self.dtype == torch.float32 else f", dtype={str(self.dtype)[6:]}"
        compiled = ", compiled" if self.compiled else ""
        return (
            f"Detector(classes={self.model.head.num_classes}, "
            f"parameters={self.num_parameters:,}, device={self.device.type}, "
            f"image_size={self.image_size}{precision}{compiled})"
        )


@contextlib.contextmanager
def _score_threshold(model: Any, value: float) -> Any:
    """Set ``model.score_threshold`` to ``value`` for a block, then restore it."""
    original = getattr(model, "score_threshold", None)
    if original is None:
        yield
        return
    model.score_threshold = value
    try:
        yield
    finally:
        model.score_threshold = original


def _in_original_pixels(result: dict[str, Any], meta: LetterboxMeta,
                        size: int) -> dict[str, Any]:
    """What ``predict()`` reports for one letterboxed image: boxes, scores, labels, masks.

    Masks come as run lengths, and with them only the detections the COCO
    protocol counts.
    """
    boxes = unletterbox_boxes(result["boxes"].tolist(), meta)
    keep = nonempty_boxes(boxes)
    masks = {}
    if "masks" in result:
        from lofop.data.masks import encode_masks
        from lofop.training.coco import COCO_MAX_DETECTIONS

        scores = result["scores"].tolist()
        keep = sorted(keep, key=lambda i: -scores[i])[:COCO_MAX_DETECTIONS]
        # A few at a time: 100 masks of a large photo are more than a gigabyte.
        step = max(1, 2**25 // (meta.width * meta.height))
        masks["masks"] = [
            rle for start in range(0, len(keep), step) for rle in encode_masks(
                _masks_in_original_pixels(result["masks"][keep[start:start + step]], meta, size))
        ]
    return {"boxes": [boxes[i] for i in keep], "scores": result["scores"][keep],
            "labels": result["labels"][keep], **masks}


def _masks_in_original_pixels(masks: torch.Tensor, meta: LetterboxMeta, size: int) -> torch.Tensor:
    """Masks of a letterboxed image without its padding, at the original size."""
    if not masks.shape[0]:
        return torch.zeros((0, meta.height, meta.width), dtype=torch.bool)
    _, width, height, left, top = letterbox_geometry(meta.width, meta.height, size)
    content = masks[:, top:top + height, left:left + width]
    return torch.nn.functional.interpolate(
        content.unsqueeze(1).float(), size=(meta.height, meta.width), mode="nearest"
    ).squeeze(1) > 0.5


def _as_float32(result: dict[str, Any]) -> dict[str, Any]:
    """A ``predict`` result with floating tensors in float32 (FP16 models)."""
    return {
        key: value.float() if torch.is_tensor(value) and value.is_floating_point() else value
        for key, value in result.items()
    }
