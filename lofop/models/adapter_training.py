"""Training and evaluation for the RT-DETR / RF-DETR adapters.

``LOFOP("rtdetr-l").train(...)`` / ``LOFOP("rfdetr-small").train(...)``
fine-tune a pretrained DETR on a LOFOP dataset, and ``evaluate(...)`` scores
any of them with LOFOP's own COCO-protocol evaluator, so a DETR and a native
LOFOP model are compared with the same numbers.

* **Data.** Everything ``Detector.train`` accepts: a dataset-hub name
  (``"coco128"``, ``"voc"``...), a ``data:`` mapping or YAML (COCO, YOLO or
  VOC annotations), or :class:`~lofop.data.Dataset` objects through
  ``train_data`` / ``val_data``.
* **RT-DETR** trains with LOFOP's own loop around the ``transformers`` model
  and its built-in Hungarian loss: AdamW with a lower backbone learning rate,
  warmup then cosine decay, gradient clipping, CUDA mixed precision, a
  validation pass per epoch and ``best`` / ``last`` checkpoints saved with
  ``save_pretrained`` (reload with ``LOFOP("rtdetr-l", weights=".../best")``).
  When the dataset's classes differ from the model's, the class heads are
  rebuilt for the new classes and rows of classes both share are kept.
* **RF-DETR** trains with rfdetr's own trainer (``pip install
  "lofop[detr-train]"``); LOFOP writes the dataset in the layout rfdetr reads
  and follows the run through a PyTorch Lightning callback
  (:mod:`lofop.mlops.lightning`), which reports every epoch and checkpoint and
  stops the run when ``stop_training()`` is called.

Training runs on CUDA. CPU training is refused unless ``device="cpu"`` is
passed explicitly, so a missing GPU never turns a run into a silent,
days-long CPU job.
"""

from __future__ import annotations

import copy
import json
import math
import random
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lofop.core.exceptions import DependencyError, LofopError
from lofop.core.logging import get_logger

if TYPE_CHECKING:  # pragma: no cover
    from lofop.data import Dataset
    from lofop.training import DetectionMetrics

__all__ = [
    "DetrTrainSettings",
    "evaluate_adapter",
    "load_splits",
    "match_classes",
    "retarget_rtdetr",
    "train_rfdetr",
    "train_rtdetr",
    "write_rfdetr_dataset",
]

logger = get_logger(__name__)

# Parameter names of the RT-DETR heads whose rows are classes.
_CLASS_KEYS = ("class_embed", "enc_score_head", "denoising_class_embed")


# -- data ----------------------------------------------------------------------------


def load_splits(data: Any, train_data: Any = None, val_data: Any = None,
                *, need_train: bool = True) -> tuple[Dataset | None, Dataset | None]:
    """The train and val :class:`~lofop.data.Dataset` of ``data``.

    ``train_data`` / ``val_data`` (Datasets or anything ``data`` accepts)
    override the splits of ``data``. A missing val split is allowed.
    """
    from lofop.data import Dataset
    from lofop.sdk import _load_split

    def split(value: Any, name: str, required: bool) -> Dataset | None:
        if value is None:
            return None
        if isinstance(value, Dataset):
            return value
        try:
            return _load_split(value, name)
        except LofopError:
            if required:
                raise
            return None

    train = split(train_data, "train", True) if train_data is not None else None
    if train is None and need_train:
        if data is None:
            raise LofopError("train() needs data= (a hub name, a data: YAML/mapping) or "
                             "train_data= (a Dataset)")
        train = split(data, "train", True)
    val = split(val_data, "val", True) if val_data is not None else split(data, "val", False)
    return train, val


def dataset_class_names(dataset: Dataset) -> list[str]:
    """Class names of ``dataset`` in its contiguous label order."""
    return [category.name for category in dataset.categories]


#: COCO classes that Pascal VOC, and the RT-DETR and D-FINE checkpoints, name
#: differently; written without spaces, as :func:`_class_key` compares them.
_CLASS_SYNONYMS = {
    "aeroplane": "airplane", "motorbike": "motorcycle", "sofa": "couch",
    "tvmonitor": "tv", "television": "tv",
}


def _class_key(name: str) -> str:
    """A class name without case, spaces, ``_`` and ``-``, synonyms made one."""
    key = "".join(name.lower().replace("_", " ").replace("-", " ").split())
    return _CLASS_SYNONYMS.get(key, key)


def match_classes(model_names: list[str], dataset_names: list[str]) -> dict[int, int]:
    """Model label -> dataset label, matching class names.

    Case does not matter. A dataset class no model class names exactly is
    also matched without spaces, ``_`` and ``-`` ("pottedplant" is "potted
    plant") and across the VOC and COCO names of one class ("sofa", "couch").
    """
    lookup = {name.strip().lower(): index for index, name in enumerate(dataset_names)}
    matched = {
        index: lookup[name.strip().lower()]
        for index, name in enumerate(model_names)
        if name.strip().lower() in lookup
    }
    free = {_class_key(name): index for index, name in enumerate(dataset_names)
            if index not in set(matched.values())}
    for index, name in enumerate(model_names):
        key = _class_key(name)
        if key and index not in matched and key in free:
            matched[index] = free.pop(key)
    return dict(sorted(matched.items()))


def _image_boxes(dataset: Dataset, sample: Any) -> tuple[list[list[float]], list[int]]:
    """A sample's valid boxes (xyxy pixels, clipped) and contiguous labels, without crowds."""
    boxes, labels, _ = _image_objects(dataset, sample)
    return boxes, labels


def _image_objects(dataset: Dataset, sample: Any, *, crowd: bool = False,
                   ) -> tuple[list[list[float]], list[int], list[Any]]:
    """A sample's valid boxes, their labels and the annotations they come from.

    COCO crowd regions are no objects: they are left out, or with ``crowd``
    returned alone.
    """
    index = dataset.category_index()
    boxes, labels, annotations = [], [], []
    for annotation in sample.annotations:
        if annotation.is_crowd != crowd:
            continue
        x1, y1, x2, y2 = (float(v) for v in annotation.bbox)
        x1, x2 = max(0.0, min(x1, sample.width)), max(0.0, min(x2, sample.width))
        y1, y2 = max(0.0, min(y1, sample.height)), max(0.0, min(y2, sample.height))
        if x2 - x1 < 1e-3 or y2 - y1 < 1e-3 or annotation.category_id not in index:
            continue  # flat or unknown boxes carry no signal
        boxes.append([x1, y1, x2, y2])
        labels.append(index[annotation.category_id])
        annotations.append(annotation)
    return boxes, labels, annotations


# -- evaluation ------------------------------------------------------------------------


class _Files:
    """The images of some files, opened as ``predict()`` opens a path."""

    def __init__(self, paths: list[str]) -> None:
        self.paths = paths

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Any:
        from lofop.deploy.postprocess import as_pil_image

        return as_pil_image(self.paths[index])


def _images(dataset: Dataset, workers: int | None) -> Iterable[Any]:
    """What to call ``predict()`` with per sample: images read ahead, or their paths."""
    from torch.utils.data import DataLoader

    from lofop.training.torch_data import evaluation_workers

    paths = [str(dataset.image_path(sample)) for sample in dataset.samples]
    if workers is None:  # opened images come through a pipe and need no shared memory
        workers = evaluation_workers(len(paths), 1, 1)
    if not workers:
        return paths
    return DataLoader(_Files(paths), batch_size=None, num_workers=workers)


def evaluate_adapter(model: Any, dataset: Dataset, *, conf: float | None = None,
                     verbose: bool = True, protocol: str = "lofop",
                     workers: int | None = None) -> DetectionMetrics:
    """COCO-protocol metrics of a DETR adapter on ``dataset``.

    Predictions are matched to the dataset's classes by name, so a COCO
    model scores on any dataset whose class names it knows ("person", "car",
    ...) and a fine-tuned model on its own dataset. Boxes are compared in
    original image pixels, and so are the masks of a segmentation model when
    the dataset has outlines. ``protocol="coco"`` scores by the official COCO
    protocol (:mod:`lofop.training.coco`). ``workers`` processes read the
    image files (``None``: up to 4 for 64 images or more, where that is safe).
    """
    import torch

    from lofop.data.masks import encode_masks, has_outlines, outline_rle
    from lofop.training.coco import evaluate_coco
    from lofop.training.evaluator import evaluate_detections, score_floor, with_mask_iou

    names = dataset_class_names(dataset)
    mapping = match_classes(list(model.class_names), names)
    if not mapping:
        raise LofopError(
            f"{model.name} knows none of the dataset's classes, so it cannot be scored on it; "
            "fine-tune it on this dataset first with train()",
            context={"model_classes": list(model.class_names)[:10], "dataset_classes": names[:10]},
        )
    missing = [name for i, name in enumerate(names) if i not in set(mapping.values())]
    if missing:
        logger.warning("%s does not predict %d dataset class(es) (%s); they score 0 AP",
                       model.name, len(missing), ", ".join(missing[:5]))
    threshold = score_floor(protocol) if conf is None else float(conf)
    predictions, targets = [], []
    start = time.perf_counter()
    images = _images(dataset, workers)
    outlined = has_outlines(dataset)
    for number, (sample, image) in enumerate(zip(dataset.samples, images), 1):
        [result] = model.predict(image, conf=threshold)
        keep = [i for i, label in enumerate(result.labels) if int(label) in mapping]
        masks = getattr(result, "masks", None) if outlined else None
        masks = None if masks is None else masks[keep]
        target: dict[str, Any] = {}
        for prefix, crowd in (("", False), ("crowd_", True)):
            boxes, labels, annotations = _image_objects(dataset, sample, crowd=crowd)
            target[f"{prefix}boxes"] = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            target[f"{prefix}labels"] = torch.tensor(labels, dtype=torch.long)
            if masks is not None and protocol == "lofop":
                target[f"{prefix}masks"] = [outline_rle(annotation, *masks.shape[1:])
                                            for annotation in annotations]
        targets.append(target)
        prediction: dict[str, Any] = {
            "boxes": torch.tensor([result.boxes[i] for i in keep],
                                  dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor([result.scores[i] for i in keep], dtype=torch.float32),
            "labels": torch.tensor([mapping[int(result.labels[i])] for i in keep],
                                   dtype=torch.long),
        }
        if masks is not None:
            prediction["masks"] = encode_masks(masks) if protocol == "coco" else masks
        predictions.append(with_mask_iou(prediction, target) if protocol == "lofop"
                           else prediction)
        if verbose and number % 200 == 0:
            logger.info("evaluated %d/%d images", number, len(dataset.samples))
    metrics = (evaluate_coco(predictions, dataset) if protocol == "coco"
               else evaluate_detections(predictions, targets))
    if verbose:
        logger.info("%s on %s (%d images, %.1fs): %s", model.name, dataset.name,
                    len(dataset.samples), time.perf_counter() - start, metrics.summary())
    return metrics


# -- shared settings -----------------------------------------------------------------


@dataclass
class DetrTrainSettings:
    """Options shared by the RT-DETR and RF-DETR trainers."""

    epochs: int = 50
    batch_size: int = 8
    lr: float = 1e-4
    lr_backbone: float = 1e-5
    weight_decay: float = 1e-4
    workers: int = 4
    amp: bool = True
    output_dir: Path = Path("runs/detr")
    freeze_backbone: bool = False
    patience: int = 0
    seed: int = 0
    eval_interval: int = 1


def resolve_device(model: Any, device: Any) -> Any:
    """The training device: CUDA unless ``device="cpu"`` is asked for explicitly."""
    import torch

    if device is not None:
        target = torch.device(device)
        if target.type == "cuda" and not torch.cuda.is_available():
            raise LofopError("CUDA is not available; check the GPU driver with `lofop doctor`",
                             context={"device": str(device)})
        return target
    if not torch.cuda.is_available():
        raise LofopError(
            f"Training {model.name} needs an NVIDIA GPU with CUDA, and none is available "
            "(run `lofop doctor`). Pass device='cpu' to train on the CPU anyway -- "
            "expect it to be very slow",
        )
    return torch.device("cuda")


# -- RT-DETR -------------------------------------------------------------------------


def retarget_rtdetr(hf_model: Any, class_names: list[str]) -> tuple[Any, int]:
    """``hf_model`` with class heads for ``class_names``.

    Returns the model and how many classes kept their trained head rows.
    The same model is returned when the classes already match; otherwise a
    new model of the same architecture gets every weight whose shape still
    fits, and each class head copies the rows of classes both share (by
    name), so ``person`` keeps what COCO taught it.
    """
    config = hf_model.config
    old = [str(config.id2label.get(i, config.id2label.get(str(i), f"class_{i}")))
           for i in range(int(config.num_labels))]
    if old == list(class_names):
        return hf_model, len(old)
    new_config = copy.deepcopy(config)
    new_config.num_labels = len(class_names)
    new_config.id2label = dict(enumerate(class_names))
    new_config.label2id = {name: i for i, name in enumerate(class_names)}
    new_model = type(hf_model)(new_config)
    shared = match_classes(class_names, old)
    source, target = hf_model.state_dict(), new_model.state_dict()
    old_n, new_n = len(old), len(class_names)
    for key, value in source.items():
        if key not in target:
            continue
        if any(part in key for part in _CLASS_KEYS) and value.dim() and value.shape[0] in (
                old_n, old_n + 1):
            rows = target[key].clone()
            for new_index, old_index in shared.items():
                rows[new_index] = value[old_index]
            if value.shape[0] == old_n + 1 and rows.shape[0] == new_n + 1:
                rows[new_n] = value[old_n]  # the denoising padding row
            target[key] = rows
        elif target[key].shape == value.shape:
            target[key] = value
    new_model.load_state_dict(target)
    return new_model, len(shared)


class _RTDETRData:
    """A LOFOP Dataset as RT-DETR training pairs (pixels, transformers labels)."""

    def __init__(self, dataset: Dataset, size: int, mean: Any, std: Any, augment: bool) -> None:
        self.dataset = dataset
        self.samples = list(dataset.samples)
        self.size, self.mean, self.std, self.augment = size, mean, std, augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, dict[str, Any]]:
        import torch
        from PIL import ImageOps

        from lofop.data.orientation import open_sample_image
        from lofop.runtime.detector import stretch_image

        sample = self.samples[index]
        image = open_sample_image(self.dataset.image_path(sample), sample.width, sample.height)
        width, height = image.size
        boxes, labels = _image_boxes(self.dataset, sample)
        sx, sy = width / max(sample.width, 1), height / max(sample.height, 1)
        boxes = [[x1 * sx, y1 * sy, x2 * sx, y2 * sy] for x1, y1, x2, y2 in boxes]
        if self.augment and random.random() < 0.5:
            image = ImageOps.mirror(image)
            boxes = [[width - x2, y1, width - x1, y2] for x1, y1, x2, y2 in boxes]
        pixels = torch.from_numpy(stretch_image(image, self.size, mean=self.mean, std=self.std))
        cxcywh = [[(x1 + x2) / 2 / width, (y1 + y2) / 2 / height,
                   (x2 - x1) / width, (y2 - y1) / height] for x1, y1, x2, y2 in boxes]
        return pixels, {
            "class_labels": torch.tensor(labels, dtype=torch.long),
            "boxes": torch.tensor(cxcywh, dtype=torch.float32).reshape(-1, 4),
        }


def _collate(batch: list) -> tuple[Any, list]:
    import torch

    return torch.stack([pixels for pixels, _ in batch]), [labels for _, labels in batch]


def _schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def _save_rtdetr(model: Any, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.hf_model.save_pretrained(str(path))
    processor = model.processor
    if processor is None:
        import transformers

        processor = transformers.RTDetrImageProcessor(
            size={"height": model.image_size, "width": model.image_size},
            do_normalize=model.mean is not None,
            image_mean=list(model.mean or (0.0, 0.0, 0.0)),
            image_std=list(model.std or (1.0, 1.0, 1.0)),
        )
    processor.save_pretrained(str(path))
    (path / "lofop.json").write_text(json.dumps(
        {"model": model.name, "class_names": list(model.class_names),
         "image_size": model.image_size}, indent=2), encoding="utf-8")


def train_rtdetr(model: Any, train: Dataset, val: Dataset | None, settings: DetrTrainSettings,
                 device: Any) -> DetectionMetrics | None:
    """Fine-tune ``model`` (an RTDETRModel) on ``train``; see the module docs."""
    import torch

    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    names = dataset_class_names(train)
    hf_model, kept = retarget_rtdetr(model.hf_model, names)
    if hf_model is not model.hf_model:
        logger.info("%s: new class heads for %d classes (%d kept from the pretrained model)",
                    model.name, len(names), kept)
    model.hf_model = hf_model.to(device).float()
    model.class_names = names
    model.device, model.dtype = device, torch.float32
    for name, parameter in model.hf_model.named_parameters():
        parameter.requires_grad = not (settings.freeze_backbone and "backbone" in name)

    cuda = device.type == "cuda"
    loader = torch.utils.data.DataLoader(
        _RTDETRData(train, model.image_size, model.mean, model.std, augment=True),
        batch_size=settings.batch_size, shuffle=True, drop_last=len(train.samples) >
        settings.batch_size, num_workers=settings.workers, collate_fn=_collate,
        pin_memory=cuda, persistent_workers=settings.workers > 0,
        **({"prefetch_factor": 2} if settings.workers > 0 else {}),
    )
    backbone = [p for n, p in model.hf_model.named_parameters()
                if p.requires_grad and "backbone" in n]
    rest = [p for n, p in model.hf_model.named_parameters()
            if p.requires_grad and "backbone" not in n]
    groups = [{"params": rest, "lr": settings.lr}]
    if backbone:
        groups.append({"params": backbone, "lr": settings.lr_backbone})
    optimizer = torch.optim.AdamW(groups, weight_decay=settings.weight_decay)
    total = max(1, settings.epochs * len(loader))
    warmup = min(500, max(1, total // 10))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _schedule(step, total, warmup))
    amp = settings.amp and cuda
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    output = Path(settings.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    model.events.emit("train.start", epochs=settings.epochs, device=str(device))
    best_value, best_metrics, best_epoch, stale = -1.0, None, -1, 0
    metrics = None
    for epoch in range(settings.epochs):
        model.hf_model.train()
        running, count, started = 0.0, 0, time.perf_counter()
        for batch, (pixels, labels) in enumerate(loader):
            if model._stop_requested:
                break
            pixels = pixels.to(device, non_blocking=True)
            labels = [{k: v.to(device, non_blocking=True) for k, v in item.items()}
                      for item in labels]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = model.hf_model(pixel_values=pixels, labels=labels).loss
            if not torch.isfinite(loss):
                raise LofopError("The training loss became NaN/inf; lower lr=",
                                 context={"epoch": epoch, "batch": batch})
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.hf_model.parameters(), 0.1)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            count += 1
            if model.events.listeners("train.batch_end"):
                model.events.emit("train.batch_end", epoch=epoch, batch=batch,
                                  batches=len(loader), loss=loss.item())
        model.hf_model.eval()
        epoch_loss = running / max(count, 1)
        judged = (val is None or (epoch + 1) % settings.eval_interval == 0
                  or epoch + 1 == settings.epochs or model._stop_requested)
        metrics = (evaluate_adapter(model, val, verbose=False, workers=settings.workers)
                   if val is not None and judged else None)
        _save_rtdetr(model, output / "last")
        value = metrics.map50_95 if metrics is not None else -epoch_loss
        if judged and value > best_value:
            best_value, best_metrics, best_epoch, stale = value, metrics, epoch, 0
            _save_rtdetr(model, output / "best")
            model.events.emit("checkpoint.saved", path=str(output / "best"), epoch=epoch)
        else:
            stale += 1
        model.events.emit("train.epoch_end", epoch=epoch, loss=epoch_loss,
                          metrics=metrics.__dict__ if metrics else None)
        logger.info("epoch %d/%d  loss %.4f  %s(%.0fs)", epoch + 1, settings.epochs, epoch_loss,
                    f"mAP50-95 {metrics.map50_95:.4f}  mAP50 {metrics.map50:.4f}  "
                    if metrics else "", time.perf_counter() - started)
        if model._stop_requested:
            model.events.emit("train.stopped", epoch=epoch)
            break
        if judged and settings.patience and stale >= settings.patience:
            model.events.emit("train.early_stop", epoch=epoch, best=best_value)
            break
    if best_epoch >= 0 and best_epoch != epoch:
        import transformers

        best = transformers.AutoModelForObjectDetection.from_pretrained(str(output / "best"))
        model.hf_model = best.to(device).eval()
    model.events.emit("train.end", metrics=best_metrics.__dict__ if best_metrics else None)
    logger.info("Saved %s and %s; reload with LOFOP(%r, weights=%r)", output / "best",
                output / "last", model.name, str(output / "best"))
    return best_metrics if best_metrics is not None else metrics


# -- RF-DETR -------------------------------------------------------------------------


def _upright_copy(path: Path, sample: Any, copy: Path) -> Path:
    """``path``, or ``copy`` written from it when rfdetr would read the image wrongly.

    rfdetr releases differ: older ones ignore the EXIF rotation of a photo,
    newer ones always apply it. A copy without the tag, in the orientation the
    annotations use, is right for all of them. It also cuts 16-bit images off
    at 255, so those get an 8-bit copy.
    """
    from PIL import Image

    from lofop.data.orientation import has_orientation, open_sample_image
    from lofop.data.pixels import is_deep

    with Image.open(path) as opened:
        if not has_orientation(opened) and not is_deep(opened):
            return path
    copy.parent.mkdir(parents=True, exist_ok=True)
    open_sample_image(path, sample.width, sample.height).save(copy, quality=95, subsampling=0)
    return copy


def _coco_split(dataset: Dataset, segment: bool, copies: Path) -> dict[str, Any]:
    images, annotations = [], []
    for number, sample in enumerate(dataset.samples):
        path = dataset.image_path(sample).resolve()
        image = _upright_copy(path, sample, copies / f"{number:06d}_{path.stem}.jpg")
        images.append({"id": sample.id, "file_name": str(image),
                       "width": sample.width, "height": sample.height})
        index = dataset.category_index()
        for annotation in sample.annotations:
            x1, y1, x2, y2 = (float(v) for v in annotation.bbox)
            if x2 - x1 < 1e-3 or y2 - y1 < 1e-3 or annotation.category_id not in index:
                continue
            if segment and not annotation.segmentation and not annotation.is_crowd:
                raise LofopError(
                    "Segmentation training needs polygon masks on every box; "
                    f"{dataset.name} has a box without one",
                    context={"image": sample.image},
                )
            item = {"id": len(annotations) + 1, "image_id": sample.id,
                    "category_id": index[annotation.category_id],
                    "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1),
                    "iscrowd": int(annotation.attributes.get("iscrowd", 0) or 0)}
            if annotation.segmentation:
                item["segmentation"] = annotation.segmentation
            elif segment:  # a crowd's run lengths break rfdetr before 1.8: its box stands in
                item["segmentation"] = [[x1, y1, x2, y1, x2, y2, x1, y2]]
            annotations.append(item)
    return {
        "images": images, "annotations": annotations,
        "categories": [{"id": i, "name": c.name, "supercategory": c.name}
                       for i, c in enumerate(dataset.categories)],
    }


def write_rfdetr_dataset(train: Dataset, val: Dataset, root: Path, *,
                         segment: bool = False) -> Path:
    """Write ``train`` / ``val`` in the COCO folder layout rfdetr trains from.

    Only annotation files are written; they point at the original images by
    absolute path. Photos with an EXIF rotation are the exception: they are
    copied upright, since rfdetr releases disagree on that tag. ``test``
    repeats ``val``.
    """
    if dataset_class_names(train) != dataset_class_names(val):
        raise LofopError("The train and val splits list different classes",
                         context={"train": dataset_class_names(train)[:10],
                                  "val": dataset_class_names(val)[:10]})
    root = Path(root)
    for folder, split in (("train", train), ("valid", val), ("test", val)):
        target = root / folder
        target.mkdir(parents=True, exist_ok=True)
        (target / "_annotations.coco.json").write_text(
            json.dumps(_coco_split(split, segment, root.resolve() / "upright" / folder)),
            encoding="utf-8")
    return root


#: LOFOP metric name -> what rfdetr logs when it validates an epoch.
_RFDETR_METRICS = {
    "map50_95": "val/mAP_50_95", "map50": "val/mAP_50", "map75": "val/mAP_75",
    "precision": "val/precision", "recall": "val/recall", "f1": "val/F1",
    "mask_map50_95": "val/segm_mAP_50_95", "mask_map50": "val/segm_mAP_50",
}


def rfdetr_unfollowed() -> str | None:
    """Why LOFOP cannot follow or stop an RF-DETR run here; ``None`` when it can."""
    from importlib.metadata import PackageNotFoundError, version

    from lofop.mlops.lightning import can_follow

    try:
        release = tuple(int(part) for part in version("rfdetr").split(".")[:2])
    except (PackageNotFoundError, ValueError):
        release = None
    if release is not None and release < (1, 6):
        return "rfdetr 1.6 is the first release LOFOP can follow (pip install -U rfdetr)"
    if not can_follow():
        return ("PyTorch Lightning does not find LOFOP's callback; install both again "
                '(pip install --force-reinstall --no-deps lofop, pip install "lofop[detr-train]")')
    return None


def train_rfdetr(model: Any, train: Dataset, val: Dataset | None, settings: DetrTrainSettings,
                 device: Any, **rfdetr_kwargs: Any) -> DetectionMetrics | None:
    """Fine-tune ``model`` (an RFDETRModel) with rfdetr's own trainer."""
    from lofop.mlops.lightning import follow

    if val is None:
        raise LofopError("RF-DETR training needs a val split: rfdetr picks its best "
                         "checkpoint on it (pass val_data= or a data: YAML with val)")
    output = Path(settings.output_dir)
    dataset_dir = write_rfdetr_dataset(train, val, output / "dataset",
                                       segment=model.task == "segment")
    options: dict[str, Any] = {
        "dataset_dir": str(dataset_dir), "output_dir": str(output),
        "epochs": settings.epochs, "batch_size": settings.batch_size, "lr": settings.lr,
        "lr_encoder": settings.lr_backbone * 1.5 if settings.lr_backbone else settings.lr,
        "weight_decay": settings.weight_decay, "num_workers": settings.workers,
        "device": str(device), "seed": settings.seed,
        "class_names": dataset_class_names(train),
    }
    if settings.patience:
        options.update(early_stopping=True, early_stopping_patience=settings.patience)
    if not settings.amp:
        options["amp_dtype"] = "fp32"
    if settings.eval_interval > 1:
        options["eval_interval"] = settings.eval_interval
    options.update(rfdetr_kwargs)
    model.events.emit("train.start", epochs=settings.epochs, device=str(device))
    follower = None
    try:
        if rfdetr_unfollowed() is None:
            with follow(model.events, output_dir=output, metric_names=_RFDETR_METRICS,
                        stop_requested=lambda: model._stop_requested) as follower:
                model.rf_model.train(**options)
            follower.report_checkpoints()  # the final best model
        else:
            model.rf_model.train(**options)
    except ImportError as exc:
        raise DependencyError(
            'RF-DETR training needs rfdetr\'s training extras: pip install "lofop[detr-train]"',
            context={"error": str(exc)},
        ) from exc
    if follower is not None and follower.stopped:
        model.events.emit("train.stopped", epoch=follower.epoch)
    if follower is None or not follower.attached:
        logger.warning("rfdetr reported no epochs to LOFOP, so the run history holds only the "
                       "final metrics: %s", rfdetr_unfollowed() or "its trainer took no callbacks")
    from lofop.models.adapters import _rfdetr_class_names

    model.class_names = model._class_override or _rfdetr_class_names(model.rf_model)
    metrics = evaluate_adapter(model, val, verbose=True, workers=settings.workers)
    model.events.emit("train.end", metrics=metrics.__dict__)
    best = output / "checkpoint_best_total.pth"
    logger.info("rfdetr saved its checkpoints in %s; reload with LOFOP(%r, weights=%r)",
                output, model.name, str(best))
    return metrics
