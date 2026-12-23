"""Bridge from the canonical LOFOP dataset model to PyTorch training data.

`DetectionTorchDataset` wraps a :class:`lofop.data.Dataset`: it loads images
with Pillow, letterboxes them to a square training resolution with the same
kernel every inference path uses (:func:`lofop.ops.letterbox`), maps boxes,
masks and keypoints through the same geometry, and optionally applies
augmentation.

Training and serving therefore see identical pixels: a model trained here,
run through :meth:`lofop.Detector.predict`, :class:`lofop.runtime.Detector` or
the C++ SDK, gets bit-identical input tensors for the same image.
"""

from __future__ import annotations

import ctypes
import random

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import Tensor
from torch.utils.data import Dataset as TorchDataset

from lofop.core.exceptions import DataError
from lofop.data.dataset import BoxAnnotation, Dataset, Sample
from lofop.data.masks import decode_rle, has_outlines, outline_rle
from lofop.data.orientation import open_sample_image
from lofop.ops.native import load_native
from lofop.ops.preprocess import (
    DEFAULT_PAD_VALUE,
    LetterboxMeta,
    letterbox,
    letterbox_geometry,
)
from lofop.training.augment import (
    color_jitter,
    copy_paste,
    flip_targets,
    full_scale_mosaic,
    horizontal_flip,
    keypoint_flip_index,
    mixup_targets,
    mosaic,
    mosaic_targets,
    random_affine,
)


def image_to_tensor(image: Image.Image) -> Tensor:
    """Convert an RGB PIL image to a float CHW tensor in [0, 1]."""
    rgb = image.convert("RGB")
    data = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
    return data.reshape(rgb.height, rgb.width, 3).permute(2, 0, 1).float() / 255.0


def tensor_to_image(tensor: Tensor) -> Image.Image:
    """Convert an image tensor back to a PIL image (inverse of :func:`image_to_tensor`).

    Accepts ``(3, H, W)``, ``(1, H, W)``, ``(1, 3, H, W)`` or ``(H, W)``;
    float values are read as ``[0, 1]`` intensities (clamped), bool values as
    a binary mask. Three channels give an ``"RGB"`` image, one channel an
    ``"L"`` image.
    """
    data = tensor.detach().cpu()
    data = data[0] if data.ndim == 4 else data
    data = data.unsqueeze(0) if data.ndim == 2 else data
    if data.ndim != 3 or data.shape[0] not in (1, 3):
        raise DataError("Expected a (C, H, W) image tensor with 1 or 3 channels",
                        context={"shape": tuple(tensor.shape)})
    if data.dtype == torch.bool:
        pixels = data.to(torch.uint8) * 255
    elif data.dtype == torch.uint8:
        pixels = data
    else:
        pixels = (data.float().clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    channels, height, width = pixels.shape
    pixels = pixels.permute(1, 2, 0).contiguous()
    # Read the raw bytes straight from the tensor: no NumPy dependency and no
    # per-element Python objects.
    raw = ctypes.string_at(pixels.data_ptr(), pixels.numel())
    return Image.frombytes("RGB" if channels == 3 else "L", (width, height), raw)


def _exact_kernel_available() -> bool:
    """True when letterbox runs the C++ kernel or its NumPy replica.

    Without either, the only exact path left is the pure Python reference,
    which is far too slow for training-sized images; :func:`letterbox_image`
    then falls back to :func:`letterbox_tensor` (same geometry, torch
    resampling in float32).
    """
    lib = load_native()
    if lib is not None and hasattr(lib, "lofop_letterbox"):
        return True
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    return True


def letterbox_image(
    image: Image.Image, size: int, *, pad_value: float = DEFAULT_PAD_VALUE
) -> tuple[Tensor, LetterboxMeta]:
    """Letterbox a PIL image into a ``(3, size, size)`` float tensor.

    Runs :func:`lofop.ops.letterbox` -- the exact transform
    :class:`lofop.runtime.Detector` and the C++ SDK apply -- and views its
    float32 output as a tensor without copying.

    Returns:
        ``(tensor, meta)``: the CHW tensor in ``[0, 1]`` and the geometry
        needed to map coordinates in either direction.
    """
    rgb = image.convert("RGB")
    if not _exact_kernel_available():
        return letterbox_tensor(image_to_tensor(rgb), size, pad_value=pad_value)
    data, meta = letterbox(rgb.tobytes(), rgb.width, rgb.height, size=size,
                           pad_value=pad_value)
    return torch.frombuffer(data, dtype=torch.float32).reshape(3, size, size), meta


def letterbox_bytes(image: Image.Image, size: int) -> tuple[Tensor, LetterboxMeta]:
    """Letterbox a PIL image into a ``(3, size, size)`` uint8 tensor, for mosaics.

    The geometry is :func:`letterbox_image`'s; the pixels are its, rounded to
    whole levels (at most one level apart when the image is resized).
    """
    rgb = image.convert("RGB")
    width, height = rgb.size
    scale, new_w, new_h, pad_left, pad_top = letterbox_geometry(width, height, size)
    pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
    pixels = pixels.reshape(1, height, width, 3).permute(0, 3, 1, 2)  # channels-last in memory
    if (new_h, new_w) != (height, width):
        pixels = F.interpolate(pixels, size=(new_h, new_w), mode="bilinear", align_corners=False)
    canvas = torch.full((3, size, size), round(DEFAULT_PAD_VALUE * 255), dtype=torch.uint8)
    canvas[:, pad_top:pad_top + new_h, pad_left:pad_left + new_w] = pixels[0]
    return canvas, LetterboxMeta(float(scale), float(pad_left), float(pad_top), width, height)


def letterbox_tensor(
    tensor: Tensor, size: int, *, pad_value: float = DEFAULT_PAD_VALUE
) -> tuple[Tensor, LetterboxMeta]:
    """Letterbox a CHW float tensor in ``[0, 1]`` (for callers holding tensors).

    Uses the kernel's geometry (:func:`lofop.ops.letterbox_geometry`) and its
    sampling convention -- bilinear, pixel centres mapped through the scale,
    edges clamped -- via ``F.interpolate(align_corners=False)``, so the result
    matches :func:`letterbox_image` to float32 rounding. Pass 8-bit images as
    PIL images or paths when bit-exact parity with the deployment runtimes
    matters.
    """
    tensor = tensor[0] if tensor.ndim == 4 else tensor
    channels, height, width = tensor.shape
    scale, new_w, new_h, pad_left, pad_top = letterbox_geometry(int(width), int(height), size)
    if (new_h, new_w) != (height, width):
        tensor = F.interpolate(
            tensor.unsqueeze(0).float(), size=(new_h, new_w), mode="bilinear",
            align_corners=False,
        )[0]
    canvas = torch.full((3, size, size), pad_value, dtype=torch.float32, device=tensor.device)
    canvas[:, pad_top:pad_top + new_h, pad_left:pad_left + new_w] = tensor.expand(
        3, new_h, new_w
    ) if channels == 1 else tensor
    return canvas, LetterboxMeta(scale, float(pad_left), float(pad_top), int(width), int(height))


def _to_letterbox(x: float, y: float, meta: LetterboxMeta) -> tuple[float, float]:
    """Map an original-image point into letterboxed pixels."""
    return x * meta.scale + meta.pad_left, y * meta.scale + meta.pad_top


class DetectionTorchDataset(TorchDataset):
    """Torch-facing view of a canonical detection dataset.

    Args:
        dataset: Canonical dataset (its ``image_root`` must resolve files).
        image_size: Side of the square, letterboxed training input.
        augment: Apply random horizontal flip (training) or nothing (eval).
        flip_probability: Chance of the horizontal flip when augmenting.
        strong_augment: Additionally apply mosaic (probability
            ``mosaic_probability``, combining 4 random samples) and color
            jitter -- the richer recipe for real-data training. Off by
            default so existing runs and benchmarks are unchanged.
        mosaic_probability: Chance of building a mosaic per fetched item
            when ``strong_augment`` is enabled.
        include_masks: Add ``"masks"`` targets -- (M, S/4, S/4) binary
            instance masks rasterized from each annotation's polygons or
            run-length mask (or its box without either). For ``LofopSegment`` training.
        include_keypoints: Add ``"keypoints"`` targets -- (M, K, 3)
            ``(x, y, visibility)`` in letterboxed pixels (annotations without
            keypoints get all-zero rows). For ``LofopPose`` training.
        flip_index: Keypoint order after a horizontal flip, so left and right
            keypoints trade places. By default it is derived from the
            categories' ``keypoint_names`` (COCO ``categories[].keypoints``);
            without names, pose samples are never flipped.
        affine_scale: ``(low, high)`` zoom range of a random scale-and-shift
            applied to every training item; ``None`` = off. A mosaic then keeps
            its images at full size on a 2x canvas and this zoom applies once
            (:func:`~lofop.training.augment.full_scale_mosaic`), so objects
            appear at ``affine_scale`` times their normal size either way.
        affine_translate: Largest centre shift of that op, as a fraction of
            the side.
        mixup_probability: Chance of blending an item with another
            (itself mosaicked and zoomed) item, keeping both sets of objects.
        copy_paste_probability: Chance of pasting instances of another image,
            cut out by their masks, onto a segmentation item (needs
            ``include_masks``).
        evaluation_masks: Without augmentation, give ``"masks"`` (and
            ``"crowd_masks"``) as run lengths at the full image size instead,
            for scoring predicted masks
            (:func:`~lofop.training.with_mask_iou`). Left out for a dataset
            that has only boxes.

    The four before it are off by default; with them off an item is built exactly
    as before. The training recipes (``Detector.train(recipe=...)``) turn
    them on.

    ``strong_augment`` works for every target: mosaic moves masks and
    keypoints with their objects.

    ``__getitem__`` returns ``(image, target)`` where ``image`` is (3, S, S)
    and ``target`` is ``{"boxes": (M, 4) xyxy in letterboxed pixels, "labels":
    (M,) contiguous class indices}`` plus any requested extras. COCO crowd
    regions (``iscrowd``) are never among them. Without augmentation, an image
    that has some also carries ``"crowd_boxes"`` (C, 4) and ``"crowd_labels"``
    (C,), which :func:`~lofop.training.evaluate_detections` ignores as COCO does.
    """

    def __init__(
        self,
        dataset: Dataset,
        image_size: int = 640,
        augment: bool = False,
        flip_probability: float = 0.5,
        strong_augment: bool = False,
        mosaic_probability: float = 0.5,
        include_masks: bool = False,
        include_keypoints: bool = False,
        flip_index: list[int] | None = None,
        affine_scale: tuple[float, float] | None = None,
        affine_translate: float = 0.0,
        mixup_probability: float = 0.0,
        copy_paste_probability: float = 0.0,
        evaluation_masks: bool = False,
    ) -> None:
        self.dataset = dataset
        self.image_size = image_size
        self.augment = augment or strong_augment
        self.flip_probability = flip_probability
        self.strong_augment = strong_augment
        self.mosaic_probability = mosaic_probability
        self.include_masks = include_masks
        self.include_keypoints = include_keypoints
        self.evaluation_masks = evaluation_masks and not self.augment and has_outlines(dataset)
        self.class_index = dataset.category_index()
        #: Keypoints per object: the same for every image, also one that labels none.
        self.num_keypoints = max(keypoint_counts(dataset), default=0) if include_keypoints else 0
        if flip_index is None and include_keypoints:
            flip_index = _flip_index_from_names(dataset)
        self.flip_index = list(flip_index) if flip_index is not None else None
        self.affine_scale = tuple(affine_scale) if affine_scale is not None else None
        self.affine_translate = float(affine_translate)
        self.mixup_probability = float(mixup_probability)
        self.copy_paste_probability = float(copy_paste_probability)
        if self.affine_scale is not None and not 0 < self.affine_scale[0] <= self.affine_scale[1]:
            raise DataError("affine_scale must be (low, high) with 0 < low <= high",
                            context={"affine_scale": list(self.affine_scale)})

    @property
    def _recipe_ops(self) -> bool:
        """Whether any of the recipe augmentations is on."""
        return bool(self.affine_scale or self.mixup_probability or self.copy_paste_probability)

    def __len__(self) -> int:
        return len(self.dataset.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        if self.augment and self._recipe_ops:
            return self._recipe_item(index)
        if self.include_masks or self.include_keypoints:
            return self._task_item(index)
        if not self.augment:
            image, boxes, labels, meta = self._load_letterboxed(index)
            return image, {"boxes": boxes, "labels": labels, **self._crowds(index, meta),
                           **self._outlines(index, meta)}
        if self.strong_augment and random.random() < self.mosaic_probability:
            items = [self._load_letterboxed(i, as_bytes=True)[:3] for i in self._mosaic_of(index)]
            image, boxes, labels = mosaic(items, self.image_size)
        else:
            image, boxes, labels, _ = self._load_letterboxed(index)
        if self.strong_augment:
            image = color_jitter(image)
        if random.random() < self.flip_probability:
            image, boxes = horizontal_flip(image, boxes, self.image_size)
        return image, {"boxes": boxes, "labels": labels}

    def _task_item(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        """An item with mask / keypoint targets, augmented like a plain one."""
        if self.strong_augment and random.random() < self.mosaic_probability:
            items = [self._load_targets(i, as_bytes=True) for i in self._mosaic_of(index)]
            image, target = mosaic_targets(items, self.image_size)
        else:
            image, target = self._load_targets(index)
        if self.strong_augment:
            image = color_jitter(image)
        can_flip = not self.include_keypoints or self.flip_index is not None
        if self.augment and can_flip and random.random() < self.flip_probability:
            image, target = flip_targets(image, target, self.image_size, self.flip_index)
        return image, target

    def _recipe_item(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        """An item through the full recipe: mosaic, zoom, mixup, copy-paste, colour, flip."""
        image, target = self._composed(index)
        if self.mixup_probability and random.random() < self.mixup_probability:
            other = self._composed(random.randrange(len(self)))
            image, target = mixup_targets((image, target), other, random.betavariate(32.0, 32.0))
        if (self.include_masks and self.copy_paste_probability
                and random.random() < self.copy_paste_probability):
            donor_image, donor_target = self._load_targets(random.randrange(len(self)))
            image, target = copy_paste(image, target, donor_image, donor_target)
        if self.strong_augment:
            image = color_jitter(image)
        can_flip = not self.include_keypoints or self.flip_index is not None
        if can_flip and random.random() < self.flip_probability:
            image, target = flip_targets(image, target, self.image_size, self.flip_index)
        return image, target

    def _composed(self, index: int) -> tuple[Tensor, dict[str, Tensor]]:
        """One item, or four in a mosaic (``strong_augment``), zoomed by ``affine_scale``."""
        if self.strong_augment and random.random() < self.mosaic_probability:
            items = [self._load_targets(i, as_bytes=True) for i in self._mosaic_of(index)]
            return full_scale_mosaic(
                items, self.image_size, scale=self.affine_scale or (1.0, 1.0),
                translate=self.affine_translate if self.affine_scale else 0.0,
                pad_value=DEFAULT_PAD_VALUE,
            )
        image, target = self._load_targets(index)
        if self.affine_scale:
            image, target = random_affine(image, target, scale=self.affine_scale,
                                          translate=self.affine_translate,
                                          pad_value=DEFAULT_PAD_VALUE)
        return image, target

    def _mosaic_of(self, index: int) -> list[int]:
        """The images of a mosaic: ``index`` and three random ones."""
        return [index] + [random.randrange(len(self)) for _ in range(3)]

    def _load_targets(
        self, index: int, *, as_bytes: bool = False
    ) -> tuple[Tensor, dict[str, Tensor]]:
        image, boxes, labels, meta = self._load_letterboxed(index, as_bytes=as_bytes)
        sample = self.dataset.samples[index]
        target: dict[str, Tensor] = {"boxes": boxes, "labels": labels}
        if self.include_masks:
            target["masks"] = self._instance_masks(sample, meta)
        if self.include_keypoints:
            target["keypoints"] = self._scaled_keypoints(sample, meta)
        if not self.augment:
            target.update(self._crowds(index, meta))
            target.update(self._outlines(index, meta))
        return image, target

    def _load_letterboxed(
        self, index: int, *, as_bytes: bool = False
    ) -> tuple[Tensor, Tensor, Tensor, LetterboxMeta]:
        """The image, boxes, labels and geometry; ``as_bytes`` gives a uint8 image."""
        sample = self.dataset.samples[index]
        path = self.dataset.image_path(sample)
        try:
            img = open_sample_image(path, sample.width, sample.height)
            image, meta = (letterbox_bytes if as_bytes else letterbox_image)(img, self.image_size)
        except OSError as exc:
            raise DataError(f"Cannot load image: {exc}", context={"path": str(path)}) from exc
        boxes, labels = self._scaled_targets(sample, meta)
        return image, boxes, labels, meta

    def _scaled_targets(self, sample: Sample, meta: LetterboxMeta) -> tuple[Tensor, Tensor]:
        return self._scaled_boxes(_objects(sample), meta)

    def _crowds(self, index: int, meta: LetterboxMeta) -> dict[str, Tensor]:
        """``crowd_boxes`` / ``crowd_labels`` of an image that has crowd regions, else ``{}``."""
        crowds = [ann for ann in self.dataset.samples[index].annotations if ann.is_crowd]
        if not crowds:
            return {}
        boxes, labels = self._scaled_boxes(crowds, meta)
        return {"crowd_boxes": boxes, "crowd_labels": labels}

    def _outlines(self, index: int, meta: LetterboxMeta) -> dict[str, list[dict]]:
        """The run-length masks evaluation compares with, when it asked for them."""
        if not self.evaluation_masks:
            return {}
        size = self.image_size
        sample = self.dataset.samples[index]
        return {
            "masks": [outline_rle(ann, size, size, meta) for ann in _objects(sample)],
            "crowd_masks": [outline_rle(ann, size, size, meta)
                            for ann in sample.annotations if ann.is_crowd],
        }

    def _scaled_boxes(
        self, annotations: list[BoxAnnotation], meta: LetterboxMeta
    ) -> tuple[Tensor, Tensor]:
        if not annotations:
            return torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.long)
        rows = []
        for ann in annotations:
            x1, y1 = _to_letterbox(ann.bbox[0], ann.bbox[1], meta)
            x2, y2 = _to_letterbox(ann.bbox[2], ann.bbox[3], meta)
            rows.append([x1, y1, x2, y2])
        boxes = torch.tensor(rows, dtype=torch.float32)
        labels = torch.tensor(
            [self.class_index[b.category_id] for b in annotations], dtype=torch.long
        )
        return boxes, labels

    def _instance_masks(self, sample: Sample, meta: LetterboxMeta) -> Tensor:
        # Rasterized at the model's mask (prototype) resolution, stride 4,
        # through the same letterbox geometry as the image.
        mask_size = self.image_size // 4
        ratio = mask_size / self.image_size

        def to_mask(x: float, y: float) -> tuple[float, float]:
            lx, ly = _to_letterbox(x, y, meta)
            return lx * ratio, ly * ratio

        masks = []
        for ann in _objects(sample):
            canvas = Image.new("L", (mask_size, mask_size), 0)
            draw = ImageDraw.Draw(canvas)
            if ann.segmentation:
                for polygon in ann.segmentation:
                    points = [
                        to_mask(polygon[i], polygon[i + 1])
                        for i in range(0, len(polygon) - 1, 2)
                    ]
                    if len(points) >= 3:
                        draw.polygon(points, fill=1)
            elif ann.mask_rle is not None:
                masks.append(self._small_mask(ann, meta, mask_size))
                continue
            else:  # box-only annotation: the box itself is the best mask known
                x1, y1, x2, y2 = ann.bbox
                draw.rectangle([*to_mask(x1, y1), *to_mask(x2, y2)], fill=1)
            data = torch.frombuffer(bytearray(canvas.tobytes()), dtype=torch.uint8)
            masks.append(data.reshape(mask_size, mask_size).float())
        if not masks:
            return torch.zeros((0, mask_size, mask_size))
        return torch.stack(masks)

    def _small_mask(self, ann: BoxAnnotation, meta: LetterboxMeta, size: int) -> Tensor:
        """A run-length mask at ``size``: on where it covers half a pixel or more."""
        side = self.image_size
        mask = torch.from_numpy(decode_rle(outline_rle(ann, side, side, meta)).copy()).float()
        return (F.adaptive_avg_pool2d(mask[None], size)[0] >= 0.5).float()

    def _scaled_keypoints(self, sample: Sample, meta: LetterboxMeta) -> Tensor:
        objects = _objects(sample)
        counts = {len(a.keypoints) for a in objects if a.keypoints}
        if len(counts) > 1:
            raise DataError(
                "Inconsistent keypoint counts within one image",
                context={"image": sample.image, "counts": sorted(counts)},
            )
        num_kp = counts.pop() if counts else self.num_keypoints
        rows = []
        for ann in objects:
            if ann.keypoints:
                # Unlabelled keypoints (visibility 0) stay at the origin: they
                # are placeholders, not positions, and must not be shifted
                # into the image by the padding offset.
                rows.append([
                    [*_to_letterbox(x, y, meta), float(v)] if v > 0 else [0.0, 0.0, 0.0]
                    for x, y, v in ann.keypoints
                ])
            else:
                rows.append([[0.0, 0.0, 0.0]] * num_kp)
        return torch.tensor(rows, dtype=torch.float32).reshape(len(objects), num_kp, 3)


def _objects(sample: Sample) -> list[BoxAnnotation]:
    """The annotations that are single objects: COCO crowd regions are not targets."""
    return [ann for ann in sample.annotations if not ann.is_crowd]


def keypoint_counts(dataset: Dataset) -> set[int]:
    """How many keypoints the dataset's objects have, leaving out those with none."""
    return {len(ann.keypoints) for sample in dataset.samples for ann in _objects(sample)
            if ann.keypoints}


def _flip_index_from_names(dataset: Dataset) -> list[int] | None:
    """The flip order from the first category that names its keypoints."""
    for category in dataset.categories:
        if category.keypoint_names:
            return keypoint_flip_index(category.keypoint_names)
    return None


class LetterboxedImages(TorchDataset):
    """The images of a :class:`DetectionTorchDataset` with their geometry, no targets.

    Items are ``(image, meta)``; ``meta`` maps boxes back to original pixels.
    """

    def __init__(self, data: DetectionTorchDataset) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int) -> tuple[Tensor, LetterboxMeta]:
        image, _, _, meta = self.data._load_letterboxed(index)
        return image, meta

    @staticmethod
    def collate(batch: list[tuple[Tensor, LetterboxMeta]]) -> tuple[Tensor, list[LetterboxMeta]]:
        return torch.stack([image for image, _ in batch]), [meta for _, meta in batch]


def evaluation_workers(images: int, batch_size: int, image_size: int) -> int:
    """How many loader processes an evaluation uses when nobody says.

    None for a small dataset, where starting them costs more than it saves;
    where processes are not forked (Windows, macOS), since a script without
    an ``if __name__ == "__main__"`` guard would fail; and when the shared
    memory, 64 MB in a default container, cannot hold the waiting batches.
    """
    import multiprocessing
    import os
    import shutil

    if images < 64 or multiprocessing.get_start_method() != "fork":
        return 0
    workers = min(4, os.cpu_count() or 1)
    waiting = workers * 2 * batch_size * 3 * image_size**2 * 4  # bytes, 2 batches each
    try:
        free = shutil.disk_usage("/dev/shm").free
    except OSError:
        return 0
    return workers if free > 2 * waiting else 0


def detection_collate(
    batch: list[tuple[Tensor, dict[str, Tensor]]],
) -> tuple[Tensor, list[dict[str, Tensor]]]:
    """Stack images; keep per-image target dicts (variable object counts)."""
    images = torch.stack([item[0] for item in batch])
    targets = [item[1] for item in batch]
    return images, targets
