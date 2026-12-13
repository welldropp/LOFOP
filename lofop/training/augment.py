"""Original detection augmentations on (image tensor, boxes, labels) triples.

All ops work on CHW float tensors in [0, 1] with xyxy pixel boxes -- the same
representation :class:`~lofop.training.torch_data.DetectionTorchDataset`
produces -- and are implemented with plain tensor math (no numpy, no external
augmentation library). They are sampling-free building blocks; the dataset
decides when and with what probability to apply them, so eval paths and
existing flip-only training remain byte-for-byte unchanged.
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F
from torch import Tensor

_MIN_BOX_SIDE = 2.0  # boxes thinner than this after an op carry no signal


def horizontal_flip(image: Tensor, boxes: Tensor, width: int) -> tuple[Tensor, Tensor]:
    """Mirror the image and boxes around the vertical axis."""
    image = torch.flip(image, dims=[2])
    if boxes.numel():
        flipped = boxes.clone()
        flipped[:, 0] = width - boxes[:, 2]
        flipped[:, 2] = width - boxes[:, 0]
        boxes = flipped
    return image, boxes


def color_jitter(
    image: Tensor,
    *,
    brightness: float = 0.3,
    contrast: float = 0.3,
    saturation: float = 0.4,
) -> Tensor:
    """Randomly perturb brightness, contrast, and saturation.

    Each strength ``s`` draws a factor uniformly from ``[1 - s, 1 + s]``.
    Brightness scales the pixels, contrast interpolates toward the image mean,
    and saturation interpolates toward the per-pixel gray value. Output stays
    clamped to [0, 1]. Geometry is untouched, so boxes need no update.
    """
    def factor(strength: float) -> float:
        return 1.0 + random.uniform(-strength, strength)

    image = image * factor(brightness)
    mean = image.mean()
    image = mean + (image - mean) * factor(contrast)
    gray = image.mean(dim=0, keepdim=True).expand_as(image)
    image = gray + (image - gray) * factor(saturation)
    return image.clamp(0.0, 1.0)


def mosaic(
    items: list[tuple[Tensor, Tensor, Tensor]], image_size: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Combine four (image, boxes, labels) items into one 2x2 mosaic.

    Each source is resized to a quadrant of the output, its boxes scaled and
    offset into place, and degenerate leftovers dropped. Mosaic multiplies the
    objects seen per optimization step and exposes them at half scale, which is
    what makes it effective for small-object robustness on small datasets.
    """
    if len(items) != 4:
        raise ValueError("mosaic requires exactly 4 items")
    image, target = mosaic_targets(
        [(image, {"boxes": boxes, "labels": labels}) for image, boxes, labels in items],
        image_size,
    )
    return image, target["boxes"], target["labels"]


def mosaic_targets(
    items: list[tuple[Tensor, dict[str, Tensor]]], image_size: int
) -> tuple[Tensor, dict[str, Tensor]]:
    """:func:`mosaic` for full training targets: boxes, labels, masks, keypoints.

    ``masks`` (M, s, s) at any resolution ``s`` (the dataset uses
    ``image_size // 4``) are resized into the matching quadrant of a mask
    canvas of the same resolution; ``keypoints`` (M, K, 3) move with their
    image, and unlabelled keypoints (visibility 0) stay at the origin. Items
    with fewer keypoints per object are padded with unlabelled ones. Objects
    whose box degenerates are dropped from every target together.
    """
    if len(items) != 4:
        raise ValueError("mosaic requires exactly 4 items")
    half = image_size // 2
    canvas = torch.zeros(3, half * 2, half * 2)
    offsets = [(0, 0), (half, 0), (0, half), (half, half)]
    has_masks = "masks" in items[0][1]
    has_keypoints = "keypoints" in items[0][1]
    mask_size = items[0][1]["masks"].shape[-1] if has_masks else 0
    num_kp = max((t["keypoints"].shape[1] for _, t in items), default=0) if has_keypoints else 0
    boxes_out: list[Tensor] = []
    labels_out: list[Tensor] = []
    masks_out: list[Tensor] = []
    kps_out: list[Tensor] = []
    for (image, target), (ox, oy) in zip(items, offsets):
        size = image.shape[-1]
        canvas[:, oy:oy + half, ox:ox + half] = F.interpolate(
            image.unsqueeze(0), size=(half, half), mode="bilinear", align_corners=False
        )[0]
        boxes, labels = target["boxes"], target["labels"]
        if not boxes.numel():
            continue
        scale = half / size
        moved = boxes * scale
        moved[:, [0, 2]] += ox
        moved[:, [1, 3]] += oy
        boxes_out.append(moved)
        labels_out.append(labels)
        if has_masks:
            masks_out.append(_place_masks(target["masks"], ox, oy, half, image_size, mask_size))
        if has_keypoints:
            kps_out.append(_move_keypoints(target["keypoints"], scale, ox, oy, num_kp))
    out: dict[str, Tensor] = {
        "boxes": torch.cat(boxes_out) if boxes_out else torch.zeros((0, 4)),
        "labels": torch.cat(labels_out) if labels_out else torch.zeros((0,), dtype=torch.long),
    }
    if has_masks:
        out["masks"] = (
            torch.cat(masks_out) if masks_out else torch.zeros((0, mask_size, mask_size))
        )
    if has_keypoints:
        out["keypoints"] = torch.cat(kps_out) if kps_out else torch.zeros((0, num_kp, 3))
    if canvas.shape[-1] != image_size:  # odd sizes: 2 * (S // 2) != S
        canvas = F.interpolate(
            canvas.unsqueeze(0), size=(image_size, image_size),
            mode="bilinear", align_corners=False,
        )[0]
        rescale = image_size / (half * 2)
        out["boxes"] = out["boxes"] * rescale
        if has_keypoints:
            out["keypoints"][..., :2] *= rescale
    keep = _valid(out["boxes"])
    return canvas, {key: value[keep] for key, value in out.items()}


def _valid(boxes: Tensor) -> Tensor:
    if not boxes.numel():
        return torch.zeros((boxes.shape[0],), dtype=torch.bool)
    return (boxes[:, 2] - boxes[:, 0] >= _MIN_BOX_SIDE) & (
        boxes[:, 3] - boxes[:, 1] >= _MIN_BOX_SIDE
    )


def _place_masks(
    masks: Tensor, ox: int, oy: int, half: int, image_size: int, mask_size: int
) -> Tensor:
    """Resize (M, s, s) masks into one quadrant of an empty (M, s, s) canvas."""
    ratio = mask_size / image_size
    x1, y1 = round(ox * ratio), round(oy * ratio)
    x2, y2 = round((ox + half) * ratio), round((oy + half) * ratio)
    placed = torch.zeros((masks.shape[0], mask_size, mask_size), dtype=masks.dtype)
    if masks.shape[0] and x2 > x1 and y2 > y1:
        tile = F.interpolate(
            masks.unsqueeze(1).float(), size=(y2 - y1, x2 - x1),
            mode="bilinear", align_corners=False,
        )[:, 0]
        placed[:, y1:y2, x1:x2] = (tile >= 0.5).to(masks.dtype)
    return placed


def _move_keypoints(keypoints: Tensor, scale: float, ox: int, oy: int, num_kp: int) -> Tensor:
    """Scale and offset (M, K, 3) keypoints, padding K up to ``num_kp``."""
    moved = keypoints.clone()
    visible = moved[..., 2] > 0
    moved[..., 0] = torch.where(visible, moved[..., 0] * scale + ox, moved[..., 0])
    moved[..., 1] = torch.where(visible, moved[..., 1] * scale + oy, moved[..., 1])
    if moved.shape[1] < num_kp:
        pad = torch.zeros((moved.shape[0], num_kp - moved.shape[1], 3))
        moved = torch.cat([moved, pad], dim=1)
    return moved


def keypoint_flip_index(names: list[str] | tuple[str, ...]) -> list[int] | None:
    """The keypoint order after a horizontal flip, from keypoint names.

    ``left_eye`` and ``right_eye`` (any case, ``-`` or ``_`` or space between
    words) trade places; names without a side map to themselves. Returns
    ``None`` when a sided name has no counterpart, because flipping would then
    teach a wrong skeleton.
    """
    import re

    def other_side(name: str) -> str:
        swap = {"left": "right", "right": "left", "Left": "Right", "Right": "Left",
                "LEFT": "RIGHT", "RIGHT": "LEFT"}
        return re.sub(r"(?<![A-Za-z])(left|right|Left|Right|LEFT|RIGHT)(?![a-z])",
                      lambda m: swap[m.group(1)], name)

    position = {name: i for i, name in enumerate(names)}
    index = []
    for name in names:
        mirrored = other_side(name)
        if mirrored not in position:
            return None
        index.append(position[mirrored])
    return index


def flip_targets(
    image: Tensor, target: dict[str, Tensor], width: int, flip_index: list[int] | None = None
) -> tuple[Tensor, dict[str, Tensor]]:
    """:func:`horizontal_flip` for full targets: boxes, masks and keypoints.

    Keypoints mirror their ``x`` (unlabelled ones stay at the origin) and are
    then reordered by ``flip_index`` so a left eye stays a left eye; flipping
    keypoints without a ``flip_index`` raises ``ValueError``.
    """
    image, boxes = horizontal_flip(image, target["boxes"], width)
    out = dict(target, boxes=boxes)
    if "masks" in target:
        out["masks"] = torch.flip(target["masks"], dims=[-1])
    if "keypoints" in target and target["keypoints"].shape[1]:
        if flip_index is None:
            raise ValueError("flipping keypoints needs a flip_index (left/right pairs)")
        keypoints = target["keypoints"].clone()
        visible = keypoints[..., 2] > 0
        keypoints[..., 0] = torch.where(visible, width - keypoints[..., 0], keypoints[..., 0])
        out["keypoints"] = keypoints[:, flip_index]
    return image, out
