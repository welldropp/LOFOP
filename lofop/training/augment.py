"""Original detection augmentations on (image tensor, boxes, labels) triples.

All ops take CHW float tensors in [0, 1] with xyxy pixel boxes -- the same
representation :class:`~lofop.training.torch_data.DetectionTorchDataset`
produces -- and are implemented with plain tensor math (no numpy, no external
augmentation library). They are sampling-free building blocks; the dataset
decides when and with what probability to apply them, so eval paths and
existing flip-only training remain byte-for-byte unchanged.

The two mosaics also take 8-bit (uint8, 0-255) images, which is what the
dataset gives them: four images then cost a quarter of the memory traffic, and
the result is converted to float once, at the end.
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

    bright, contrasted, saturated = factor(brightness), factor(contrast), factor(saturation)
    # The three steps written as one sum over the pixels, their gray value and
    # the image mean, so the large tensors are walked once instead of nine times.
    gray = image.mean(dim=0, keepdim=True)
    shift = gray.mean() * (bright * (1.0 - contrasted))
    gain = bright * contrasted
    return (image * (gain * saturated)).add_(
        gray * (gain * (1.0 - saturated)) + shift).clamp_(0.0, 1.0)


def _resize(image: Tensor, height: int, width: int) -> Tensor:
    """``image`` (C, H, W) bilinearly resized, in its own dtype.

    The channels-last layout is several times faster than CHW here, and most
    of all for uint8, whose results are rounded to whole levels.
    """
    batch = image.unsqueeze(0).contiguous(memory_format=torch.channels_last)
    return F.interpolate(batch, size=(height, width), mode="bilinear",
                         align_corners=False)[0].contiguous()


def _pad_level(image: Tensor, pad_value: float) -> float:
    """``pad_value`` (a [0, 1] intensity) in the units of ``image``."""
    return pad_value if image.is_floating_point() else round(pad_value * 255)


def _as_float(image: Tensor) -> Tensor:
    return image if image.is_floating_point() else image.float().div_(255.0)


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
    canvas = torch.zeros((3, half * 2, half * 2), dtype=items[0][0].dtype)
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
        canvas[:, oy:oy + half, ox:ox + half] = _resize(image, half, half)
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
        canvas = _resize(canvas, image_size, image_size)
        rescale = image_size / (half * 2)
        out["boxes"] = out["boxes"] * rescale
        if has_keypoints:
            out["keypoints"][..., :2] *= rescale
    keep = _valid(out["boxes"])
    return _as_float(canvas), {key: value[keep] for key, value in out.items()}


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


# -- recipe augmentations (used only when a dataset turns them on) -----------------------


def random_affine(
    image: Tensor,
    target: dict[str, Tensor],
    *,
    scale: tuple[float, float] = (0.5, 1.5),
    translate: float = 0.1,
    pad_value: float = 0.447,
    min_visible: float = 0.25,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Randomly zoom (``scale``) and shift (``translate`` x side) a square item.

    The image is resized by a factor drawn from ``scale`` and placed with its
    centre moved by up to ``translate`` of the side, on a ``pad_value``
    canvas (the letterbox colour). Boxes, masks and keypoints move with it.
    Boxes are clipped to the canvas; an object keeps less than
    ``min_visible`` of its box area or ends thinner than 2 px is dropped from
    every target. Keypoints that leave the canvas become unlabelled.
    """
    size = image.shape[-1]
    factor = random.uniform(*scale)
    new = max(1, round(size * factor))
    ox = round((size - new) / 2 + random.uniform(-translate, translate) * size)
    oy = round((size - new) / 2 + random.uniform(-translate, translate) * size)
    resized = _resize(image, new, new)
    canvas = torch.full_like(image, pad_value)
    _paste(canvas, resized, ox, oy)
    real = new / size  # the exact factor after rounding
    out = dict(target)
    boxes = target["boxes"]
    if boxes.numel():
        moved = boxes * real
        moved[:, [0, 2]] += ox
        moved[:, [1, 3]] += oy
        clipped = moved.clamp(0, size)
        before = (moved[:, 2] - moved[:, 0]) * (moved[:, 3] - moved[:, 1])
        after = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
        keep = _valid(clipped) & (after >= min_visible * before.clamp(min=1e-6))
        out["boxes"] = clipped
    else:
        keep = torch.zeros((0,), dtype=torch.bool)
    if "masks" in target:
        masks = target["masks"]
        mask_size = masks.shape[-1]
        ratio = mask_size / size
        placed = torch.zeros_like(masks)
        side = max(1, round(new * ratio))
        if masks.shape[0]:
            tile = F.interpolate(masks.unsqueeze(1).float(), size=(side, side),
                                 mode="bilinear", align_corners=False)[:, 0]
            _paste(placed, (tile >= 0.5).to(masks.dtype), round(ox * ratio), round(oy * ratio))
        out["masks"] = placed
    if "keypoints" in target:
        kps = target["keypoints"].clone()
        visible = kps[..., 2] > 0
        kps[..., 0] = torch.where(visible, kps[..., 0] * real + ox, kps[..., 0])
        kps[..., 1] = torch.where(visible, kps[..., 1] * real + oy, kps[..., 1])
        inside = (kps[..., 0] >= 0) & (kps[..., 0] < size) & (kps[..., 1] >= 0) & (
            kps[..., 1] < size)
        lost = visible & ~inside
        kps[lost] = 0.0
        out["keypoints"] = kps
    return canvas, {key: value[keep] for key, value in out.items()}


def full_scale_mosaic(
    items: list[tuple[Tensor, dict[str, Tensor]]],
    image_size: int,
    *,
    scale: tuple[float, float] = (0.5, 1.5),
    translate: float = 0.1,
    pad_value: float = 0.447,
    min_visible: float = 0.25,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Four square items on a canvas twice as wide, zoomed and cropped to ``image_size``.

    The mosaic of the training recipes. Unlike :func:`mosaic_targets`, which
    halves every image, each item keeps its own size: the four meet at a
    random point in the middle of a ``2 * image_size`` canvas, one per
    quadrant. The output is a window on that canvas, zoomed by a factor drawn
    from ``scale`` and moved by up to ``translate`` of the output side. Objects
    therefore appear at ``scale`` times their normal size, not half of it.

    Boxes, masks (any square resolution) and keypoints move with their image,
    by the exact zoom after rounding. Clipping, ``min_visible`` and lost
    keypoints work as in :func:`random_affine`.
    """
    if len(items) != 4:
        raise ValueError("mosaic requires exactly 4 items")
    size = image_size
    if any(image.shape[-2:] != (size, size) for image, _ in items):
        raise ValueError(f"mosaic items must be {size}x{size}, the output size")
    meet_x = round(random.uniform(0.5, 1.5) * size)
    meet_y = round(random.uniform(0.5, 1.5) * size)
    # Only the canvas pixels the output shows are built: a window of ``side``
    # whole pixels at (left, top), then resized once to the output.
    side = max(1, round(size / random.uniform(*scale)))
    left = round(size - side / 2 + random.uniform(-translate, translate) * side)
    top = round(size - side / 2 + random.uniform(-translate, translate) * side)
    zoom = size / side
    first = items[0][0]
    window = torch.full((3, side, side), _pad_level(first, pad_value), dtype=first.dtype)
    has_masks = "masks" in items[0][1]
    has_keypoints = "keypoints" in items[0][1]
    num_kp = max(t["keypoints"].shape[1] for _, t in items) if has_keypoints else 0
    parts: list[dict[str, Tensor]] = []
    corners = [(meet_x - size, meet_y - size), (meet_x, meet_y - size),
               (meet_x - size, meet_y), (meet_x, meet_y)]
    for (image, target), (corner_x, corner_y) in zip(items, corners):
        ox, oy = corner_x - left, corner_y - top  # the item's corner in the window
        _paste(window, image, ox, oy)
        moved = (target["boxes"] + torch.tensor([ox, oy, ox, oy])) * zoom
        clipped = moved.clamp(0, size)
        before = (moved[:, 2] - moved[:, 0]) * (moved[:, 3] - moved[:, 1])
        after = (clipped[:, 2] - clipped[:, 0]) * (clipped[:, 3] - clipped[:, 1])
        keep = _valid(clipped) & (after >= min_visible * before.clamp(min=1e-6))
        part = {"boxes": clipped[keep], "labels": target["labels"][keep]}
        if has_masks:
            part["masks"] = _window_masks(target["masks"][keep], ox / size, oy / size, zoom)
        if has_keypoints:
            points = _move_keypoints(target["keypoints"][keep], 1.0, ox, oy, num_kp)
            points[..., :2] *= zoom
            inside = ((points[..., :2] >= 0) & (points[..., :2] < size)).all(dim=-1)
            points[~inside] = 0.0
            part["keypoints"] = points
        parts.append(part)
    if side != size:
        window = _resize(window, size, size)
    return _as_float(window), {key: torch.cat([part[key] for part in parts]) for key in parts[0]}


def _window_masks(masks: Tensor, ox: float, oy: float, zoom: float) -> Tensor:
    """(M, s, s) masks of an item whose corner sits at ``(ox, oy)`` (in item
    sides, before zooming) of a window zoomed by ``zoom``, on the window's own
    (s, s) grid. Sampled at the exact position, with no rounding to whole cells."""
    grid_size = masks.shape[-1]
    if not masks.shape[0]:
        return masks
    centres = (torch.arange(grid_size) + 0.5) / grid_size / zoom
    xs, ys = centres - ox, centres - oy  # position inside the item, 0..1
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    inside = (grid_x >= 0) & (grid_x < 1) & (grid_y >= 0) & (grid_y < 1)
    sampled = F.grid_sample(
        masks.unsqueeze(0).float(), torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0) * 2 - 1,
        mode="bilinear", padding_mode="border", align_corners=False,
    )[0]
    return ((sampled >= 0.5) & inside).to(masks.dtype)


def _paste(canvas: Tensor, tile: Tensor, ox: int, oy: int) -> None:
    """Copy ``tile`` (C, h, w) into ``canvas`` (C, H, W) at ``(ox, oy)``, cropping."""
    height, width = canvas.shape[-2:]
    th, tw = tile.shape[-2:]
    x1, y1 = max(ox, 0), max(oy, 0)
    x2, y2 = min(ox + tw, width), min(oy + th, height)
    if x2 > x1 and y2 > y1:
        canvas[..., y1:y2, x1:x2] = tile[..., y1 - oy:y2 - oy, x1 - ox:x2 - ox]


def mixup_targets(
    first: tuple[Tensor, dict[str, Tensor]],
    second: tuple[Tensor, dict[str, Tensor]],
    ratio: float,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Blend two items: ``ratio * first + (1 - ratio) * second``, with both targets.

    Every object of both images is kept (the blend is close to even, so both
    stay visible). Keypoints are padded to the larger count.
    """
    (image_a, target_a), (image_b, target_b) = first, second
    image = image_a * ratio + image_b * (1.0 - ratio)
    out: dict[str, Tensor] = {}
    for key in target_a:
        a, b = target_a[key], target_b[key]
        if key == "keypoints" and a.shape[1] != b.shape[1]:
            count = max(a.shape[1], b.shape[1])
            a = _pad_keypoints(a, count)
            b = _pad_keypoints(b, count)
        out[key] = torch.cat([a, b])
    return image, out


def _pad_keypoints(keypoints: Tensor, count: int) -> Tensor:
    if keypoints.shape[1] >= count:
        return keypoints
    pad = torch.zeros((keypoints.shape[0], count - keypoints.shape[1], 3))
    return torch.cat([keypoints, pad], dim=1)


def copy_paste(
    image: Tensor,
    target: dict[str, Tensor],
    donor_image: Tensor,
    donor_target: dict[str, Tensor],
    *,
    fraction: float = 0.5,
    min_visible: float = 0.25,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Paste instances of a donor item, cut out by their masks, onto an item.

    Each donor object is chosen with probability ``fraction`` (at least one
    when the donor has any). Its pixels replace the image's where its mask is
    set; objects of the image that keep less than ``min_visible`` of their
    mask are dropped, the rest have the pasted pixels removed from their
    masks. Needs ``masks`` in both targets (instance segmentation).
    """
    count = donor_target["boxes"].shape[0]
    if count == 0:
        return image, target
    chosen = torch.rand(count) < fraction
    if not chosen.any():
        chosen[random.randrange(count)] = True
    pasted = {key: value[chosen] for key, value in donor_target.items()}
    union = pasted["masks"].amax(dim=0) > 0.5                       # (m, m) mask grid
    pixels = F.interpolate(union[None, None].float(), size=image.shape[-2:],
                           mode="nearest")[0, 0] > 0.5
    image = torch.where(pixels.unsqueeze(0), donor_image, image)
    masks = target["masks"]
    area = masks.flatten(1).sum(dim=1)
    remaining = masks * (~union).to(masks.dtype)
    keep = remaining.flatten(1).sum(dim=1) >= min_visible * area.clamp(min=1e-6)
    kept = {key: value[keep] for key, value in target.items()}
    kept["masks"] = remaining[keep]
    out: dict[str, Tensor] = {}
    for key in kept:
        a, b = kept[key], pasted[key]
        if key == "keypoints" and a.shape[1] != b.shape[1]:
            size = max(a.shape[1], b.shape[1])
            a, b = _pad_keypoints(a, size), _pad_keypoints(b, size)
        out[key] = torch.cat([a, b])
    return image, out
