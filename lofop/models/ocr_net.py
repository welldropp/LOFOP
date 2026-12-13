"""LofopOCR: LOFOP's own two-stage OCR network.

A clean-room implementation, written from the published method
descriptions:

* **Text detection** -- a LOFOP backbone (:class:`SwiftNetV2` for
  ``lofop-ocr-n``, :class:`RidgeNetV2` for ``lofop-ocr-s``) feeds a small
  feature pyramid (:class:`TextFPN`) and a Differentiable Binarization head
  (:class:`DBHead`). The head predicts a text probability map P and a
  threshold map T; training also supervises the approximate binary map
  ``B = sigmoid(k * (P - T))``, which teaches the network to separate
  touching words. Inference needs P alone (see :mod:`lofop.runtime.ocr`).
* **Text recognition** -- :class:`TextRecognizer` reads a cropped line of
  fixed height: depthwise-separable convolutions shrink the height to one
  row while keeping a column every 4 pixels, a convolutional sequence mixer
  widens each column's context, and a linear classifier emits one
  probability per symbol (plus the CTC blank) per column. Trained with the
  Connectionist Temporal Classification loss, decoded best-path.

Both stages are plain convolutions, so they export to every LOFOP target.
Label maps for detection training come from :func:`db_targets` (numpy and
OpenCV, run in the data loader).
"""

from __future__ import annotations

import math
import string
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.blocks import ConvNormAct
from lofop.registries import MODELS

__all__ = [
    "DEFAULT_CHARSET",
    "DBHead",
    "LofopOCR",
    "TextFPN",
    "TextRecognizer",
    "db_loss",
    "db_targets",
]

# Printable ASCII: digits, letters, punctuation and the space.
DEFAULT_CHARSET = string.digits + string.ascii_letters + string.punctuation + " "
SHRINK_RATIO = 0.4  # text regions shrink by area * (1 - r^2) / perimeter
THRESH_MIN, THRESH_MAX = 0.3, 0.7


class TextFPN(nn.Module):
    """Top-down fusion of C3/C4/C5 into one stride-8 map of ``width`` channels."""

    def __init__(self, in_channels: Sequence[int], width: int = 96) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ModelError("TextFPN takes three feature maps (C3, C4, C5)")
        quarter = max(8, width // 4)
        self.lateral = nn.ModuleList(ConvNormAct(c, width, 1) for c in in_channels)
        self.smooth = nn.ModuleList(ConvNormAct(width, quarter, 3) for _ in in_channels)
        self.out_channels = quarter * len(in_channels)

    def forward(self, features: Sequence[Tensor]) -> Tensor:
        laterals = [layer(x) for layer, x in zip(self.lateral, features)]
        for index in range(len(laterals) - 1, 0, -1):
            laterals[index - 1] = laterals[index - 1] + F.interpolate(
                laterals[index], size=laterals[index - 1].shape[-2:], mode="nearest")
        size = laterals[0].shape[-2:]
        maps = [
            smooth(x) if i == 0 else F.interpolate(smooth(x), size=size, mode="nearest")
            for i, (smooth, x) in enumerate(zip(self.smooth, laterals))
        ]
        return torch.cat(maps, dim=1)


def _upsampling_branch(channels: int) -> nn.Sequential:
    """Stride 8 -> stride 2 map of one channel (logits)."""
    mid = max(8, channels // 4)
    return nn.Sequential(
        ConvNormAct(channels, mid, 3),
        nn.ConvTranspose2d(mid, mid, 2, stride=2, bias=False),
        nn.BatchNorm2d(mid),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(mid, 1, 2, stride=2),
    )


class DBHead(nn.Module):
    """Differentiable Binarization head: probability and threshold maps.

    Args:
        in_channels: Channels of the fused stride-8 map.
        k: Amplification of the differentiable binarization step.
    """

    def __init__(self, in_channels: int, k: float = 50.0) -> None:
        super().__init__()
        self.k = float(k)
        self.probability = _upsampling_branch(in_channels)
        self.threshold = _upsampling_branch(in_channels)
        # Text is rare; start the probability map near 1% so early training is stable.
        nn.init.constant_(self.probability[-1].bias, -4.6)

    def forward(self, x: Tensor, size: Sequence[int]) -> dict[str, Tensor]:
        logits = F.interpolate(self.probability(x), size=tuple(size), mode="bilinear",
                               align_corners=False)
        if not self.training:
            return {"probability": torch.sigmoid(logits)}
        threshold = torch.sigmoid(F.interpolate(self.threshold(x), size=tuple(size),
                                                mode="bilinear", align_corners=False))
        probability = torch.sigmoid(logits)
        return {
            "probability_logits": logits,
            "probability": probability,
            "threshold": threshold,
            "binary_logits": self.k * (probability - threshold),
        }


class _LineBlock(nn.Module):
    """Depthwise-separable block; ``stride`` may differ in height and width."""

    def __init__(self, in_channels: int, out_channels: int,
                 stride: tuple[int, int] = (1, 1)) -> None:
        super().__init__()
        self.depthwise = ConvNormAct(in_channels, in_channels, 3, stride=stride,  # type: ignore[arg-type]
                                     groups=in_channels, act="hardswish")
        self.pointwise = ConvNormAct(in_channels, out_channels, 1, act="hardswish")
        self.residual = stride == (1, 1) and in_channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        y = self.pointwise(self.depthwise(x))
        return x + y if self.residual else y


class _SequenceMixer(nn.Module):
    """Residual depthwise 1-D convolution over the column sequence."""

    def __init__(self, channels: int, kernel: int = 7) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, (1, kernel), padding=(0, kernel // 2),
                                   groups=channels, bias=False)
        self.norm = nn.BatchNorm2d(channels)
        self.pointwise = ConvNormAct(channels, channels, 1, act="hardswish")

    def forward(self, x: Tensor) -> Tensor:
        return x + self.pointwise(self.norm(self.depthwise(x)))


class TextRecognizer(nn.Module):
    """CTC line recognizer: (B, 3, height, W) -> (B, W/4, num_classes) logits.

    Args:
        num_classes: Symbols plus one (index 0 is the CTC blank).
        widths: Channels of the stem and the three stages.
        depths: Blocks per stage.
        mixer_layers: Sequence-mixer layers after the height is pooled away.
        height: Line height the model reads (a multiple of 16).
    """

    def __init__(
        self,
        num_classes: int,
        widths: Sequence[int] = (32, 64, 128, 192),
        depths: Sequence[int] = (1, 2, 2),
        mixer_layers: int = 2,
        height: int = 32,
    ) -> None:
        super().__init__()
        if height % 16:
            raise ModelError("The recognizer height must be a multiple of 16",
                             context={"height": height})
        if len(widths) != 4 or len(depths) != 3:
            raise ModelError("TextRecognizer takes 4 widths and 3 depths")
        self.height = int(height)
        self.stem = ConvNormAct(3, widths[0], 3, stride=2, act="hardswish")  # H/2, W/2
        strides = ((2, 2), (2, 1), (2, 1))  # -> H/16, W/4
        stages = []
        prev = widths[0]
        for width, depth, stride in zip(widths[1:], depths, strides):
            blocks = [_LineBlock(prev, width, stride)]
            blocks += [_LineBlock(width, width) for _ in range(depth - 1)]
            stages.append(nn.Sequential(*blocks))
            prev = width
        self.stages = nn.Sequential(*stages)
        self.mixer = nn.Sequential(*(_SequenceMixer(prev) for _ in range(mixer_layers)))
        self.classifier = nn.Conv2d(prev, num_classes, 1)
        self.num_classes = int(num_classes)

    def forward(self, lines: Tensor) -> Tensor:
        x = self.stages(self.stem(lines))
        x = x.mean(dim=2, keepdim=True)  # (B, C, 1, T)
        x = self.classifier(self.mixer(x))  # (B, classes, 1, T)
        return x.squeeze(2).transpose(1, 2)  # (B, T, classes)


@MODELS.register()
class LofopOCR(nn.Module):
    """Text detector + recognizer (see the module docs).

    Args:
        backbone: Feature extractor returning ``[C3, C4, C5]``.
        fpn_width: Channels of the detector's feature pyramid.
        recognizer: Keyword arguments of :class:`TextRecognizer`
            (``widths``, ``depths``, ``mixer_layers``, ``height``).
        charset: Symbols the recognizer reads; index ``i + 1`` is
            ``charset[i]`` (index 0 is the CTC blank).
        k: Differentiable-binarization amplification.
        image_size: Default detector input size (longest side).
        max_line_width: Widest recognizer input after resizing to ``height``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        fpn_width: int = 96,
        recognizer: dict[str, Any] | None = None,
        charset: str | Sequence[str] = DEFAULT_CHARSET,
        k: float = 50.0,
        image_size: int = 640,
        max_line_width: int = 320,
    ) -> None:
        super().__init__()
        self.charset = list(charset)
        if len(set(self.charset)) != len(self.charset) or not self.charset:
            raise ModelError("The OCR charset needs unique, non-empty symbols")
        self.backbone = backbone
        channels = getattr(backbone, "out_channels", None)
        if channels is None:
            raise ModelError("The OCR backbone must expose out_channels")
        self.fpn = TextFPN(tuple(channels), fpn_width)
        self.det_head = DBHead(self.fpn.out_channels, k=k)
        self.recognizer_config = dict(recognizer or {})
        self.recognizer = TextRecognizer(len(self.charset) + 1, **self.recognizer_config)
        self.image_size = int(image_size)
        self.max_line_width = int(max_line_width)

    @property
    def line_height(self) -> int:
        return self.recognizer.height

    def detect(self, images: Tensor) -> dict[str, Tensor]:
        """Detector maps for normalized (B, 3, H, W) images (H, W multiples of 32)."""
        return self.det_head(self.fpn(self.backbone(images)), images.shape[-2:])

    def recognize(self, lines: Tensor) -> Tensor:
        """(B, T, classes) logits for normalized (B, 3, height, W) line crops."""
        return self.recognizer(lines)

    def forward(self, images: Tensor) -> Tensor:
        """The text probability map (inference)."""
        return self.detect(images)["probability"]

    # -- vocabulary ------------------------------------------------------------------

    def encode(self, text: str) -> list[int]:
        """Class indices of ``text`` (symbols outside the charset are dropped)."""
        lookup = {c: i + 1 for i, c in enumerate(self.charset)}
        return [lookup[c] for c in text if c in lookup]

    def extend_charset(self, symbols: Sequence[str]) -> int:
        """Add new ``symbols``, growing the classifier; trained rows are kept.

        Returns how many symbols were added.
        """
        new = [s for s in dict.fromkeys(symbols) if s not in set(self.charset)]
        if not new:
            return 0
        old = self.recognizer.classifier
        grown = nn.Conv2d(old.in_channels, old.out_channels + len(new), 1).to(old.weight.device)
        with torch.no_grad():
            grown.weight[: old.out_channels] = old.weight
            grown.bias[: old.out_channels] = old.bias
        self.recognizer.classifier = grown
        self.recognizer.num_classes = grown.out_channels
        self.charset.extend(new)
        return len(new)

    # -- losses ----------------------------------------------------------------------

    def detection_loss(self, images: Tensor, maps: Tensor) -> dict[str, Tensor]:
        """DB loss; ``maps`` stacks (shrink, shrink_mask, threshold, threshold_mask)."""
        return db_loss(self.detect(images), maps)

    def recognition_loss(self, lines: Tensor, labels: Tensor, lengths: Tensor) -> Tensor:
        """CTC loss of ``lines`` against concatenated ``labels`` of ``lengths``."""
        logits = self.recognize(lines)  # (B, T, C)
        log_probs = logits.float().log_softmax(-1).transpose(0, 1)  # (T, B, C)
        steps = torch.full((logits.shape[0],), logits.shape[1], dtype=torch.long,
                           device=logits.device)
        return F.ctc_loss(log_probs, labels, steps, lengths, blank=0, zero_infinity=True)


def db_loss(outputs: dict[str, Tensor], maps: Tensor, *, negative_ratio: float = 3.0
            ) -> dict[str, Tensor]:
    """Probability (balanced BCE), binary (dice) and threshold (L1) losses."""
    shrink, shrink_mask, threshold, threshold_mask = maps.unbind(1)
    logits = outputs["probability_logits"].squeeze(1)
    bce = F.binary_cross_entropy_with_logits(logits.float(), shrink.float(), reduction="none")
    positive = (shrink * shrink_mask) > 0.5
    negative = (shrink < 0.5) & (shrink_mask > 0.5)
    positives = int(positive.sum())
    negatives = min(int(negative.sum()), int(max(positives, 1) * negative_ratio))
    negative_loss = bce[negative]
    if negatives < negative_loss.numel():
        negative_loss = negative_loss.topk(negatives).values  # hard negatives
    probability_loss = (bce[positive].sum() + negative_loss.sum()) / (positives + negatives + 1e-6)
    binary = torch.sigmoid(outputs["binary_logits"].squeeze(1).float())
    intersection = (binary * shrink * shrink_mask).sum()
    union = (binary * shrink_mask).sum() + (shrink * shrink_mask).sum() + 1e-6
    binary_loss = 1.0 - 2.0 * intersection / union
    l1 = (outputs["threshold"].squeeze(1).float() - threshold).abs()
    threshold_loss = (l1 * threshold_mask).sum() / (threshold_mask.sum() + 1e-6)
    total = probability_loss + binary_loss + 10.0 * threshold_loss
    return {"total": total, "probability": probability_loss.detach(),
            "binary": binary_loss.detach(), "threshold": threshold_loss.detach()}


def db_targets(polygons: Sequence[Any], ignore: Sequence[bool], height: int, width: int
               ) -> Any:
    """Training maps for one image: (4, H, W) float32 numpy array.

    Channels: shrunk text region, its loss mask (0 over ignored text),
    threshold map in ``[0.3, 0.7]`` and its mask (the band around each
    text border). Each polygon is an (N, 2) array in image pixels.
    """
    import cv2
    import numpy as np

    shrink = np.zeros((height, width), np.float32)
    shrink_mask = np.ones((height, width), np.float32)
    threshold = np.zeros((height, width), np.float32)
    threshold_mask = np.zeros((height, width), np.float32)
    for polygon, ignored in zip(polygons, ignore):
        polygon = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        area = abs(cv2.contourArea(polygon))
        perimeter = cv2.arcLength(polygon, True)
        if area < 1.0 or perimeter < 1.0:
            continue
        distance = area * (1 - SHRINK_RATIO ** 2) / perimeter
        pad = int(math.ceil(distance)) + 2
        x0 = max(0, int(polygon[:, 0].min()) - pad)
        y0 = max(0, int(polygon[:, 1].min()) - pad)
        x1 = min(width, int(math.ceil(polygon[:, 0].max())) + pad + 1)
        y1 = min(height, int(math.ceil(polygon[:, 1].max())) + pad + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        local = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(local, [np.round(polygon - [x0, y0]).astype(np.int32)], 1)
        if ignored:
            shrink_mask[y0:y1, x0:x1][local > 0] = 0.0
            continue
        inside = cv2.distanceTransform(local, cv2.DIST_L2, 3)
        outside = cv2.distanceTransform(1 - local, cv2.DIST_L2, 3)
        core = inside > distance
        if not core.any():  # too small to shrink: train it as ignored
            shrink_mask[y0:y1, x0:x1][local > 0] = 0.0
            continue
        shrink[y0:y1, x0:x1][core] = 1.0
        border = np.where(local > 0, inside, outside)
        band = border <= distance
        value = np.clip(1.0 - border / max(distance, 1e-6), 0.0, 1.0)
        window = threshold[y0:y1, x0:x1]
        window[band] = np.maximum(window[band], value[band])
        threshold_mask[y0:y1, x0:x1][band] = 1.0
    threshold = THRESH_MIN + (THRESH_MAX - THRESH_MIN) * threshold
    return np.stack([shrink, shrink_mask, threshold, threshold_mask])
