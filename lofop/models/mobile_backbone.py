"""SwiftNet: an inverted-residual backbone for the edge tier.

LOFOP's default :class:`~lofop.models.backbone.RidgeNet` is a large-kernel
depthwise design tuned for accuracy per parameter. SwiftNet trades some of
that for latency on weak hardware, using the inverted-residual pattern that
mobile CPUs execute well: expand pointwise, filter depthwise at low spatial
cost, project back down, and add a residual when the shapes allow it.

Two deliberate choices over a textbook inverted residual:

* **Squeeze-excite on the deepest two stages only.** Channel gating pays for
  itself where channels are many and spatial size is small; on early
  high-resolution stages it costs latency for little accuracy.
* **ReLU6 rather than SiLU.** It quantises cleanly to INT8, which matters for
  the TensorRT and edge-runtime paths LOFOP targets.

Emits ``[C3, C4, C5]`` at strides 8/16/32, the same contract as RidgeNet, so
it drops into any LOFOP neck without further changes.

:class:`SwiftNetV2` (the ``mb-*`` default from LOFOP 1.3) uses channel-split
shuffle units on the high-resolution C2/C3 stages, where memory traffic
dominates, and hard-swish inverted residuals with squeeze-excite on C4/C5.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.blocks import ConvNormAct, fuse_modules
from lofop.registries import BACKBONES


def _round_channels(channels: float, divisor: int = 8) -> int:
    """Round to a multiple of ``divisor``, never dropping more than 10%."""
    rounded = max(divisor, int(channels + divisor / 2) // divisor * divisor)
    if rounded < 0.9 * channels:
        rounded += divisor
    return int(rounded)


class SqueezeExcite(nn.Module):
    """Global-context channel gate."""

    def __init__(self, channels: int, ratio: float = 0.25) -> None:
        super().__init__()
        hidden = max(8, _round_channels(channels * ratio))
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.expand = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        weights = x.mean(dim=(2, 3), keepdim=True)
        weights = torch.relu(self.reduce(weights))
        return x * torch.sigmoid(self.expand(weights))


class InvertedResidual(nn.Module):
    """Expand -> depthwise -> project, with an optional residual.

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count.
        stride: Spatial stride of the depthwise convolution.
        expansion: Channel multiplier for the internal bottleneck. An
            expansion of 1 skips the expand convolution entirely.
        kernel_size: Depthwise kernel size.
        use_se: Insert a :class:`SqueezeExcite` after the depthwise stage.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expansion: float = 4.0,
        kernel_size: int = 3,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        hidden = _round_channels(in_channels * expansion)
        self.use_residual = stride == 1 and in_channels == out_channels

        layers: list[nn.Module] = []
        if hidden != in_channels:
            layers += [
                nn.Conv2d(in_channels, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU6(inplace=True),
            ]
        layers += [
            nn.Conv2d(
                hidden, hidden, kernel_size, stride=stride,
                padding=kernel_size // 2, groups=hidden, bias=False,
            ),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
        ]
        if use_se:
            layers.append(SqueezeExcite(hidden))
        layers += [
            nn.Conv2d(hidden, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        ]
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        out = self.block(x)
        return x + out if self.use_residual else out


@BACKBONES.register()
class SwiftNet(nn.Module):
    """Inverted-residual feature extractor emitting ``[C3, C4, C5]``.

    Args:
        widths: Output channels of the four stages (strides 4/8/16/32).
        depths: Number of inverted-residual blocks per stage.
        expansion: Bottleneck expansion inside each block.
        stem_channels: Channels of the stride-2 stem. Defaults to the first
            stage's width.
        kernel_size: Depthwise kernel size used throughout.

    Returns the last three stages, so ``widths[1:]`` are the channel counts a
    neck should be configured with.
    """

    def __init__(
        self,
        widths: tuple[int, ...] = (24, 48, 96, 192),
        depths: tuple[int, ...] = (1, 2, 3, 1),
        expansion: float = 4.0,
        stem_channels: int | None = None,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        if len(widths) != 4 or len(depths) != 4:
            raise ModelError(
                "SwiftNet expects 4 stage widths and 4 stage depths",
                context={"widths": list(widths), "depths": list(depths)},
            )
        if min(depths) < 1:
            raise ModelError("Every stage needs at least one block",
                             context={"depths": list(depths)})

        stem = _round_channels(stem_channels if stem_channels is not None else widths[0])
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem),
            nn.ReLU6(inplace=True),
        )

        stages = []
        in_channels = stem
        for index, (width, depth) in enumerate(zip(widths, depths)):
            out_channels = _round_channels(width)
            blocks = [
                InvertedResidual(
                    in_channels, out_channels, stride=2, expansion=expansion,
                    kernel_size=kernel_size, use_se=index >= 2,
                )
            ]
            blocks += [
                InvertedResidual(
                    out_channels, out_channels, stride=1, expansion=expansion,
                    kernel_size=kernel_size, use_se=index >= 2,
                )
                for _ in range(depth - 1)
            ]
            stages.append(nn.Sequential(*blocks))
            in_channels = out_channels
        self.stages = nn.ModuleList(stages)
        self.out_channels = tuple(_round_channels(w) for w in widths[1:])

    def forward(self, x: Tensor) -> list[Tensor]:
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features[1:]


def shuffle_index(channels: int, groups: int = 2) -> Tensor:
    """Channel order that interleaves ``groups`` equal channel groups.

    For 6 channels and 2 groups: ``[0, 3, 1, 4, 2, 5]``.
    """
    return torch.arange(channels).reshape(groups, channels // groups).t().reshape(-1)


def channel_shuffle(x: Tensor, groups: int = 2) -> Tensor:
    """Interleave channel groups so information crosses the split branches.

    Implemented as a gather with a fixed channel permutation rather than the
    usual reshape -> transpose -> reshape: it exports to one ONNX ``Gather``
    on the channel axis, independent of batch and spatial size, which every
    runtime (ONNX Runtime, TensorRT, OpenVINO) handles with dynamic shapes.
    """
    return x.index_select(1, shuffle_index(x.shape[1], groups).to(x.device))


class HardSqueezeExcite(nn.Module):
    """Squeeze-excite with a hard-sigmoid gate (cheap, quantization-friendly)."""

    def __init__(self, channels: int, ratio: float = 0.25) -> None:
        super().__init__()
        hidden = max(8, _round_channels(channels * ratio))
        self.reduce = nn.Conv2d(channels, hidden, 1)
        self.act = nn.ReLU(inplace=True)
        self.expand = nn.Conv2d(hidden, channels, 1)
        self.gate = nn.Hardsigmoid(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        weights = self.act(self.reduce(x.mean(dim=(2, 3), keepdim=True)))
        return x * self.gate(self.expand(weights))


class ShuffleUnit(nn.Module):
    """Channel-split unit: half the channels pass through, half are filtered.

    Stride 1: the input is split 50/50; one half goes 1x1 -> 3x3 depthwise ->
    1x1 and is concatenated with the untouched half, then the channels are
    shuffled. Stride 2: both branches see the whole input (one depthwise ->
    1x1, one 1x1 -> depthwise -> 1x1), each producing half of
    ``out_channels``, so the unit halves resolution and can change width.
    """

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1, act: str = "relu6",
    ) -> None:
        super().__init__()
        if out_channels % 2:
            raise ModelError("ShuffleUnit needs an even output width",
                             context={"out_channels": out_channels})
        if stride == 1 and in_channels != out_channels:
            raise ModelError("A stride-1 ShuffleUnit keeps its width",
                             context={"in": in_channels, "out": out_channels})
        self.stride = stride
        self.register_buffer("order", shuffle_index(out_channels), persistent=False)
        half = out_channels // 2
        branch_in = in_channels if stride == 2 else half
        self.branch = nn.Sequential(
            ConvNormAct(branch_in, half, 1, act=act),
            ConvNormAct(half, half, 3, stride, groups=half, act=False),
            ConvNormAct(half, half, 1, act=act),
        )
        self.shortcut = nn.Sequential(
            ConvNormAct(in_channels, in_channels, 3, stride, groups=in_channels, act=False),
            ConvNormAct(in_channels, half, 1, act=act),
        ) if stride == 2 else None

    def forward(self, x: Tensor) -> Tensor:
        if self.shortcut is None:
            keep, work = x.chunk(2, dim=1)
            out = torch.cat([keep, self.branch(work)], dim=1)
        else:
            out = torch.cat([self.shortcut(x), self.branch(x)], dim=1)
        return out.index_select(1, self.order)


class HardInvertedResidual(nn.Module):
    """Inverted residual with hard-swish and an optional hard squeeze-excite."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expansion: float = 4.0,
        kernel_size: int = 3,
        use_se: bool = True,
        act: str = "hardswish",
    ) -> None:
        super().__init__()
        hidden = _round_channels(in_channels * expansion)
        self.use_residual = stride == 1 and in_channels == out_channels
        self.expand = (
            ConvNormAct(in_channels, hidden, 1, act=act) if hidden != in_channels
            else nn.Identity()
        )
        self.spatial = ConvNormAct(hidden, hidden, kernel_size, stride, groups=hidden, act=act)
        self.excite = HardSqueezeExcite(hidden) if use_se else nn.Identity()
        self.project = ConvNormAct(hidden, out_channels, 1, act=False)

    def forward(self, x: Tensor) -> Tensor:
        out = self.project(self.excite(self.spatial(self.expand(x))))
        return x + out if self.use_residual else out


@BACKBONES.register()
class SwiftNetV2(nn.Module):
    """Ultra-edge backbone: shuffle units on C2/C3, hard inverted residuals on C4/C5.

    Args:
        widths: Output channels of the four stages (strides 4/8/16/32);
            rounded to multiples of 8.
        depths: Blocks per stage (the first block of each stage downsamples).
        expansion: Bottleneck expansion of the C4/C5 inverted residuals.
        stem_channels: Channels of the stride-2 stem (default 16).
        kernel_size: Depthwise kernel of the C4/C5 blocks.
        se_stages: Stage indices (0-3) whose inverted residuals use
            squeeze-excite; only stages 2 and 3 are inverted-residual stages.

    Early stages use ReLU6 and late stages hard-swish -- both piecewise
    linear, so they quantize cleanly to INT8. Returns ``[C3, C4, C5]``;
    ``out_channels`` gives their widths.
    """

    def __init__(
        self,
        widths: Sequence[int] = (32, 64, 128, 256),
        depths: Sequence[int] = (1, 3, 3, 1),
        expansion: float = 4.0,
        stem_channels: int = 16,
        kernel_size: int = 5,
        se_stages: Sequence[int] = (2, 3),
    ) -> None:
        super().__init__()
        if len(widths) != 4 or len(depths) != 4 or min(depths) < 1:
            raise ModelError(
                "SwiftNetV2 expects 4 stage widths and 4 depths >= 1",
                context={"widths": list(widths), "depths": list(depths)},
            )
        widths = tuple(_round_channels(w) for w in widths)
        stem = _round_channels(stem_channels)
        self.stem = ConvNormAct(3, stem, 3, stride=2, act="relu6")
        stages = []
        prev = stem
        for index, (width, depth) in enumerate(zip(widths, depths)):
            if index < 2:
                blocks: list[nn.Module] = [ShuffleUnit(prev, width, stride=2)]
                blocks += [ShuffleUnit(width, width) for _ in range(depth - 1)]
            else:
                use_se = index in se_stages
                blocks = [HardInvertedResidual(
                    prev, width, 2, expansion, kernel_size, use_se=use_se,
                )]
                blocks += [
                    HardInvertedResidual(width, width, 1, expansion, kernel_size, use_se=use_se)
                    for _ in range(depth - 1)
                ]
            stages.append(nn.Sequential(*blocks))
            prev = width
        self.stages = nn.ModuleList(stages)
        self.out_channels = widths[1:]

    def forward(self, x: Tensor) -> list[Tensor]:
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features[1:]

    def fuse(self) -> bool:
        """Fold every batch-norm into its convolution, in place."""
        return fuse_modules(self) > 0
