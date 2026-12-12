"""RidgeNet and RidgeNetV2: LOFOP's convolutional backbones.

:class:`RidgeNet` (v1): a stem downsamples 4x, then four stages of
:class:`RidgeBlock`s run at strides 4/8/16/32.

:class:`RidgeNetV2` (v2, the default from LOFOP 1.3): a 4x4 patchify stem,
:class:`FusedMBConv` stages at the high-resolution C2/C3 levels and
:class:`NeXtBlock` stages at C4/C5, with stage widths from a structured
geometric rule.

Both return the last three stage outputs (C3, C4, C5) for the neck. Design
rationale: docs/lofop-detect.md section 2.1.
"""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.blocks import (
    ConvNormAct,
    FusedMBConv,
    NeXtBlock,
    RidgeBlock,
    fuse_modules,
    round_channels,
)
from lofop.registries import BACKBONES


@BACKBONES.register()
class RidgeNet(nn.Module):
    """Multi-scale feature extractor.

    Args:
        widths: Channel count of each of the four stages.
        depths: Number of RidgeBlocks in each stage.
        in_channels: Input image channels.
        expansion: Expansion ratio inside each RidgeBlock.

    Forward returns ``[C3, C4, C5]`` at strides 8/16/32 with channels
    ``widths[1:]``.
    """

    def __init__(
        self,
        widths: tuple[int, int, int, int] = (48, 96, 192, 384),
        depths: tuple[int, int, int, int] = (1, 2, 4, 2),
        in_channels: int = 3,
        expansion: float = 2.0,
    ) -> None:
        super().__init__()
        if len(widths) != 4 or len(depths) != 4:
            raise ModelError(
                "RidgeNet needs exactly 4 stage widths and depths",
                context={"widths": list(widths), "depths": list(depths)},
            )
        self.widths = tuple(widths)
        self.stem = nn.Sequential(
            ConvNormAct(in_channels, widths[0] // 2, stride=2),
            ConvNormAct(widths[0] // 2, widths[0], stride=2),
        )
        stages = []
        prev = widths[0]
        for stage_index, (width, depth) in enumerate(zip(widths, depths)):
            layers: list[nn.Module] = []
            if stage_index > 0:
                layers.append(ConvNormAct(prev, width, stride=2))
            elif prev != width:
                layers.append(ConvNormAct(prev, width, kernel_size=1))
            layers.extend(RidgeBlock(width, expansion) for _ in range(depth))
            stages.append(nn.Sequential(*layers))
            prev = width
        self.stages = nn.ModuleList(stages)

    @property
    def out_channels(self) -> tuple[int, int, int]:
        """Channels of the returned C3/C4/C5 maps."""
        return self.widths[1], self.widths[2], self.widths[3]

    def forward(self, x: Tensor) -> list[Tensor]:
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features[1:]


def structured_widths(
    base_width: int, growth: float = 2.0, stages: int = 4, divisor: int = 8,
) -> tuple[int, ...]:
    """Stage widths from a geometric rule: ``base_width * growth**i``, rounded.

    The RegNet observation behind it: good networks widen by a near-constant
    factor per stage, so a family is described by two numbers instead of a
    hand-tuned list per size. Each width is rounded to a multiple of
    ``divisor`` (hardware-friendly channel counts).
    """
    if base_width < 1 or growth <= 0:
        raise ModelError(
            "base_width must be >= 1 and growth > 0",
            context={"base_width": base_width, "growth": growth},
        )
    return tuple(round_channels(base_width * growth ** i, divisor) for i in range(stages))


@BACKBONES.register()
class RidgeNetV2(nn.Module):
    """Hybrid Fused-MBConv / large-kernel backbone emitting ``[C3, C4, C5]``.

    Layout, for an input of side S::

        stem    4x4 conv, stride 4 + BN             -> C2 width, S/4
        stage 1 Fused-MBConv x depths[0]            -> C2, S/4
        stage 2 Fused-MBConv (first stride 2)       -> C3, S/8
        stage 3 2x2 conv s2 + BN, NeXtBlock x d     -> C4, S/16
        stage 4 2x2 conv s2 + BN, NeXtBlock x d     -> C5, S/32

    Dense 3x3 convolutions (Fused-MBConv) are fastest where maps are large and
    channels few; depthwise 7x7 blocks win where maps are small and channels
    many, and give C4/C5 the large receptive field detection needs.

    Args:
        widths: Explicit channels of the four stages. When omitted they come
            from :func:`structured_widths` (``base_width``, ``width_growth``).
        depths: Blocks per stage.
        base_width: C2 width for the structured rule.
        width_growth: Per-stage width factor for the structured rule.
        expansions: Expansion ratio of each stage's blocks. A ratio of 1 in
            stage 1 makes its blocks single 3x3 convolutions.
        fused_stages: How many leading stages use Fused-MBConv (the rest use
            :class:`NeXtBlock`); 2 means C2/C3.
        layer_scale: Initial layer-scale of the NeXt blocks.
        in_channels: Input image channels.
    """

    def __init__(
        self,
        widths: Sequence[int] | None = None,
        depths: Sequence[int] = (1, 2, 3, 1),
        base_width: int = 32,
        width_growth: float = 2.0,
        expansions: Sequence[float] = (1.0, 2.0, 4.0, 4.0),
        fused_stages: int = 2,
        layer_scale: float = 1e-6,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        widths = tuple(widths) if widths is not None else structured_widths(
            base_width, width_growth
        )
        if len(widths) != 4 or len(depths) != 4 or len(expansions) != 4:
            raise ModelError(
                "RidgeNetV2 needs exactly 4 stage widths, depths and expansions",
                context={"widths": list(widths), "depths": list(depths),
                         "expansions": list(expansions)},
            )
        if min(depths) < 1 or not 0 <= fused_stages <= 4:
            raise ModelError(
                "Every stage needs a block and fused_stages must be in [0, 4]",
                context={"depths": list(depths), "fused_stages": fused_stages},
            )
        self.widths = widths
        self.stem = ConvNormAct(in_channels, widths[0], 4, stride=4, act=False, padding=0)
        stages = []
        prev = widths[0]
        for index, (width, depth, ratio) in enumerate(zip(widths, depths, expansions)):
            layers: list[nn.Module] = []
            if index < fused_stages:
                stride = 1 if index == 0 else 2
                layers.append(FusedMBConv(prev, width, stride, ratio))
                layers.extend(FusedMBConv(width, width, 1, ratio) for _ in range(depth - 1))
            else:
                if index > 0:
                    layers.append(ConvNormAct(prev, width, 2, stride=2, act=False, padding=0))
                elif prev != width:
                    layers.append(ConvNormAct(prev, width, 1, act=False))
                layers.extend(
                    NeXtBlock(width, ratio, layer_scale=layer_scale) for _ in range(depth)
                )
            stages.append(nn.Sequential(*layers))
            prev = width
        self.stages = nn.ModuleList(stages)

    @property
    def out_channels(self) -> tuple[int, int, int]:
        """Channels of the returned C3/C4/C5 maps."""
        return self.widths[1], self.widths[2], self.widths[3]

    def forward(self, x: Tensor) -> list[Tensor]:
        x = self.stem(x)
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features[1:]

    def fuse(self) -> bool:
        """Fold every batch-norm (and layer scale) into its convolution, in place."""
        return fuse_modules(self) > 0
