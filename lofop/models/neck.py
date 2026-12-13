"""DeltaFusion: LOFOP's bidirectional feature fusion neck.

Lateral 1x1 projections bring C3/C4/C5 to one width; the stride-32 map gets
global :class:`PulseAttention`; a gated top-down pass then a gated bottom-up
pass produce P3/P4/P5. Fusion gates are learnable scalars normalized by
softmax, so training decides per level how much each direction contributes.

:class:`DeltaFusionV2` (the default from LOFOP 1.3) adds SPPF context pooling
on C5 and BiFPN-style fast normalized fusion weights, including a three-way
fusion on the middle level.

Design rationale: docs/lofop-detect.md section 2.2.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.blocks import SPPF, ConvNormAct, PulseAttention, RepConv, WeightedFuse
from lofop.registries import NECKS


class _GatedFuse(nn.Module):
    """Fuse two same-shape maps with softmax-normalized learnable weights."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(2))
        self.refine = ConvNormAct(channels, channels)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        gate = torch.softmax(self.weights, dim=0)
        return self.refine(gate[0] * a + gate[1] * b)


@NECKS.register()
class DeltaFusion(nn.Module):
    """Bidirectional pyramid fusion with attention on the coarsest level.

    Args:
        in_channels: Channels of the incoming C3/C4/C5 maps.
        width: Common channel width of the outgoing P3/P4/P5 maps.

    Forward takes ``[C3, C4, C5]`` and returns ``[P3, P4, P5]``, all with
    ``width`` channels at strides 8/16/32.
    """

    def __init__(self, in_channels: tuple[int, int, int], width: int = 96) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ModelError(
                "DeltaFusion expects exactly 3 input levels",
                context={"in_channels": list(in_channels)},
            )
        self.width = width
        self.laterals = nn.ModuleList(
            ConvNormAct(c, width, kernel_size=1) for c in in_channels
        )
        self.context = PulseAttention(width)
        self.top_down = nn.ModuleList(_GatedFuse(width) for _ in range(2))
        self.downsamples = nn.ModuleList(ConvNormAct(width, width, stride=2) for _ in range(2))
        self.bottom_up = nn.ModuleList(_GatedFuse(width) for _ in range(2))

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        if len(features) != 3:
            raise ModelError(
                "DeltaFusion received the wrong number of feature maps",
                context={"got": len(features)},
            )
        c3, c4, c5 = (lat(f) for lat, f in zip(self.laterals, features))
        c5 = self.context(c5)

        m4 = self.top_down[0](c4, F.interpolate(c5, size=c4.shape[-2:], mode="nearest"))
        p3 = self.top_down[1](c3, F.interpolate(m4, size=c3.shape[-2:], mode="nearest"))

        p4 = self.bottom_up[0](m4, self.downsamples[0](p3))
        p5 = self.bottom_up[1](c5, self.downsamples[1](p4))
        return [p3, p4, p5]


@NECKS.register()
class DeltaFusionV2(nn.Module):
    """Weighted bidirectional fusion with SPPF and attention on stride 32.

    Data flow (all maps ``width`` channels after the input projections)::

        c5 = PulseAttention(SPPF(C5))           c4, c3 = 1x1 projections
        m4 = fuse(c4, up(c5))                   p3 = fuse(c3, up(m4))
        p4 = fuse(c4, m4, down(p3))             p5 = fuse(c5, down(p4))

    Each ``fuse`` is a :class:`WeightedFuse`: learnable non-negative weights
    normalized as ``w_i / (sum(w) + eps)``, then a 3x3 refinement. The
    three-input P4 fusion keeps a direct path from the backbone's C4.

    Args:
        in_channels: Channels of the incoming C3/C4/C5 maps.
        width: Channel width of the outgoing P3/P4/P5 maps.
        sppf_kernel: Max-pool size inside SPPF.
        eps: Stabilizer of the fusion-weight normalization.
        rep: Build the four fusion refinements and the two stride-2
            bottom-up convolutions as :class:`~lofop.models.blocks.RepConv`
            (3x3 + 1x1 + identity branches while training). ``fuse()`` and
            every export merge them back into single 3x3 convolutions, so
            the deployed graph is the same size and speed as ``rep=False``.
            The 1x1 input projections stay plain: a 3x3 branch there would
            add real compute. The v2 configs set ``rep: true``.
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        width: int = 96,
        sppf_kernel: int = 5,
        eps: float = 1e-4,
        rep: bool = False,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ModelError(
                "DeltaFusionV2 expects exactly 3 input levels",
                context={"in_channels": list(in_channels)},
            )
        self.width = width
        self.laterals = nn.ModuleList(
            ConvNormAct(c, width, kernel_size=1) for c in in_channels[:2]
        )
        self.sppf = SPPF(in_channels[2], width, sppf_kernel)
        self.context = PulseAttention(width)
        self.top_down = nn.ModuleList(WeightedFuse(2, width, eps, rep) for _ in range(2))
        self.downsamples = nn.ModuleList(
            RepConv(width, width, stride=2) if rep else ConvNormAct(width, width, stride=2)
            for _ in range(2)
        )
        self.mid_fuse = WeightedFuse(3, width, eps, rep)
        self.top_fuse = WeightedFuse(2, width, eps, rep)

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        if len(features) != 3:
            raise ModelError(
                "DeltaFusionV2 received the wrong number of feature maps",
                context={"got": len(features)},
            )
        c3 = self.laterals[0](features[0])
        c4 = self.laterals[1](features[1])
        c5 = self.context(self.sppf(features[2]))

        m4 = self.top_down[0](c4, F.interpolate(c5, size=c4.shape[-2:], mode="nearest"))
        p3 = self.top_down[1](c3, F.interpolate(m4, size=c3.shape[-2:], mode="nearest"))

        p4 = self.mid_fuse(c4, m4, self.downsamples[0](p3))
        p5 = self.top_fuse(c5, self.downsamples[1](p4))
        return [p3, p4, p5]
