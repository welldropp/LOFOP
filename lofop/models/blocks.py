"""Building blocks shared by LOFOP model components.

Design rationale for each block lives in docs/lofop-detect.md; docstrings here
describe behavior and shapes only.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def make_activation(act: bool | str) -> nn.Module:
    """Activation module by name: ``True``/``"silu"``, ``"relu6"``, ``"hardswish"``,
    ``"gelu"``; ``False``/``"none"`` gives the identity."""
    if act is True or act == "silu":
        return nn.SiLU(inplace=True)
    if act is False or act == "none":
        return nn.Identity()
    if act == "relu6":
        return nn.ReLU6(inplace=True)
    if act == "hardswish":
        return nn.Hardswish(inplace=True)
    if act == "gelu":
        return nn.GELU()
    raise ValueError(f"Unknown activation {act!r}")


def fuse_conv_bn(conv: nn.Conv2d, norm: nn.BatchNorm2d) -> nn.Conv2d:
    """Return one convolution equal to ``norm(conv(x))`` in inference mode.

    The batch-norm's running statistics and affine parameters are folded into
    the convolution's weight and bias, so the fused layer computes the same
    function with one kernel launch and no normalization pass.
    """
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
        conv.padding, conv.dilation, conv.groups, bias=True,
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        inv_std = torch.rsqrt(norm.running_var + norm.eps)
        gain = norm.weight * inv_std if norm.affine else inv_std
        shift = norm.bias if norm.affine else torch.zeros_like(gain)
        fused.weight.copy_(conv.weight * gain.reshape(-1, 1, 1, 1))
        conv_bias = conv.bias if conv.bias is not None else torch.zeros_like(gain)
        fused.bias.copy_((conv_bias - norm.running_mean) * gain + shift)
    return fused


def fuse_modules(module: nn.Module) -> int:
    """Fold every Conv2d + BatchNorm2d pair inside ``module``, in place.

    Handles LOFOP blocks that define ``fuse()`` (:class:`ConvNormAct`,
    :class:`NeXtBlock`) and plain ``nn.Sequential`` runs where a ``Conv2d`` is
    directly followed by a ``BatchNorm2d`` (the v1 SwiftNet layout). Puts the
    module in eval mode: fused weights encode the running statistics, so the
    result is for inference only.

    Returns:
        Number of normalization layers folded away.
    """
    module.eval()
    count = 0
    for child in list(module.modules()):
        if child is not module and hasattr(child, "fuse") and callable(child.fuse):
            count += int(child.fuse())
        elif isinstance(child, nn.Sequential):
            layers = list(child)
            for index in range(len(layers) - 1):
                conv, norm = layers[index], layers[index + 1]
                if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                    child[index] = fuse_conv_bn(conv, norm)
                    child[index + 1] = nn.Identity()
                    count += 1
    return count


class ConvNormAct(nn.Module):
    """Convolution + norm + activation, the basic composite unit.

    Uses BatchNorm (fusable into the conv for deployment, see :meth:`fuse`)
    and SiLU by default; ``act`` also accepts ``False`` or an activation name
    (:func:`make_activation`). ``padding`` defaults to ``kernel_size // 2``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        act: bool | str = True,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size, stride,
            padding=kernel_size // 2 if padding is None else padding,
            groups=groups, bias=False,
        )
        self.norm = nn.BatchNorm2d(out_channels)
        self.act = make_activation(act)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.norm(self.conv(x)))

    def fuse(self) -> bool:
        """Fold the batch-norm into the convolution; True if anything changed."""
        if not isinstance(self.norm, nn.BatchNorm2d):
            return False
        self.conv = fuse_conv_bn(self.conv, self.norm)
        self.norm = nn.Identity()
        return True


class RidgeBlock(nn.Module):
    """Residual inverted bottleneck: 7x7 depthwise -> expand -> project.

    Input and output shapes are identical; the residual connection is always
    active.
    """

    def __init__(self, channels: int, expansion: float = 2.0) -> None:
        super().__init__()
        hidden = int(channels * expansion)
        self.spatial = ConvNormAct(channels, channels, kernel_size=7, groups=channels, act=False)
        self.expand = ConvNormAct(channels, hidden, kernel_size=1)
        self.project = ConvNormAct(hidden, channels, kernel_size=1, act=False)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.project(self.expand(self.spatial(x)))


class PulseAttention(nn.Module):
    """Single-head global self-attention over a small feature map.

    Intended for the stride-32 pyramid level only, where the token count is
    tiny (400 tokens at 640px input); cost grows quadratically with tokens.
    Residual, with a learnable output gate initialized to zero so inserting
    the block never degrades an untrained network.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.gate = nn.Parameter(torch.zeros(1))
        self.scale = channels ** -0.5

    def forward(self, x: Tensor) -> Tensor:
        batch, channels, height, width = x.shape
        query, key, value = self.qkv(x).flatten(2).chunk(3, dim=1)  # (B, C, N)
        attn = torch.softmax(query.transpose(1, 2) @ key * self.scale, dim=-1)  # (B, N, N)
        out = (value @ attn.transpose(1, 2)).reshape(batch, channels, height, width)
        return x + self.gate * self.proj(out)


def round_channels(channels: float, divisor: int = 8) -> int:
    """Round to a multiple of ``divisor``, never dropping more than 10%."""
    rounded = max(divisor, int(channels + divisor / 2) // divisor * divisor)
    if rounded < 0.9 * channels:
        rounded += divisor
    return int(rounded)


class FusedMBConv(nn.Module):
    """Fused inverted residual: 3x3 conv (expand) -> 1x1 projection, + residual.

    The expansion and the spatial filter share one dense 3x3 convolution,
    which runs faster than a depthwise pair on the large, few-channel maps of
    early stages. With ``expansion == 1`` the block is a single 3x3
    convolution. The residual is used whenever input and output shapes match.
    """

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1, expansion: float = 4.0,
    ) -> None:
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        if expansion == 1.0:
            self.expand = ConvNormAct(in_channels, out_channels, 3, stride)
            self.project = nn.Identity()
        else:
            hidden = round_channels(in_channels * expansion)
            self.expand = ConvNormAct(in_channels, hidden, 3, stride)
            self.project = ConvNormAct(hidden, out_channels, 1, act=False)

    def forward(self, x: Tensor) -> Tensor:
        out = self.project(self.expand(x))
        return x + out if self.use_residual else out


class NeXtBlock(nn.Module):
    """Large-kernel residual block: 7x7 depthwise -> 1x1 expand -> 1x1 project.

    One normalization (after the depthwise filter) and one activation (after
    the expansion), with a learnable per-channel layer scale on the residual
    branch. :meth:`fuse` folds the norm into the depthwise convolution and the
    layer scale into the projection.
    """

    def __init__(
        self, channels: int, expansion: float = 4.0, kernel_size: int = 7,
        layer_scale: float = 1e-6,
    ) -> None:
        super().__init__()
        hidden = round_channels(channels * expansion)
        self.spatial = ConvNormAct(channels, channels, kernel_size, groups=channels, act=False)
        self.expand = nn.Conv2d(channels, hidden, 1)
        self.act = nn.SiLU(inplace=True)
        self.project = nn.Conv2d(hidden, channels, 1)
        self.gamma: nn.Parameter | None = nn.Parameter(torch.full((channels,), layer_scale))

    def forward(self, x: Tensor) -> Tensor:
        out = self.project(self.act(self.expand(self.spatial(x))))
        if self.gamma is not None:
            out = out * self.gamma.reshape(1, -1, 1, 1)
        return x + out

    def fuse(self) -> bool:
        changed = self.spatial.fuse()
        if self.gamma is not None:
            with torch.no_grad():
                self.project.weight.mul_(self.gamma.reshape(-1, 1, 1, 1))
                self.project.bias.mul_(self.gamma)
            self.gamma = None
            changed = True
        return changed


class SPPF(nn.Module):
    """Fast spatial pyramid pooling: three chained max-pools, concatenated.

    Chaining ``k x k`` pools gives receptive fields of ``k``, ``2k - 1`` and
    ``3k - 2`` at the cost of three small pools. Maps ``in_channels`` to
    ``out_channels`` at the same resolution.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5) -> None:
        super().__init__()
        hidden = max(in_channels // 2, 8)
        self.reduce = ConvNormAct(in_channels, hidden, 1)
        self.pool = nn.MaxPool2d(kernel_size, stride=1, padding=kernel_size // 2)
        self.merge = ConvNormAct(hidden * 4, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.reduce(x)
        first = self.pool(x)
        second = self.pool(first)
        third = self.pool(second)
        return self.merge(torch.cat([x, first, second, third], dim=1))


class WeightedFuse(nn.Module):
    """Fuse same-shape maps with normalized non-negative learnable weights.

    ``out = refine(sum_i w_i * x_i / (sum_i w_i + eps))`` with ``w = relu(p)``:
    cheaper than a softmax and each input's contribution can drop to zero.
    Weights start equal.
    """

    def __init__(self, num_inputs: int, channels: int, eps: float = 1e-4) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_inputs))
        self.eps = eps
        self.refine = ConvNormAct(channels, channels)

    def forward(self, *inputs: Tensor) -> Tensor:
        weights = torch.relu(self.weights)
        weights = weights / (weights.sum() + self.eps)
        fused = inputs[0] * weights[0]
        for index in range(1, len(inputs)):
            fused = fused + inputs[index] * weights[index]
        return self.refine(fused)
