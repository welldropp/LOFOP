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


class RepConv(nn.Module):
    """Re-parameterizable convolution: three parallel branches in training, one at inference.

    Training computes ``act(BN(conv_kxk(x)) + BN(conv_1x1(x)) + BN(x))``: a
    ``k x k`` convolution, a ``1 x 1`` convolution and, when the input and
    output shapes match (``in_channels == out_channels`` and ``stride == 1``),
    an identity branch that is only a batch-norm. The extra branches give the
    block several gradient paths of different depth, which tends to train
    better than one convolution. All three are linear in ``x`` once the
    batch-norms use their running statistics, so :meth:`fuse` merges them
    into a single ``k x k`` convolution with bias that computes the same
    function: the deployed block costs exactly one convolution.

    The ``k x k`` branch keeps :class:`ConvNormAct`'s parameter names
    (``conv``, ``norm``). A checkpoint written for a ``ConvNormAct`` in this
    place therefore loads: the extra branches start with zero batch-norm
    scale, so the block computes what the old layer did and the branches
    learn from there.

    Args:
        in_channels: Input channels.
        out_channels: Output channels.
        kernel_size: Odd size of the main convolution (default 3).
        stride: Convolution stride; the identity branch needs 1.
        groups: Convolution groups, shared by both convolutions.
        act: Activation (:func:`make_activation`).
        identity: Add the identity branch when the shapes allow it.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        act: bool | str = True,
        identity: bool = True,
    ) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"RepConv needs an odd kernel_size, got {kernel_size}")
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride, self.groups = kernel_size, stride, groups
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                              padding=kernel_size // 2, groups=groups, bias=False)
        self.norm: nn.Module = nn.BatchNorm2d(out_channels)
        self.point: nn.Conv2d | None = nn.Conv2d(
            in_channels, out_channels, 1, stride, padding=0, groups=groups, bias=False,
        )
        self.point_norm: nn.BatchNorm2d | None = nn.BatchNorm2d(out_channels)
        self.identity: nn.BatchNorm2d | None = (
            nn.BatchNorm2d(out_channels)
            if identity and in_channels == out_channels and stride == 1 else None
        )
        self.act = make_activation(act)

    @property
    def fused(self) -> bool:
        """Whether the branches have been merged into one convolution."""
        return self.point is None

    def forward(self, x: Tensor) -> Tensor:
        out = self.norm(self.conv(x))
        if self.point is not None:
            out = out + self.point_norm(self.point(x))
        if self.identity is not None:
            out = out + self.identity(x)
        return self.act(out)

    def fuse(self) -> bool:
        """Merge every branch into one ``k x k`` convolution; True if anything changed.

        Uses the batch-norms' running statistics, so the merged block equals
        the original in eval mode (to float32 rounding) and is for inference
        and export. Puts the block in eval mode.
        """
        if self.fused:
            return False
        self.eval()
        kernel, bias = self.equivalent_kernel_bias()
        merged = nn.Conv2d(
            self.in_channels, self.out_channels, self.kernel_size, self.stride,
            padding=self.kernel_size // 2, groups=self.groups, bias=True,
        ).to(device=kernel.device, dtype=kernel.dtype)
        with torch.no_grad():
            merged.weight.copy_(kernel)
            merged.bias.copy_(bias)
        self.conv = merged
        self.norm = nn.Identity()
        self.point = None
        self.point_norm = None
        self.identity = None
        return True

    @torch.no_grad()
    def equivalent_kernel_bias(self) -> tuple[Tensor, Tensor]:
        """The ``(weight, bias)`` of the single convolution all branches add up to."""
        if self.fused:
            bias = self.conv.bias if self.conv.bias is not None else torch.zeros(
                self.out_channels, device=self.conv.weight.device, dtype=self.conv.weight.dtype)
            return self.conv.weight.clone(), bias.clone()
        main = fuse_conv_bn(self.conv, self.norm)
        kernel, bias = main.weight.clone(), main.bias.clone()
        centre = self.kernel_size // 2
        point = fuse_conv_bn(self.point, self.point_norm)
        kernel[:, :, centre, centre] += point.weight[:, :, 0, 0]
        bias += point.bias
        if self.identity is not None:
            per_group = self.in_channels // self.groups
            eye = torch.zeros_like(kernel)
            channels = torch.arange(self.out_channels, device=kernel.device)
            eye[channels, channels % per_group, centre, centre] = 1.0
            gain = torch.rsqrt(self.identity.running_var + self.identity.eps)
            if self.identity.affine:
                gain = gain * self.identity.weight
            shift = self.identity.bias if self.identity.affine else torch.zeros_like(gain)
            kernel += eye * gain.reshape(-1, 1, 1, 1)
            bias += shift - self.identity.running_mean * gain
        return kernel, bias

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args: object) -> None:
        # A ConvNormAct checkpoint for this slot: its conv / norm fill the main
        # branch, and the new branches start silent (zero batch-norm scale).
        if (
            self.point is not None and f"{prefix}conv.weight" in state_dict
            and f"{prefix}point.weight" not in state_dict
        ):
            silent = [("point_norm", self.point_norm)]
            state_dict[f"{prefix}point.weight"] = self.point.weight.detach().clone()
            if self.identity is not None:
                silent.append(("identity", self.identity))
            for name, norm in silent:
                state_dict[f"{prefix}{name}.weight"] = torch.zeros_like(norm.weight)
                state_dict[f"{prefix}{name}.bias"] = torch.zeros_like(norm.bias)
                state_dict[f"{prefix}{name}.running_mean"] = torch.zeros_like(norm.running_mean)
                state_dict[f"{prefix}{name}.running_var"] = torch.ones_like(norm.running_var)
                state_dict[f"{prefix}{name}.num_batches_tracked"] = torch.zeros_like(
                    norm.num_batches_tracked)
        super()._load_from_state_dict(state_dict, prefix, *args)


class LevelConvNormAct(nn.Module):
    """One convolution shared by every pyramid level, with a batch-norm per level.

    Detection heads run the same weights on P3/P4/P5, whose activation
    statistics differ; one batch-norm per level keeps each level's running
    statistics apart (a single shared batch-norm would average them), while
    the convolution stays shared. :meth:`fuse` folds each level's batch-norm
    into its own copy of the convolution, so the deployed graph holds plain
    convolutions only -- no normalization op, nothing for INT8 to trip on.

    Forward takes ``(x, level)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        levels: int,
        kernel_size: int = 3,
        groups: int = 1,
        act: bool | str = True,
    ) -> None:
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be >= 1")
        self.levels = levels
        self.conv: nn.Conv2d | None = nn.Conv2d(
            in_channels, out_channels, kernel_size, padding=kernel_size // 2,
            groups=groups, bias=False,
        )
        self.norms: nn.ModuleList | None = nn.ModuleList(
            nn.BatchNorm2d(out_channels) for _ in range(levels))
        self.level_convs: nn.ModuleList | None = None
        self.act = make_activation(act)

    @property
    def fused(self) -> bool:
        """Whether :meth:`fuse` has folded the batch-norms away."""
        return self.level_convs is not None

    def forward(self, x: Tensor, level: int) -> Tensor:
        if self.level_convs is not None:
            return self.act(self.level_convs[level](x))
        return self.act(self.norms[level](self.conv(x)))

    def fuse(self) -> bool:
        """Fold each level's batch-norm into its own convolution; True if anything changed."""
        if self.fused:
            return False
        self.eval()
        self.level_convs = nn.ModuleList(fuse_conv_bn(self.conv, norm) for norm in self.norms)
        self.conv = None
        self.norms = None
        return True


class LevelTower(nn.Module):
    """A stack of :class:`LevelConvNormAct` layers; forward takes ``(x, level)``.

    ``light=True`` makes every layer depthwise-separable: a 3x3 depthwise
    convolution then a 1x1 pointwise one, each with per-level batch-norm and
    activation -- roughly ``9 / out + 1`` times the multiply-adds of a dense
    3x3 layer (about 1/8 at 64 channels).
    """

    def __init__(
        self, in_channels: int, width: int, num_convs: int, levels: int, light: bool = False,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = in_channels
        for _ in range(num_convs):
            if light:
                layers.append(LevelConvNormAct(channels, channels, levels, 3, groups=channels))
                layers.append(LevelConvNormAct(channels, width, levels, 1))
            else:
                layers.append(LevelConvNormAct(channels, width, levels, 3))
            channels = width
        self.layers = nn.ModuleList(layers)

    def forward(self, x: Tensor, level: int) -> Tensor:
        for layer in self.layers:
            x = layer(x, level)
        return x


def run_tower(tower: nn.Module, x: Tensor, level: int) -> Tensor:
    """Apply a head tower: a :class:`LevelTower` gets the level, anything else just ``x``."""
    return tower(x, level) if isinstance(tower, LevelTower) else tower(x)


def reparameterize(module: nn.Module) -> int:
    """Merge the branches of every :class:`RepConv` inside ``module``, in place.

    Unlike :func:`fuse_modules` this touches nothing else, so batch-norms
    elsewhere stay as they are. Returns the number of blocks merged.
    """
    return sum(int(child.fuse()) for child in list(module.modules())
               if isinstance(child, RepConv))


def is_fused(module: nn.Module) -> bool:
    """Whether :func:`fuse_modules` would find nothing left to fold in ``module``.

    ``False`` while any :class:`ConvNormAct` keeps its batch-norm, a
    :class:`NeXtBlock` its layer scale, a :class:`RepConv` its branches, or
    an ``nn.Sequential`` a ``Conv2d`` directly followed by a ``BatchNorm2d``.
    """
    for child in module.modules():
        if isinstance(child, RepConv) and not child.fused:
            return False
        if isinstance(child, ConvNormAct) and isinstance(child.norm, nn.BatchNorm2d):
            return False
        if isinstance(child, NeXtBlock) and child.gamma is not None:
            return False
        if isinstance(child, LevelConvNormAct) and not child.fused:
            return False
        if isinstance(child, nn.Sequential):
            layers = list(child)
            if any(isinstance(a, nn.Conv2d) and isinstance(b, nn.BatchNorm2d)
                   for a, b in zip(layers, layers[1:])):
                return False
    return True


def has_folded(module: nn.Module) -> bool:
    """Whether :func:`fuse_modules` has already folded something in ``module``.

    True once any :class:`ConvNormAct` has lost its batch-norm or any
    :class:`RepConv` has merged its branches. Such a model is for inference:
    its checkpoints load only into a model fused the same way, and training it
    would run without the normalization it was designed with.
    """
    for child in module.modules():
        if isinstance(child, RepConv) and child.fused:
            return True
        if isinstance(child, ConvNormAct) and not isinstance(child.norm, nn.BatchNorm2d):
            return True
        if isinstance(child, LevelConvNormAct) and child.fused:
            return True
    return False


def has_branches(module: nn.Module) -> bool:
    """Whether ``module`` contains a :class:`RepConv` that has not been merged."""
    return any(isinstance(child, RepConv) and not child.fused for child in module.modules())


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
    Weights start equal. ``rep=True`` makes ``refine`` a :class:`RepConv`,
    which merges back into one 3x3 convolution at :meth:`fuse` time.
    """

    def __init__(
        self, num_inputs: int, channels: int, eps: float = 1e-4, rep: bool = False,
    ) -> None:
        super().__init__()
        self.weights = nn.Parameter(torch.ones(num_inputs))
        self.eps = eps
        self.refine: nn.Module = RepConv(channels, channels) if rep else ConvNormAct(
            channels, channels)

    def forward(self, *inputs: Tensor) -> Tensor:
        weights = torch.relu(self.weights)
        weights = weights / (weights.sum() + self.eps)
        fused = inputs[0] * weights[0]
        for index in range(1, len(inputs)):
            fused = fused + inputs[index] * weights[index]
        return self.refine(fused)
