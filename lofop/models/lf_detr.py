"""LF-DETR: LOFOP's native, NMS-free transformer detector family.

LF-DETR (``lf-detr-n``, ``lf-detr-s``, ``lf-detr-ex``) is a set-prediction
detector built from three registered components, so every part can be swapped
in a config like any other LOFOP model:

* ``backbone/LumenNet`` -- a hybrid backbone. Convolutional stages (cheap,
  good at local texture) at the fine strides; transformer stages (global
  context) at the coarse strides, where the token count is small enough for
  full self-attention to stay affordable on edge hardware.
* ``neck/LumenEncoder`` -- a transformer encoder over the stride-32 tokens,
  then top-down and bottom-up convolutional fusion into a ``[P3, P4, P5]``
  pyramid of one common width.
* ``head/LumenHead`` -- a query decoder with *encoder-side query selection*:
  every pyramid location proposes a box and class score, the best ``K``
  proposals become the decoder's initial queries and reference boxes, and
  each decoder layer refines the boxes of the one before. Training assigns
  each object to exactly one query (:class:`~lofop.models.PivotMatcher`), so
  inference emits no duplicates and runs **no NMS**.

The model itself, :class:`LFDETR`, is a :class:`~lofop.models.LofopQuery`:
it shares the set-prediction losses, the threshold-and-sort ``predict`` and
the NMS-free export contract (see :class:`lofop.deploy.onnx_export.QueryExportWrapper`).

Everything here is plain tensor arithmetic and standard attention -- no
deformable sampling, no custom operators -- so the full network exports to
ONNX, TensorRT, OpenVINO, LiteRT and TorchScript unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.blocks import ConvNormAct, RidgeBlock
from lofop.models.denoising import (
    ContrastiveDenoising,
    DenoisingQueries,
    drop_unused_denoising_keys,
)
from lofop.models.query_detector import LofopQuery
from lofop.models.query_head import SlateHead, _inverse_sigmoid
from lofop.registries import BACKBONES, HEADS, MODELS, NECKS

__all__ = [
    "Attention", "DecoderOutputs", "LFDETR", "LumenBlock", "LumenEncoder", "LumenHead",
    "LumenNet", "box_sine_embedding", "sine_position_2d",
]


# --------------------------------------------------------------------- helpers


def sine_position_2d(height: int, width: int, channels: int, like: Tensor,
                     temperature: float = 10000.0) -> Tensor:
    """Fixed 2-D sinusoidal position encoding for an ``height x width`` grid.

    Returns ``(height * width, channels)`` in row-major order -- the order of
    ``feature.flatten(2)``. A quarter of the channels encode ``sin(x)``,
    ``cos(x)``, ``sin(y)`` and ``cos(y)`` each, at geometrically spaced
    frequencies. Computed from the grid size, so it follows the input
    resolution (including in a dynamic-shape export).
    """
    if channels % 4 != 0:
        raise ModelError("Position encoding width must be divisible by 4",
                         context={"channels": channels})
    quarter = channels // 4
    ys = torch.arange(height, dtype=like.dtype, device=like.device)
    xs = torch.arange(width, dtype=like.dtype, device=like.device)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    freq = torch.arange(quarter, dtype=like.dtype, device=like.device) / quarter
    freq = 1.0 / (temperature ** freq)
    out_x = grid_x.reshape(-1, 1) * freq.reshape(1, -1)
    out_y = grid_y.reshape(-1, 1) * freq.reshape(1, -1)
    return torch.cat([out_x.sin(), out_x.cos(), out_y.sin(), out_y.cos()], dim=1)


def box_sine_embedding(boxes: Tensor, channels: int, temperature: float = 10000.0) -> Tensor:
    """Sinusoidal embedding of normalized ``cxcywh`` boxes.

    ``(..., 4)`` in ``[0, 1]`` to ``(..., channels)``: each coordinate gets
    ``channels / 4`` features, half sines and half cosines, so the decoder's
    positional query knows where -- and how large -- its reference box is.
    """
    if channels % 8 != 0:
        raise ModelError("Box embedding width must be divisible by 8",
                         context={"channels": channels})
    eighth = channels // 8
    freq = torch.arange(eighth, dtype=boxes.dtype, device=boxes.device) / eighth
    freq = 2.0 * math.pi / (temperature ** freq)
    angles = boxes.unsqueeze(-1) * freq  # (..., 4, eighth)
    embedded = torch.cat([angles.sin(), angles.cos()], dim=-1)  # (..., 4, channels / 4)
    return embedded.flatten(-2)


class _MLP(nn.Module):
    """``depth`` linear layers with ReLU between them."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, depth: int) -> None:
        super().__init__()
        dims = [in_dim] + [hidden] * (depth - 1) + [out_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x: Tensor) -> Tensor:
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index < len(self.layers) - 1:
                x = F.relu(x)
        return x


def _check_heads(width: int, num_heads: int, where: str) -> None:
    if num_heads < 1 or width % num_heads != 0:
        raise ModelError(f"{where}: width must be divisible by num_heads",
                         context={"width": width, "num_heads": num_heads})


class Attention(nn.Module):
    """Multi-head scaled dot-product attention, written out in plain ops.

    Projections, a ``(B, heads, N, d)`` split with ``-1`` for the token
    count, ``softmax(q k^T / sqrt(d)) v`` and an output projection. Unlike
    ``nn.MultiheadAttention`` (whose traced graph fixes the sequence length)
    this exports to ONNX with symbolic token counts, and it lowers to the
    MatMul / Softmax ops every edge runtime supports.

    Args:
        width: Model width; must be divisible by ``num_heads``.
        num_heads: Attention heads.
        dropout: Dropout on the attention weights (training only).
    """

    def __init__(self, width: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        _check_heads(width, num_heads, "Attention")
        self.num_heads = num_heads
        self.head_dim = width // num_heads
        self.scale = self.head_dim ** -0.5
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x: Tensor) -> Tensor:
        batch = x.shape[0]
        return x.reshape(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query: Tensor, key: Tensor, value: Tensor,
                mask: Tensor | None = None) -> Tensor:
        """Attend ``query`` to ``key``/``value``.

        ``mask``: optional (Nq, Nk) bool, ``True`` where attention is blocked
        (every row must leave at least one key open). Used by denoising
        training only, so exported graphs carry no mask.
        """
        batch, width = query.shape[0], query.shape[-1]
        q = self._split(self.query(query)) * self.scale
        k = self._split(self.key(key))
        v = self._split(self.value(value))
        scores = q @ k.transpose(-2, -1)
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        weights = self.dropout(torch.softmax(scores, dim=-1))
        mixed = (weights @ v).transpose(1, 2).reshape(batch, -1, width)
        return self.output(mixed)


# -------------------------------------------------------------------- backbone


class LumenBlock(nn.Module):
    """Transformer block on a feature map.

    A 3x3 depthwise convolution adds a position signal that follows the
    input size (no fixed-length table to interpolate), then pre-norm
    multi-head self-attention and an MLP, each residual. Input and output are
    ``(B, C, H, W)``.

    Args:
        channels: Feature width.
        num_heads: Attention heads; must divide ``channels``.
        mlp_ratio: Hidden width of the MLP relative to ``channels``.
    """

    def __init__(self, channels: int, num_heads: int, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        _check_heads(channels, num_heads, "LumenBlock")
        hidden = int(channels * mlp_ratio)
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.norm_attention = nn.LayerNorm(channels)
        self.attention = Attention(channels, num_heads)
        self.norm_mlp = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.position(x)
        batch, channels, height, width = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        normed = self.norm_attention(tokens)
        attended = self.attention(normed, normed, normed)
        tokens = tokens + attended
        tokens = tokens + self.mlp(self.norm_mlp(tokens))
        return tokens.transpose(1, 2).reshape(batch, channels, height, width)


@BACKBONES.register()
class LumenNet(nn.Module):
    """Hybrid convolution / transformer backbone for LF-DETR.

    A two-convolution stem (stride 4) and four stages, each opening with a
    stride-2 convolution (except the first). Stages listed in
    ``attention_stages`` are made of :class:`LumenBlock` transformer blocks;
    the others of convolutional :class:`~lofop.models.blocks.RidgeBlock`
    blocks.

    Args:
        widths: Channels of the four stages (strides 4, 8, 16, 32).
        depths: Blocks per stage.
        attention_stages: Indices (0-3) of the transformer stages. Attention
            cost grows with the square of the token count, so the default
            keeps it on stride 32 only; larger variants add stride 16.
        head_dim: Channels per attention head.
        mlp_ratio: MLP width of the transformer blocks.
        expansion: Expansion of the convolutional blocks.
        in_channels: Input image channels.

    Forward returns ``[C3, C4, C5]`` at strides 8/16/32 with channels
    ``widths[1:]``.
    """

    def __init__(
        self,
        widths: tuple[int, int, int, int] = (48, 96, 192, 384),
        depths: tuple[int, int, int, int] = (1, 2, 3, 2),
        attention_stages: tuple[int, ...] = (3,),
        head_dim: int = 32,
        mlp_ratio: float = 2.0,
        expansion: float = 2.0,
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        if len(widths) != 4 or len(depths) != 4:
            raise ModelError(
                "LumenNet needs exactly 4 stage widths and depths",
                context={"widths": list(widths), "depths": list(depths)},
            )
        if any(stage not in range(4) for stage in attention_stages):
            raise ModelError("attention_stages must be stage indices 0-3",
                             context={"attention_stages": list(attention_stages)})
        self.widths = tuple(int(w) for w in widths)
        self.attention_stages = tuple(int(s) for s in attention_stages)
        self.stem = nn.Sequential(
            ConvNormAct(in_channels, widths[0] // 2, stride=2),
            ConvNormAct(widths[0] // 2, widths[0], stride=2),
        )
        stages = []
        prev = widths[0]
        for index, (width, depth) in enumerate(zip(widths, depths)):
            layers: list[nn.Module] = []
            if index > 0:
                layers.append(ConvNormAct(prev, width, stride=2))
            if index in self.attention_stages:
                heads = max(1, width // head_dim)
                layers.extend(LumenBlock(width, heads, mlp_ratio) for _ in range(depth))
            else:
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


# ------------------------------------------------------------------------ neck


class _EncoderLayer(nn.Module):
    """Pre-norm transformer encoder layer with an additive position encoding."""

    def __init__(self, width: int, num_heads: int, feedforward: int, dropout: float) -> None:
        super().__init__()
        self.norm_attention = nn.LayerNorm(width)
        self.attention = Attention(width, num_heads, dropout)
        self.norm_ff = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(feedforward, width),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor, position: Tensor) -> Tensor:
        normed = self.norm_attention(tokens)
        query = normed + position
        attended = self.attention(query, query, normed)
        tokens = tokens + self.dropout(attended)
        return tokens + self.dropout(self.feedforward(self.norm_ff(tokens)))


class _FuseBlock(nn.Module):
    """Concatenate two maps, project to ``width``, refine with conv blocks."""

    def __init__(self, width: int, depth: int, expansion: float) -> None:
        super().__init__()
        self.project = ConvNormAct(2 * width, width, kernel_size=1)
        self.blocks = nn.Sequential(*(RidgeBlock(width, expansion) for _ in range(depth)))

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        return self.blocks(self.project(torch.cat([a, b], dim=1)))


@NECKS.register()
class LumenEncoder(nn.Module):
    """Transformer encoder on stride 32, then bidirectional pyramid fusion.

    Global self-attention runs only on the coarsest level, where the token
    count is ``(S / 32)^2`` (400 at 640 px): enough to relate every region
    of the image to every other at a small, fixed cost. The finer levels get
    that context through top-down fusion, and the coarse level regains detail
    through bottom-up fusion.

    Args:
        in_channels: Channels of the incoming C3/C4/C5 maps.
        width: Common channel width of the outgoing P3/P4/P5 maps; must be
            divisible by 4 (position encoding) and by ``num_heads``.
        encoder_layers: Transformer layers on the stride-32 tokens.
        num_heads: Attention heads.
        feedforward: Hidden width of the encoder feed-forward block.
        fuse_depth: Convolutional blocks in each fusion step.
        expansion: Expansion of those blocks.
        dropout: Dropout inside the encoder.

    Forward takes ``[C3, C4, C5]`` and returns ``[P3, P4, P5]``.
    """

    def __init__(
        self,
        in_channels: tuple[int, int, int],
        width: int = 128,
        encoder_layers: int = 1,
        num_heads: int = 4,
        feedforward: int = 512,
        fuse_depth: int = 1,
        expansion: float = 2.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(in_channels) != 3:
            raise ModelError("LumenEncoder expects exactly 3 input levels",
                             context={"in_channels": list(in_channels)})
        _check_heads(width, num_heads, "LumenEncoder")
        if width % 4 != 0:
            raise ModelError("LumenEncoder width must be divisible by 4",
                             context={"width": width})
        self.width = width
        self.laterals = nn.ModuleList(
            ConvNormAct(c, width, kernel_size=1, act=False) for c in in_channels
        )
        self.encoder = nn.ModuleList(
            _EncoderLayer(width, num_heads, feedforward, dropout)
            for _ in range(encoder_layers)
        )
        self.encoder_norm = nn.LayerNorm(width)
        self.top_down = nn.ModuleList(_FuseBlock(width, fuse_depth, expansion) for _ in range(2))
        self.downsamples = nn.ModuleList(ConvNormAct(width, width, stride=2) for _ in range(2))
        self.bottom_up = nn.ModuleList(_FuseBlock(width, fuse_depth, expansion) for _ in range(2))

    def forward(self, features: list[Tensor]) -> list[Tensor]:
        if len(features) != 3:
            raise ModelError("LumenEncoder received the wrong number of feature maps",
                             context={"got": len(features)})
        c3, c4, c5 = (lateral(f) for lateral, f in zip(self.laterals, features))

        batch, channels, height, width = c5.shape
        tokens = c5.flatten(2).transpose(1, 2)
        position = sine_position_2d(height, width, self.width, tokens).unsqueeze(0)
        for layer in self.encoder:
            tokens = layer(tokens, position)
        c5 = self.encoder_norm(tokens).transpose(1, 2).reshape(batch, channels, height, width)

        m4 = self.top_down[0](c4, F.interpolate(c5, size=c4.shape[-2:], mode="nearest"))
        p3 = self.top_down[1](c3, F.interpolate(m4, size=c3.shape[-2:], mode="nearest"))
        p4 = self.bottom_up[0](m4, self.downsamples[0](p3))
        p5 = self.bottom_up[1](c5, self.downsamples[1](p4))
        return [p3, p4, p5]


# ------------------------------------------------------------------------ head


@dataclass
class DecoderOutputs:
    """Everything :meth:`LumenHead.decode_queries` produces.

    Attributes:
        class_logits: (B, L + 1, Q, C) -- the selected proposals, then one
            entry per decoder layer.
        boxes: (B, L + 1, Q, 4) normalised ``cxcywh``.
        index: (B, Q) selected token indices.
        selection_scores: (B, N) per-token selection scores.
        queries: (B, Q, width) final-layer query features (normalised).
        denoising_logits: (B, L, D, C) for the denoising queries, when given.
        denoising_boxes: (B, L, D, 4) for the denoising queries, when given.
    """

    class_logits: Tensor
    boxes: Tensor
    index: Tensor
    selection_scores: Tensor
    queries: Tensor
    denoising_logits: Tensor | None = None
    denoising_boxes: Tensor | None = None


class _DecoderLayer(nn.Module):
    """Query self-attention and cross-attention, both position-aware."""

    def __init__(self, width: int, num_heads: int, feedforward: int, dropout: float) -> None:
        super().__init__()
        self.self_attention = Attention(width, num_heads, dropout)
        self.cross_attention = Attention(width, num_heads, dropout)
        self.feedforward = nn.Sequential(
            nn.Linear(width, feedforward), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(feedforward, width),
        )
        self.norm_self = nn.LayerNorm(width)
        self.norm_cross = nn.LayerNorm(width)
        self.norm_ff = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries: Tensor, query_pos: Tensor, memory: Tensor,
                memory_pos: Tensor, self_mask: Tensor | None = None) -> Tensor:
        normed = self.norm_self(queries)
        attended = self.self_attention(
            normed + query_pos, normed + query_pos, normed, self_mask
        )
        queries = queries + self.dropout(attended)

        normed = self.norm_cross(queries)
        attended = self.cross_attention(
            normed + query_pos, memory + memory_pos, memory
        )
        queries = queries + self.dropout(attended)
        return queries + self.dropout(self.feedforward(self.norm_ff(queries)))


@HEADS.register()
class LumenHead(nn.Module):
    """LF-DETR decoder with encoder-side query selection.

    1. The pyramid is flattened into memory tokens, each with a level
       embedding and a 2-D sine position.
    2. Every token proposes a class score and a box, regressed in logit space
       from an anchor at the token's cell (sized by its level).
    3. The ``num_queries`` best proposals seed the decoder: their boxes are
       the initial reference boxes and their (detached) features the initial
       query content.
    4. Each decoder layer attends to the memory with its reference box as a
       positional query and refines that box. Reference boxes are detached
       between layers, so every layer learns a correction, not a restart.

    Args:
        num_classes: Number of object categories.
        width: Width of the incoming pyramid and of the decoder; must be
            divisible by 8 and by ``num_heads``.
        num_queries: Proposals kept for decoding (capped by the number of
            pyramid locations, which only bites at tiny inputs). An exported
            graph fixes this count, so a dynamic-shape export must only see
            inputs with at least ``num_queries`` locations (300 needs about
            260 px; 640 px has 8400).
        num_layers: Decoder layers.
        num_heads: Attention heads.
        feedforward: Hidden width of the decoder feed-forward block.
        dropout: Dropout inside the decoder.
        anchor_scale: Side of a stride-8 anchor, as a fraction of the input;
            it doubles at each coarser level.
        denoising_queries: Contrastive denoising queries per image during
            training (positives and negatives; see
            :mod:`lofop.models.denoising`); 0 disables denoising. Inference
            and export never use them.
        denoising_box_noise: Box noise scale of the denoising queries.
        denoising_label_noise: Probability of a denoising query's class
            being replaced by a random one.
        cross_attention_levels: Pyramid levels (0 = P3, 1 = P4, 2 = P5) the
            decoder's cross-attention reads. ``None`` (the default) reads all
            of them. ``[1, 2]`` (v2.1 option) skips the stride-8 tokens --
            6,400 of the 8,400 at 640 px -- cutting cross-attention memory
            traffic about 4x; query selection still ranks every level.

    Forward takes ``[P3, P4, P5]`` and returns ``(class_logits, boxes)``:
    ``(B, L + 1, Q, C)`` logits and ``(B, L + 1, Q, 4)`` normalized
    ``cxcywh`` boxes. Index 0 is the selected encoder proposals, then one
    entry per decoder layer; training supervises all of them and inference
    reads the last.
    """

    def __init__(
        self,
        num_classes: int,
        width: int = 128,
        num_queries: int = 300,
        num_layers: int = 3,
        num_heads: int = 4,
        feedforward: int = 512,
        dropout: float = 0.0,
        anchor_scale: float = 0.05,
        denoising_queries: int = 0,
        denoising_box_noise: float = 1.0,
        denoising_label_noise: float = 0.25,
        cross_attention_levels: list[int] | tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        if cross_attention_levels is not None:
            levels = tuple(int(level) for level in cross_attention_levels)
            if not levels or len(set(levels)) != len(levels) or not set(levels) <= {0, 1, 2}:
                raise ModelError(
                    "cross_attention_levels must be distinct levels from 0, 1, 2",
                    context={"cross_attention_levels": list(cross_attention_levels)})
            cross_attention_levels = tuple(sorted(levels))
            if cross_attention_levels == (0, 1, 2):
                cross_attention_levels = None
        self.cross_attention_levels = cross_attention_levels
        if num_classes < 1:
            raise ModelError("num_classes must be >= 1", context={"num_classes": num_classes})
        if num_queries < 1:
            raise ModelError("num_queries must be >= 1", context={"num_queries": num_queries})
        if num_layers < 1:
            raise ModelError("num_layers must be >= 1", context={"num_layers": num_layers})
        _check_heads(width, num_heads, "LumenHead")
        if width % 8 != 0:
            raise ModelError("LumenHead width must be divisible by 8", context={"width": width})
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.num_layers = num_layers
        self.width = width
        self.anchor_scale = float(anchor_scale)

        self.level_embed = nn.Parameter(torch.zeros(3, width))
        self.memory_norm = nn.LayerNorm(width)
        self.proposal_proj = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width))
        self.proposal_class = nn.Linear(width, num_classes)
        self.proposal_box = _MLP(width, width, 4, depth=3)

        self.query_pos = _MLP(width, width, width, depth=2)
        self.layers = nn.ModuleList(
            _DecoderLayer(width, num_heads, feedforward, dropout) for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(width)
        self.class_heads = nn.ModuleList(nn.Linear(width, num_classes) for _ in range(num_layers))
        self.box_heads = nn.ModuleList(_MLP(width, width, 4, depth=3) for _ in range(num_layers))

        nn.init.normal_(self.level_embed, std=0.02)
        # Focal-loss convention: every class starts near 1 % probability.
        prior = -math.log((1 - 0.01) / 0.01)
        for linear in (self.proposal_class, *self.class_heads):
            nn.init.constant_(linear.bias, prior)
        for mlp in (self.proposal_box, *self.box_heads):
            nn.init.zeros_(mlp.layers[-1].weight)
            nn.init.zeros_(mlp.layers[-1].bias)
        self.denoising = (
            ContrastiveDenoising(num_classes, width, denoising_queries,
                                 denoising_box_noise, denoising_label_noise)
            if denoising_queries > 0 else None
        )

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):  # noqa: ANN001
        drop_unused_denoising_keys(self, state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    to_corners = staticmethod(SlateHead.to_corners)
    to_normalised = staticmethod(SlateHead.to_normalised)

    def _memory(self, features: list[Tensor]) -> tuple[Tensor, Tensor, Tensor]:
        """Flattened tokens, their positions, and per-token anchors (logits)."""
        if len(features) != 3:
            raise ModelError("LumenHead expects exactly 3 pyramid levels",
                             context={"features": len(features)})
        tokens, positions, anchors = [], [], []
        for level, feature in enumerate(features):
            if not torch.jit.is_tracing() and feature.shape[1] != self.width:
                raise ModelError("Pyramid width does not match head width",
                                 context={"expected": self.width, "got": int(feature.shape[1])})
            height, width = feature.shape[-2:]
            tokens.append(feature.flatten(2).transpose(1, 2))
            positions.append(
                sine_position_2d(height, width, self.width, feature)
                + self.level_embed[level].unsqueeze(0)
            )
            ys = (torch.arange(height, dtype=feature.dtype, device=feature.device) + 0.5) / height
            xs = (torch.arange(width, dtype=feature.dtype, device=feature.device) + 0.5) / width
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            side = torch.full_like(grid_x, self.anchor_scale * (2.0**level))
            anchors.append(torch.stack([grid_x, grid_y, side, side], dim=-1).reshape(-1, 4))
        memory = self.memory_norm(torch.cat(tokens, dim=1))
        position = torch.cat(positions, dim=0).unsqueeze(0)
        anchor_logits = _inverse_sigmoid(torch.cat(anchors, dim=0)).unsqueeze(0)
        return memory, position, anchor_logits

    def _cross_memory(self, features: list[Tensor]) -> tuple[Tensor, Tensor]:
        """Tokens and positions of the ``cross_attention_levels`` only.

        Built level by level (not sliced out of the full memory), so an
        exported graph keeps symbolic token counts. ``memory_norm`` is
        per-token, so these tokens equal the matching full-memory ones.
        """
        tokens, positions = [], []
        for level in self.cross_attention_levels:
            feature = features[level]
            height, width = feature.shape[-2:]
            tokens.append(feature.flatten(2).transpose(1, 2))
            positions.append(
                sine_position_2d(height, width, self.width, feature)
                + self.level_embed[level].unsqueeze(0)
            )
        return (self.memory_norm(torch.cat(tokens, dim=1)),
                torch.cat(positions, dim=0).unsqueeze(0))

    def forward(self, features: list[Tensor]) -> tuple[Tensor, Tensor]:
        class_logits, boxes, _, _ = self.decode(features)
        return class_logits, boxes

    def decode(
        self, features: list[Tensor], select: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """:meth:`forward` plus the query selection it made.

        Args:
            features: The pyramid ``[P3, P4, P5]``.
            select: Optional ``(B, Q)`` token indices to decode instead of the
                top-scoring proposals. Export verification uses it to replay
                the exact selection an ONNX runtime made: near-tied proposals
                may rank differently across backends, and this separates that
                (harmless) reordering from real numerical divergence.

        Returns:
            ``(class_logits, boxes, index, selection_scores)``: the
            :meth:`forward` outputs, the ``(B, Q)`` selected token indices and
            the ``(B, N)`` per-token selection scores they were ranked by.
        """
        out = self.decode_queries(features, select)
        return out.class_logits, out.boxes, out.index, out.selection_scores

    def forward_with_denoising(
        self, features: list[Tensor], denoising: DenoisingQueries
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Training forward with denoising queries: ``(logits, boxes, dn_logits, dn_boxes)``."""
        out = self.decode_queries(features, denoising=denoising)
        return out.class_logits, out.boxes, out.denoising_logits, out.denoising_boxes

    def decode_queries(
        self, features: list[Tensor], select: Tensor | None = None,
        denoising: DenoisingQueries | None = None,
    ) -> DecoderOutputs:
        """:meth:`decode` plus the final queries' features and any denoising outputs.

        Task heads read per-query predictions (mask coefficients) from
        ``queries``. With ``denoising``, its queries run through the decoder
        in front of the selected ones, under its attention mask, and their
        per-layer outputs come back separately.
        """
        memory, memory_pos, anchor_logits = self._memory(features)
        width = self.width

        proposals = self.proposal_proj(memory)
        proposal_logits = self.proposal_class(proposals)
        proposal_boxes = anchor_logits + self.proposal_box(proposals)
        selection_scores = proposal_logits.max(dim=-1).values

        if select is None:
            # Fixed when traced for export: an exported graph keeps num_queries
            # slots (or every location, for inputs too small to have that many).
            count = min(self.num_queries, sum(int(f.shape[-2] * f.shape[-1]) for f in features))
            _, index = selection_scores.topk(count, dim=1)
        else:
            index = select.to(device=memory.device, dtype=torch.long)
        selected_logits = proposal_logits.gather(
            1, index.unsqueeze(-1).expand(-1, -1, self.num_classes))
        selected_boxes = proposal_boxes.gather(1, index.unsqueeze(-1).expand(-1, -1, 4))
        queries = proposals.gather(1, index.unsqueeze(-1).expand(-1, -1, width)).detach()

        class_outputs = [selected_logits]
        box_outputs = [selected_boxes.sigmoid()]
        reference = selected_boxes.detach()
        if getattr(self, "cross_attention_levels", None) is not None:
            memory, memory_pos = self._cross_memory(features)
        count, mask = 0, None
        if denoising is not None:
            count, mask = denoising.count, denoising.attention_mask(int(queries.shape[1]))
            queries = torch.cat([denoising.content, queries], dim=1)
            reference = torch.cat([denoising.reference, reference], dim=1)
        dn_classes, dn_boxes = [], []
        normed = queries
        for layer, class_head, box_head in zip(self.layers, self.class_heads, self.box_heads):
            reference_box = reference.sigmoid()
            query_pos = self.query_pos(box_sine_embedding(reference_box, self.width))
            queries = layer(queries, query_pos, memory, memory_pos, mask)
            normed = self.output_norm(queries)
            refined = reference + box_head(normed)
            logits, boxes = class_head(normed), refined.sigmoid()
            class_outputs.append(logits[:, count:])
            box_outputs.append(boxes[:, count:])
            if count:
                dn_classes.append(logits[:, :count])
                dn_boxes.append(boxes[:, :count])
            reference = refined.detach()
        return DecoderOutputs(
            class_logits=torch.stack(class_outputs, dim=1),
            boxes=torch.stack(box_outputs, dim=1),
            index=index,
            selection_scores=selection_scores,
            queries=normed[:, count:],
            denoising_logits=torch.stack(dn_classes, dim=1) if count else None,
            denoising_boxes=torch.stack(dn_boxes, dim=1) if count else None,
        )


# ----------------------------------------------------------------------- model


@MODELS.register()
class LFDETR(LofopQuery):
    """LF-DETR: an NMS-free transformer detector (LumenNet + LumenEncoder + LumenHead).

    Takes the same arguments as :class:`~lofop.models.LofopQuery`; the head
    must be a :class:`LumenHead`. Training, prediction and export follow the
    query family: one-to-one matched set-prediction losses on every decoder
    layer (and on the selected encoder proposals), threshold-and-sort
    inference with no suppression, and an ONNX graph whose outputs a runtime
    only has to threshold.
    """

    _HEAD_TYPES = (LumenHead,)
