"""ApexHead: anchor-free, quality-aware dense detection head.

Decoupled classification and regression towers run on every pyramid level.
Per location the head predicts class logits, ltrb distances to the box edges,
and a quality logit supervised with the IoU of the predicted box. Inference
scores are the geometric mean of classification and quality probabilities.

Distances come in one of two forms:

* ``reg_max == 0`` (v1): one softplus value per side, scaled by a learnable
  per-level scale and the stride.
* ``reg_max > 0`` (v2): a discrete distribution over ``0..reg_max`` stride
  units per side; the distance is its expectation. The logits are returned
  too, for the Distribution Focal Loss.

With ``nms_free=True`` the head carries a second, *one-to-one* branch of the
same shape beside its own (*one-to-many*) towers -- consistent dual
assignment. In training both run: the one-to-many branch learns from several
positives per object (rich gradients for the shared backbone and neck), the
one-to-one branch from exactly one, so it learns to fire once per object. At
inference the model runs one of them (:class:`~lofop.models.LofopDetect`'s
``nms_mode``): the one-to-many branch with Non-Maximum Suppression, or the
one-to-one branch, whose top-scoring locations are the detections without it.

v2.1 options (all off by default, so existing configs and checkpoints are
unchanged): ``norm="bn"`` builds the towers from
:class:`~lofop.models.blocks.LevelTower` -- shared convolutions with one
batch-norm per pyramid level, which ``fuse()`` folds into plain convolutions,
unlike group-norm; ``light_cls=True`` makes the classification tower
depthwise-separable with a 1x1 classifier; ``o2o_grad_scale`` lets a fraction
of the one-to-one branch's gradient reach the shared features.

Design rationale: docs/lofop-detect.md sections 2.3 and 2.7.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.blocks import LevelTower, run_tower
from lofop.registries import HEADS

#: The prediction branches of an :class:`ApexHead`.
BRANCHES = ("one_to_many", "one_to_one")

#: Tower normalizations: group-norm (the v2 default) or per-level batch-norm (v2.1).
HEAD_NORMS = ("gn", "bn")


def _group_count(width: int) -> int:
    for groups in (32, 16, 8, 4, 2):
        if width % groups == 0:
            return groups
    return 1


def _tower(in_width: int, width: int, num_convs: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for index in range(num_convs):
        layers += [
            nn.Conv2d(in_width if index == 0 else width, width, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(width), width),
            nn.SiLU(inplace=True),
        ]
    return nn.Sequential(*layers)


def _light_gn_tower(in_width: int, width: int, num_convs: int) -> nn.Sequential:
    """Depthwise-separable group-norm tower (``light_cls`` without ``norm="bn"``)."""
    layers: list[nn.Module] = []
    channels = in_width
    for _ in range(num_convs):
        layers += [
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(_group_count(channels), channels), nn.SiLU(inplace=True),
            nn.Conv2d(channels, width, 1, bias=False),
            nn.GroupNorm(_group_count(width), width), nn.SiLU(inplace=True),
        ]
        channels = width
    return nn.Sequential(*layers)


def make_tower(in_width: int, width: int, num_convs: int, *, norm: str = "gn",
               light: bool = False, levels: int = 3) -> nn.Module:
    """A head tower: group-norm ``nn.Sequential`` or per-level batch-norm :class:`LevelTower`.

    ``light`` makes it depthwise-separable. ``norm="gn", light=False`` is the
    original v2 tower, layer for layer (so its checkpoints load unchanged).
    """
    if norm not in HEAD_NORMS:
        raise ModelError("Unknown head norm", context={"got": norm, "known": list(HEAD_NORMS)})
    if norm == "bn":
        return LevelTower(in_width, width, num_convs, levels, light=light)
    return _light_gn_tower(in_width, width, num_convs) if light else _tower(
        in_width, width, num_convs)


def _init_prediction_biases(cls_pred: nn.Conv2d, quality_pred: nn.Conv2d) -> None:
    # Focal-loss convention: bias classification logits so initial
    # foreground probability is ~1%, keeping early loss finite and stable.
    nn.init.constant_(cls_pred.bias, -4.595)
    # Quality is supervised toward 0 on the (dominant) background, so
    # start it low too; -2.0 (sigmoid ~0.12) balances easy background
    # against positives whose IoU targets sit well above zero.
    nn.init.constant_(quality_pred.bias, -2.0)


class HeadOutputs(tuple):
    """``(cls_out, box_out, quality_out)``, each a list with one map per level.

    Unpacks like the plain 3-tuple older code expects. Heads with a
    distribution regression (``reg_max > 0``) also set ``box_logits``: one
    (B, 4 * (reg_max + 1), H, W) map per level, for the Distribution Focal
    Loss; otherwise it is ``None``. An NMS-free head in training mode also
    sets ``one_to_one``: the one-to-one branch's own :class:`HeadOutputs`;
    otherwise it is ``None``.
    """

    box_logits: list[Tensor] | None
    one_to_one: HeadOutputs | None

    def __new__(
        cls,
        cls_out: list[Tensor],
        box_out: list[Tensor],
        quality_out: list[Tensor],
        box_logits: list[Tensor] | None = None,
        one_to_one: HeadOutputs | None = None,
    ) -> HeadOutputs:
        outputs = super().__new__(cls, (cls_out, box_out, quality_out))
        outputs.box_logits = box_logits
        outputs.one_to_one = one_to_one
        return outputs


class OneToOneBranch(nn.Module):
    """The one-to-one branch of an NMS-free :class:`ApexHead`.

    Its own classification and regression towers and output convolutions,
    shaped exactly like the head's one-to-many ones, so the two branches
    read the same features and differ only in how they were supervised.
    """

    def __init__(
        self,
        num_classes: int,
        width: int,
        cls_width: int,
        reg_width: int,
        num_convs: int,
        reg_max: int,
        levels: int,
        norm: str = "gn",
        light_cls: bool = False,
    ) -> None:
        super().__init__()
        self.cls_tower = make_tower(width, cls_width, num_convs, norm=norm, light=light_cls,
                                    levels=levels)
        self.reg_tower = make_tower(width, reg_width, num_convs, norm=norm, levels=levels)
        cls_in = cls_width if num_convs else width
        reg_in = reg_width if num_convs else width
        self.cls_pred = (nn.Conv2d(cls_in, num_classes, 1) if light_cls
                         else nn.Conv2d(cls_in, num_classes, 3, padding=1))
        self.box_pred = nn.Conv2d(reg_in, 4 * (reg_max + 1) if reg_max else 4, 3, padding=1)
        self.quality_pred = nn.Conv2d(reg_in, 1, 3, padding=1)
        if reg_max:
            self.register_parameter("scales", None)
        else:
            self.scales = nn.Parameter(torch.ones(levels))
        _init_prediction_biases(self.cls_pred, self.quality_pred)


@HEADS.register()
class ApexHead(nn.Module):
    """Dense prediction head over a feature pyramid.

    Args:
        num_classes: Number of object categories.
        width: Channel width of the incoming pyramid maps.
        strides: Stride of each pyramid level, fine to coarse.
        num_convs: Depth of the classification/regression towers.
        reg_max: 0 for direct distance regression (v1); otherwise the number
            of distribution bins minus one per box side (v2 uses 16), so each
            side covers ``0..reg_max`` strides.
        cls_width: Width of the classification tower (default ``width``).
        reg_width: Width of the regression tower (default ``width``).
        nms_free: Add the one-to-one branch (consistent dual assignment):
            trained beside the one-to-many towers on one location per
            object, so a model can decode it alone with no NMS. The
            ``lofop-n/s/m/ex`` and ``lofop-mb-n/s`` configs turn it on, as
            do their segmentation and pose variants; ``False`` (the default
            here) keeps the single-branch head that the ``-v1`` configs --
            and checkpoints saved before a model had the branch -- use.
        norm: ``"gn"`` (default): group-norm towers, as in v2. ``"bn"``
            (v2.1): shared convolutions with one batch-norm per level
            (:class:`~lofop.models.blocks.LevelTower`), folded away by
            ``fuse()`` so the deployed head is plain convolutions.
        light_cls: Depthwise-separable classification tower and a 1x1
            classifier (v2.1). The regression tower stays dense.
        o2o_grad_scale: Fraction of the one-to-one branch's gradient that
            reaches the shared backbone and neck in training. ``0.0`` (the
            default) detaches its input features entirely, as in v2. The
            forward values are the same either way.

    Forward takes ``[P3, P4, P5]`` and returns :class:`HeadOutputs`: class
    logits (B, C, H, W), box distances (B, 4, H, W) in pixels, and quality
    logits (B, 1, H, W) per level, plus distribution logits when
    ``reg_max > 0``. Which branch produces them: see :meth:`forward`.
    """

    def __init__(
        self,
        num_classes: int,
        width: int = 96,
        strides: tuple[int, ...] = (8, 16, 32),
        num_convs: int = 2,
        reg_max: int = 0,
        cls_width: int | None = None,
        reg_width: int | None = None,
        nms_free: bool = False,
        norm: str = "gn",
        light_cls: bool = False,
        o2o_grad_scale: float = 0.0,
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ModelError("num_classes must be >= 1", context={"num_classes": num_classes})
        if reg_max < 0:
            raise ModelError("reg_max must be >= 0", context={"reg_max": reg_max})
        if not 0.0 <= o2o_grad_scale <= 1.0:
            raise ModelError("o2o_grad_scale must be in [0, 1]",
                             context={"o2o_grad_scale": o2o_grad_scale})
        self.num_classes = num_classes
        self.strides = tuple(strides)
        self.reg_max = reg_max
        self.nms_free = bool(nms_free)
        self.norm = norm
        self.light_cls = bool(light_cls)
        self.o2o_grad_scale = float(o2o_grad_scale)
        cls_width = cls_width or width
        reg_width = reg_width or width
        levels = len(self.strides)
        self.cls_tower = make_tower(width, cls_width, num_convs, norm=norm, light=light_cls,
                                    levels=levels)
        self.reg_tower = make_tower(width, reg_width, num_convs, norm=norm, levels=levels)
        cls_in = cls_width if num_convs else width
        reg_in = reg_width if num_convs else width
        self.cls_pred = (nn.Conv2d(cls_in, num_classes, 1) if light_cls
                         else nn.Conv2d(cls_in, num_classes, 3, padding=1))
        self.box_pred = nn.Conv2d(reg_in, 4 * (reg_max + 1) if reg_max else 4, 3, padding=1)
        self.quality_pred = nn.Conv2d(reg_in, 1, 3, padding=1)
        if reg_max:
            # Bin centres 0..reg_max in stride units; the distance is the
            # expectation of the per-side softmax over them.
            self.register_buffer(
                "bins", torch.arange(reg_max + 1, dtype=torch.float32), persistent=False
            )
            self.register_parameter("scales", None)
        else:
            self.scales = nn.Parameter(torch.ones(len(self.strides)))
        _init_prediction_biases(self.cls_pred, self.quality_pred)
        if self.nms_free:
            self.one_to_one = OneToOneBranch(
                num_classes, width, cls_width, reg_width, num_convs, reg_max,
                len(self.strides), norm=norm, light_cls=light_cls,
            )

    def forward(self, features: list[Tensor], branch: str | None = None) -> HeadOutputs:
        """Predict on ``[P3, P4, P5]``.

        Args:
            features: One map per pyramid level, fine to coarse.
            branch: ``"one_to_many"`` or ``"one_to_one"`` runs that branch
                alone; ``"both"`` (NMS-free heads) runs both -- the
                one-to-many outputs, with the one-to-one outputs as their
                ``one_to_one`` attribute, as training needs them. ``None``
                (the default) picks by mode: ``"both"`` for an NMS-free head
                in training, its one-to-one branch alone in eval mode. A
                head without the one-to-one branch always runs its one
                branch.
        """
        if len(features) != len(self.strides):
            raise ModelError(
                "Feature count does not match configured strides",
                context={"features": len(features), "strides": list(self.strides)},
            )
        if branch is None:
            branch = (("both" if self.training else "one_to_one") if self.nms_free
                      else "one_to_many")
        if branch == "both" and self.nms_free:
            outputs = self._run(features, self)
            # By default the one-to-one branch learns on detached features: the
            # one-to-many branch's dense supervision alone shapes the shared
            # backbone and neck, and the one-to-one branch learns to pick one
            # location per object from them. o2o_grad_scale > 0 lets that
            # fraction of its gradient through (same forward values).
            outputs.one_to_one = self._run(
                [self._o2o_input(f) for f in features], self.one_to_one)
            return outputs
        if branch not in BRANCHES and branch != "both":
            raise ModelError("Unknown head branch",
                             context={"got": branch, "known": [*BRANCHES, "both"]})
        if branch in ("one_to_one", "both") and not self.nms_free:
            raise ModelError(
                "This head has no one-to-one branch; build it with nms_free=True",
                context={"branch": branch},
            )
        return self._run(features, self.one_to_one if branch == "one_to_one" else self)

    def _o2o_input(self, feature: Tensor) -> Tensor:
        """``feature`` for the one-to-one branch: detached, or gradient-scaled."""
        scale = self.o2o_grad_scale
        if scale <= 0.0:
            return feature.detach()
        if scale >= 1.0:
            return feature
        return feature * scale + feature.detach() * (1.0 - scale)

    def _run(self, features: list[Tensor], part: nn.Module) -> HeadOutputs:
        """One branch's outputs; ``part`` is this head or its one-to-one branch."""
        cls_out, box_out, quality_out, logits_out = [], [], [], []
        for level, feature in enumerate(features):
            cls_feat = run_tower(part.cls_tower, feature, level)
            reg_feat = run_tower(part.reg_tower, feature, level)
            cls_out.append(part.cls_pred(cls_feat))
            raw = part.box_pred(reg_feat)
            if self.reg_max:
                logits_out.append(raw)
                distances = self.expected_distance(raw)
            else:
                distances = F.softplus(raw) * part.scales[level]
            box_out.append(distances * self.strides[level])
            quality_out.append(part.quality_pred(reg_feat))
        return HeadOutputs(cls_out, box_out, quality_out, logits_out if self.reg_max else None)

    def branch_parameters(self, branch: str) -> Iterator[nn.Parameter]:
        """The parameters only ``branch`` uses.

        ``"one_to_many"`` is the head's own towers and output convolutions,
        ``"one_to_one"`` the :class:`OneToOneBranch` (none without it). A
        model deploys the branch it decodes, so its inference-time parameter
        count leaves the other one's out.
        """
        if branch not in BRANCHES:
            raise ModelError("Unknown head branch", context={"got": branch, "known": BRANCHES})
        if branch == "one_to_one":
            if self.nms_free:
                yield from self.one_to_one.parameters()
            return
        for module in (self.cls_tower, self.reg_tower, self.cls_pred, self.box_pred,
                       self.quality_pred):
            yield from module.parameters()
        if self.scales is not None:
            yield self.scales

    def expected_distance(self, logits: Tensor) -> Tensor:
        """(B, 4 * (reg_max + 1), H, W) logits -> (B, 4, H, W) distances in strides.

        Softmax over each side's bins, then the expectation over bin centres.
        Pure reshape/softmax/multiply-sum, so it exports to any ONNX runtime.
        """
        probs = logits.unflatten(1, (4, self.reg_max + 1)).softmax(dim=2)
        return (probs * self.bins.reshape(1, 1, -1, 1, 1)).sum(dim=2)

    def level_points(self, features: list[Tensor]) -> tuple[Tensor, Tensor]:
        """Location centers and per-location strides for these feature maps.

        Returns:
            ``(points, strides)``: (N, 2) pixel coordinates of every location
            across all levels (fine to coarse), and (N,) matching strides.
        """
        all_points, all_strides = [], []
        for stride, feature in zip(self.strides, features):
            height, width = feature.shape[-2:]
            device = feature.device
            ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * stride
            xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * stride
            grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
            points = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)
            all_points.append(points)
            all_strides.append(torch.full((points.shape[0],), float(stride), device=device))
        return torch.cat(all_points), torch.cat(all_strides)

    @staticmethod
    def decode_boxes(points: Tensor, distances: Tensor) -> Tensor:
        """Convert ltrb distances at ``points`` into xyxy boxes.

        Args:
            points: (N, 2) location centers.
            distances: (N, 4) left/top/right/bottom distances in pixels.
        """
        x, y = points[:, 0], points[:, 1]
        return torch.stack(
            [x - distances[:, 0], y - distances[:, 1],
             x + distances[:, 2], y + distances[:, 3]],
            dim=1,
        )
