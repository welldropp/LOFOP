"""StencilHead: prototype-based instance segmentation branch.

LOFOP's mask branch follows the prototype idea of YOLACT: a small tower on the finest
pyramid level (P3) produces a shared bank of prototype masks at stride 4, and a per-location
coefficient tower on every pyramid level predicts how to linearly combine
them. A detection's mask is ``sigmoid(coefficients . prototypes)`` cropped to
its box -- one prototype bank per image, so mask cost grows with detections,
not with locations. Used by :class:`~lofop.models.LofopSegment`
(``lofop-*-seg`` variants) and, with ``dense_coefficients=False`` (prototypes
only; the decoder's queries predict the coefficients), by
:class:`~lofop.models.LofopDETRSegment` (``lf-detr-*-seg``).

v2.1 options (off by default; existing checkpoints load unchanged):
``norm="bn"`` uses batch-norm towers that ``fuse()`` folds away (per-level
batch-norm on the coefficient tower, which runs on every level);
``light=True`` makes the coefficient tower depthwise-separable; and
``one_to_one=True`` adds a second coefficient tower for the one-to-one branch
of an NMS-free :class:`~lofop.models.ApexHead`, so a ``lofop-seg`` decoding
NMS-free (``nms_mode="one_to_one"``) reads each kept location's mask
coefficients from a tower trained on the same one-location-per-object
assignment.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.blocks import ConvNormAct, run_tower
from lofop.models.head import HEAD_NORMS, make_tower
from lofop.registries import HEADS

#: Coefficient branches: the dense (one-to-many) tower and the optional one-to-one tower.
COEFFICIENT_BRANCHES = ("one_to_many", "one_to_one")


def _group_count(width: int) -> int:
    for groups in (32, 16, 8, 4, 2):
        if width % groups == 0:
            return groups
    return 1


def _conv_block(in_channels: int, out_channels: int) -> list[nn.Module]:
    return [
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(_group_count(out_channels), out_channels),
        nn.SiLU(inplace=True),
    ]


@HEADS.register()
class StencilHead(nn.Module):
    """Prototype + coefficient branch over a feature pyramid.

    Args:
        width: Channel width of the incoming pyramid maps.
        num_prototypes: Size of the shared prototype bank.
        num_convs: Depth of the prototype and coefficient towers.
        dense_coefficients: Build the per-location coefficient tower. A
            query model sets this to ``False``: its queries predict their own
            coefficients, and an unused tower would only cost parameters.
        norm: ``"gn"`` (default, v2) or ``"bn"`` (v2.1, folded by ``fuse()``).
        light: Depthwise-separable coefficient tower(s) (v2.1).
        one_to_one: Add the one-to-one coefficient tower for an NMS-free
            detector (v2.1).
        levels: Pyramid levels the coefficient towers run on.

    Forward takes ``[P3, P4, P5]`` and returns ``(prototypes, coefficients)``:
    prototypes (B, K, 2*H3, 2*W3) at stride 4, and one (B, K, H, W)
    coefficient map per level (tanh, so combinations can subtract prototypes;
    an empty list without ``dense_coefficients``).
    """

    def __init__(self, width: int = 96, num_prototypes: int = 16, num_convs: int = 2,
                 dense_coefficients: bool = True, norm: str = "gn", light: bool = False,
                 one_to_one: bool = False, levels: int = 3) -> None:
        super().__init__()
        if num_prototypes < 1:
            raise ModelError(
                "num_prototypes must be >= 1", context={"num_prototypes": num_prototypes}
            )
        if norm not in HEAD_NORMS:
            raise ModelError("Unknown head norm", context={"got": norm, "known": list(HEAD_NORMS)})
        if one_to_one and not dense_coefficients:
            raise ModelError("one_to_one needs dense_coefficients=True")
        self.num_prototypes = num_prototypes
        self.norm = norm
        proto_layers: list[nn.Module] = []
        for _ in range(num_convs):
            proto_layers += ([ConvNormAct(width, width)] if norm == "bn"
                             else _conv_block(width, width))
        self.proto_tower = nn.Sequential(*proto_layers)
        self.proto_pred = nn.Conv2d(width, num_prototypes, 1)
        self.dense_coefficients = bool(dense_coefficients)
        self.one_to_one = bool(one_to_one)
        if not self.dense_coefficients:
            return
        if norm == "gn" and not light:
            coeff_layers: list[nn.Module] = []
            for _ in range(num_convs):
                coeff_layers += _conv_block(width, width)
            self.coeff_tower = nn.Sequential(*coeff_layers)
        else:
            self.coeff_tower = make_tower(width, width, num_convs, norm=norm, light=light,
                                          levels=levels)
        self.coeff_pred = nn.Conv2d(width, num_prototypes, 3, padding=1)
        if self.one_to_one:
            self.o2o_coeff_tower = make_tower(width, width, num_convs, norm=norm, light=light,
                                              levels=levels)
            self.o2o_coeff_pred = nn.Conv2d(width, num_prototypes, 3, padding=1)

    def prototypes(self, features: list[Tensor]) -> Tensor:
        """The (B, K, 2*H3, 2*W3) prototype bank, from the finest level."""
        proto = self.proto_tower(features[0])
        proto = F.interpolate(proto, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.proto_pred(proto)

    def coefficients(self, features: list[Tensor], branch: str = "one_to_many") -> list[Tensor]:
        """One (B, K, H, W) tanh coefficient map per level from ``branch``'s tower."""
        if branch not in COEFFICIENT_BRANCHES:
            raise ModelError("Unknown coefficient branch",
                             context={"got": branch, "known": list(COEFFICIENT_BRANCHES)})
        if branch == "one_to_one":
            if not self.one_to_one:
                raise ModelError("This StencilHead has no one-to-one coefficient tower; "
                                 "build it with one_to_one=True")
            tower, pred = self.o2o_coeff_tower, self.o2o_coeff_pred
        else:
            tower, pred = self.coeff_tower, self.coeff_pred
        return [torch.tanh(pred(run_tower(tower, feature, level)))
                for level, feature in enumerate(features)]

    def forward(self, features: list[Tensor],
                branch: str = "one_to_many") -> tuple[Tensor, list[Tensor]]:
        prototypes = self.prototypes(features)
        if not self.dense_coefficients:
            return prototypes, []
        return prototypes, self.coefficients(features, branch)
