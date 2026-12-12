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

Design rationale: docs/lofop-detect.md section 2.3.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.registries import HEADS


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


class HeadOutputs(tuple):
    """``(cls_out, box_out, quality_out)``, each a list with one map per level.

    Unpacks like the plain 3-tuple older code expects. Heads with a
    distribution regression (``reg_max > 0``) also set ``box_logits``: one
    (B, 4 * (reg_max + 1), H, W) map per level, for the Distribution Focal
    Loss; otherwise it is ``None``.
    """

    box_logits: list[Tensor] | None

    def __new__(
        cls,
        cls_out: list[Tensor],
        box_out: list[Tensor],
        quality_out: list[Tensor],
        box_logits: list[Tensor] | None = None,
    ) -> HeadOutputs:
        outputs = super().__new__(cls, (cls_out, box_out, quality_out))
        outputs.box_logits = box_logits
        return outputs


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

    Forward takes ``[P3, P4, P5]`` and returns :class:`HeadOutputs`: class
    logits (B, C, H, W), box distances (B, 4, H, W) in pixels, and quality
    logits (B, 1, H, W) per level, plus distribution logits when
    ``reg_max > 0``.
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
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ModelError("num_classes must be >= 1", context={"num_classes": num_classes})
        if reg_max < 0:
            raise ModelError("reg_max must be >= 0", context={"reg_max": reg_max})
        self.num_classes = num_classes
        self.strides = tuple(strides)
        self.reg_max = reg_max
        cls_width = cls_width or width
        reg_width = reg_width or width
        self.cls_tower = _tower(width, cls_width, num_convs)
        self.reg_tower = _tower(width, reg_width, num_convs)
        cls_in = cls_width if num_convs else width
        reg_in = reg_width if num_convs else width
        self.cls_pred = nn.Conv2d(cls_in, num_classes, 3, padding=1)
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
        # Focal-loss convention: bias classification logits so initial
        # foreground probability is ~1%, keeping early loss finite and stable.
        nn.init.constant_(self.cls_pred.bias, -4.595)
        # Quality is supervised toward 0 on the (dominant) background, so
        # start it low too; -2.0 (sigmoid ~0.12) balances easy background
        # against positives whose IoU targets sit well above zero.
        nn.init.constant_(self.quality_pred.bias, -2.0)

    def forward(self, features: list[Tensor]) -> HeadOutputs:
        if len(features) != len(self.strides):
            raise ModelError(
                "Feature count does not match configured strides",
                context={"features": len(features), "strides": list(self.strides)},
            )
        cls_out, box_out, quality_out, logits_out = [], [], [], []
        for level, feature in enumerate(features):
            cls_feat = self.cls_tower(feature)
            reg_feat = self.reg_tower(feature)
            cls_out.append(self.cls_pred(cls_feat))
            raw = self.box_pred(reg_feat)
            if self.reg_max:
                logits_out.append(raw)
                distances = self.expected_distance(raw)
            else:
                distances = F.softplus(raw) * self.scales[level]
            box_out.append(distances * self.strides[level])
            quality_out.append(self.quality_pred(reg_feat))
        return HeadOutputs(cls_out, box_out, quality_out, logits_out if self.reg_max else None)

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
