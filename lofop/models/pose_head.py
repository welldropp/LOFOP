"""VertexHead: dense keypoint (pose) branch.

LOFOP's original pose design follows the same anchor-free philosophy as
ApexHead: every pyramid location regresses, for each keypoint, an (x, y)
offset from the location center in stride units plus a visibility logit. A
detection's skeleton is read off at its winning location -- no heatmaps, no
second-stage crop, so pose costs one extra tower. Used by
:class:`~lofop.models.LofopPose` (``lofop-pos``, ``lofop-s-pose``, ``lofop-ex-pose``).

``one_to_one=True`` adds a second keypoint tower for the one-to-one branch of
an NMS-free :class:`~lofop.models.ApexHead` (consistent dual assignment): it
trains on the one-location-per-object assignment, and a model decoding
NMS-free (``nms_mode="one_to_one"``) reads each kept location's skeleton from it.
"""

from __future__ import annotations

from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.head import BRANCHES, make_tower
from lofop.registries import HEADS


@HEADS.register()
class VertexHead(nn.Module):
    """Per-location keypoint offsets and visibilities over a pyramid.

    Args:
        width: Channel width of the incoming pyramid maps.
        num_keypoints: Keypoints per instance (COCO person = 17).
        num_convs: Depth of the shared keypoint tower.
        one_to_one: Add the one-to-one keypoint tower for an NMS-free
            detector. ``False`` (the default here) keeps the layout of
            checkpoints saved before pose had this branch.

    Forward takes ``[P3, P4, P5]`` and returns two lists (one entry per
    level): offsets (B, 2*K, H, W) in stride units, interleaved
    ``(dx1, dy1, dx2, dy2, ...)``, and visibility logits (B, K, H, W).
    ``branch`` picks the tower: ``"one_to_many"`` or ``"one_to_one"``.
    """

    def __init__(self, width: int = 96, num_keypoints: int = 17, num_convs: int = 2,
                 one_to_one: bool = False) -> None:
        super().__init__()
        if num_keypoints < 1:
            raise ModelError(
                "num_keypoints must be >= 1", context={"num_keypoints": num_keypoints}
            )
        self.num_keypoints = num_keypoints
        self.one_to_one = bool(one_to_one)
        self.tower = make_tower(width, width, num_convs)
        self.offset_pred = nn.Conv2d(width, 2 * num_keypoints, 3, padding=1)
        self.visibility_pred = nn.Conv2d(width, num_keypoints, 3, padding=1)
        if self.one_to_one:
            self.o2o_tower = make_tower(width, width, num_convs)
            self.o2o_offset_pred = nn.Conv2d(width, 2 * num_keypoints, 3, padding=1)
            self.o2o_visibility_pred = nn.Conv2d(width, num_keypoints, 3, padding=1)

    def branch_modules(self, branch: str) -> tuple[nn.Module, nn.Module, nn.Module]:
        """``branch``'s ``(tower, offset_pred, visibility_pred)``."""
        if branch not in BRANCHES:
            raise ModelError("Unknown keypoint branch",
                             context={"got": branch, "known": list(BRANCHES)})
        if branch == "one_to_many":
            return self.tower, self.offset_pred, self.visibility_pred
        if not self.one_to_one:
            raise ModelError("This VertexHead has no one-to-one keypoint tower; "
                             "build it with one_to_one=True")
        return self.o2o_tower, self.o2o_offset_pred, self.o2o_visibility_pred

    def forward(self, features: list[Tensor],
                branch: str = "one_to_many") -> tuple[list[Tensor], list[Tensor]]:
        tower, offset_pred, visibility_pred = self.branch_modules(branch)
        offsets, visibilities = [], []
        for level in features:
            feat = tower(level)
            offsets.append(offset_pred(feat))
            visibilities.append(visibility_pred(feat))
        return offsets, visibilities
