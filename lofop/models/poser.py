"""LofopPose: keypoint (pose) estimation on top of LOFOP-Detect.

Extends :class:`LofopDetect` with a :class:`~lofop.models.pose_head.VertexHead`
branch. Detection is inherited unchanged; each positive location additionally
regresses its instance's keypoints as stride-relative offsets, and inference
reads the skeleton off the winning location of every detection -- no
heatmaps, no second stage. Variants: ``lofop-pos``, ``lofop-s-pose``,
``lofop-ex-pose``.

These variants can also run NMS-free: their :class:`~lofop.models.ApexHead`
has a one-to-one branch, and the VertexHead a matching one-to-one keypoint
tower, trained on the same one-location-per-object assignment.
``nms_mode="one_to_one"`` runs those two alone, with no NMS. The ``-v1`` pose
configs keep the single branch.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.detector import LofopDetect, flatten_levels
from lofop.models.head import ApexHead
from lofop.models.losses import connected_zero
from lofop.models.pose_head import VertexHead
from lofop.registries import MODELS


@MODELS.register()
class LofopPose(LofopDetect):
    """Anchor-free pose estimation model.

    Args:
        keypoint_head: A :class:`VertexHead`.
        keypoint_weight: Weight of the keypoint loss term.

    Remaining arguments as :class:`LofopDetect`. Training targets may carry
    ``"keypoints"`` -- (M, K, 3) per-instance ``(x, y, visibility)`` rows in
    input pixels, aligned with ``"boxes"`` (COCO visibility: 0 unlabeled,
    1 labeled-occluded, 2 visible). Offsets are supervised where visibility
    is > 0; the visibility logit is supervised as "labeled". Images without
    keypoints contribute detection losses only. ``predict`` adds
    ``"keypoints"``: a (K_det, K, 3) tensor per image of ``(x, y,
    visibility probability)`` in input pixels.
    """

    def __init__(
        self,
        backbone: nn.Module,
        neck: nn.Module,
        head: ApexHead,
        keypoint_head: VertexHead,
        keypoint_weight: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(backbone, neck, head, **kwargs)
        if not isinstance(keypoint_head, VertexHead):
            got = type(keypoint_head).__name__
            raise ModelError("LofopPose requires a VertexHead", context={"got": got})
        if head.nms_free and not keypoint_head.one_to_one:
            raise ModelError(
                "An NMS-free LofopPose needs a VertexHead with a one-to-one keypoint tower "
                "(keypoint_head: one_to_one: true); without it, use nms_free: false",
            )
        self.keypoint_head = keypoint_head
        self.keypoint_weight = keypoint_weight

    def inference_parameters(self) -> list[nn.Parameter]:
        """As :meth:`LofopDetect.inference_parameters`, also leaving out the
        keypoint tower of the branch that is not decoded."""
        used = super().inference_parameters()
        if not self.keypoint_head.one_to_one:
            return used
        unused = "one_to_many" if self.nms_free else "one_to_one"
        skip = {id(p) for module in self.keypoint_head.branch_modules(unused)
                for p in module.parameters()}
        return [p for p in used if id(p) not in skip]

    def compute_losses(self, images: Tensor, targets: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        features = self._features(images)
        outputs = self._training_outputs(features)
        losses, aux = self._detection_losses(outputs, images, targets)
        points, strides = self.head.level_points(outputs[0])
        losses["kpt"] = self.keypoint_weight * self._keypoint_loss(
            self.keypoint_head(features), points, strides, images, targets, aux,
            "positive", "assigned")
        losses["total"] = losses["total"] + losses["kpt"]
        if self.head.nms_free:
            o2o_features = [self.head._o2o_input(feature) for feature in features]
            losses["o2o_kpt"] = self.o2o_weight * self.keypoint_weight * self._keypoint_loss(
                self.keypoint_head(o2o_features, "one_to_one"), points, strides, images,
                targets, aux, "o2o_positive", "o2o_assigned")
            losses["total"] = losses["total"] + losses["o2o_kpt"]
        return losses

    def _keypoint_loss(
        self, maps: tuple[list[Tensor], list[Tensor]], points: Tensor, strides: Tensor,
        images: Tensor, targets: list[dict[str, Tensor]], aux: list[dict[str, Tensor]],
        positive_key: str, assigned_key: str,
    ) -> Tensor:
        """Offset L1 plus visibility BCE over the positives ``aux[positive_key]`` marks."""
        num_kp = self.keypoint_head.num_keypoints
        offsets = flatten_levels(maps[0], 2 * num_kp)
        visibilities = flatten_levels(maps[1], num_kp)

        total_offset = connected_zero(offsets)
        total_visibility = connected_zero(visibilities)
        visible_count = 0
        location_count = 0
        for image_index, (target, info) in enumerate(zip(targets, aux)):
            gt_kp = target.get("keypoints")
            if gt_kp is None or gt_kp.shape[0] == 0:
                continue
            pos_idx = info[positive_key].nonzero(as_tuple=False).squeeze(1)
            if pos_idx.numel() == 0:
                continue
            instance_kp = gt_kp[info[assigned_key][pos_idx]]  # (P, K, 3)
            labeled = instance_kp[..., 2] > 0
            pred_off = offsets[image_index][pos_idx].reshape(-1, num_kp, 2)
            target_off = (instance_kp[..., :2] - points[pos_idx].unsqueeze(1)) / strides[
                pos_idx].reshape(-1, 1, 1)
            if labeled.any():
                total_offset = total_offset + F.l1_loss(
                    pred_off[labeled], target_off[labeled], reduction="sum"
                )
                visible_count += int(labeled.sum())
            total_visibility = total_visibility + F.binary_cross_entropy_with_logits(
                visibilities[image_index][pos_idx], labeled.to(images.dtype), reduction="sum"
            )
            location_count += int(pos_idx.numel()) * num_kp

        return total_offset / max(visible_count, 1) + total_visibility / max(location_count, 1)

    @torch.no_grad()
    def predict(self, images: Tensor) -> list[dict[str, Any]]:
        if self._channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        features = self._features(images)
        branch = self._decoded_branch()
        outputs = self.head(features, branch=branch)
        results = self._decode_batch(outputs, images)
        points, strides = self.head.level_points(outputs[0])
        offset_maps, visibility_maps = self.keypoint_head(features, branch)
        num_kp = self.keypoint_head.num_keypoints
        offsets = flatten_levels(offset_maps, 2 * num_kp)
        visibilities = flatten_levels(visibility_maps, num_kp)
        for image_index, result in enumerate(results):
            locations = result.pop("locations")
            if locations.numel() == 0:
                result["keypoints"] = torch.zeros((0, num_kp, 3), device=images.device)
                continue
            pred_off = offsets[image_index][locations].reshape(-1, num_kp, 2)
            xy = points[locations].unsqueeze(1) + pred_off * strides[locations].reshape(-1, 1, 1)
            visibility = visibilities[image_index][locations].sigmoid().unsqueeze(-1)
            result["keypoints"] = torch.cat([xy, visibility], dim=-1)
        return results
