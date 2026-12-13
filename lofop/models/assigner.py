"""Prediction-aware label assignment for dense heads.

Two assigners, registered as ``assigner/DynamicTopKAssigner`` and
``assigner/TaskAlignedAssigner`` and chosen by a model config's
``assigner:`` entry.

:class:`DynamicTopKAssigner` (the LOFOP 1.2 / v1 default): for each
ground-truth box, candidates are locations inside the box that also lie
within a center-prior radius. Candidates are ranked by a cost combining
the current classification score and IoU; each GT takes its top-k, with k
derived from the sum of its best IoUs (few good candidates -> small k).
Conflicted locations go to the lowest-cost GT. Runs under no_grad -- the
assignment shapes the loss but is not differentiated through.
Design rationale: docs/lofop-detect.md section 2.4.

:class:`TaskAlignedAssigner` (the v2 default): ranks each box's candidate
locations by the alignment ``score ** alpha * iou ** beta`` -- how confident
the location is in the right class *and* how tight its box already is -- and
gives the box its ``top_k`` best. It also returns that alignment, normalized
per box, which the detector uses as the positives' classification target, so
a location is taught to be as confident as its box is good.
"""

from __future__ import annotations

import torch
from torch import Tensor

from lofop.models.losses import pairwise_iou
from lofop.registries import ASSIGNERS


@ASSIGNERS.register()
class DynamicTopKAssigner:
    """Assigns pyramid locations to ground-truth boxes.

    Args:
        center_radius: Center-prior radius in units of stride.
        max_k: Upper bound on positives per ground-truth box.
        cost_iou_weight: Weight of the (1 - IoU) term against the
            classification term in the candidate cost.
    """

    def __init__(
        self,
        center_radius: float = 2.5,
        max_k: int = 10,
        cost_iou_weight: float = 3.0,
    ) -> None:
        self.center_radius = center_radius
        self.max_k = max_k
        self.cost_iou_weight = cost_iou_weight

    @torch.no_grad()
    def assign(
        self,
        points: Tensor,
        strides: Tensor,
        pred_scores: Tensor,
        pred_boxes: Tensor,
        gt_boxes: Tensor,
        gt_labels: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Compute the assignment for one image.

        Args:
            points: (N, 2) location centers in image pixels.
            strides: (N,) stride of each location's level.
            pred_scores: (N, C) sigmoid classification scores.
            pred_boxes: (N, 4) currently decoded boxes, xyxy.
            gt_boxes: (M, 4) ground-truth boxes, xyxy.
            gt_labels: (M,) ground-truth class indices.

        Returns:
            ``(assigned_gt, iou_targets)``: (N,) index into the GT arrays or
            -1 for background, and (N,) IoU of each positive's predicted box
            with its GT (0 for background) to supervise the quality branch.
        """
        num_points = points.shape[0]
        num_gt = gt_boxes.shape[0]
        assigned = points.new_full((num_points,), -1, dtype=torch.long)
        iou_targets = points.new_zeros(num_points)
        if num_gt == 0:
            return assigned, iou_targets

        x, y = points[:, 0], points[:, 1]
        inside = (
            (x[:, None] >= gt_boxes[None, :, 0]) & (x[:, None] <= gt_boxes[None, :, 2])
            & (y[:, None] >= gt_boxes[None, :, 1]) & (y[:, None] <= gt_boxes[None, :, 3])
        )  # (N, M)
        centers = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2  # (M, 2)
        radius = self.center_radius * strides[:, None]  # (N, 1)
        near = (
            ((x[:, None] - centers[None, :, 0]).abs() <= radius)
            & ((y[:, None] - centers[None, :, 1]).abs() <= radius)
        )
        candidates = inside & near  # (N, M)

        ious = pairwise_iou(pred_boxes, gt_boxes)  # (N, M)
        cls_cost = -torch.log(pred_scores[:, gt_labels].clamp(min=1e-7))  # (N, M)
        cost = cls_cost + self.cost_iou_weight * (1.0 - ious)
        cost = torch.where(candidates, cost, torch.full_like(cost, float("inf")))

        best_cost = points.new_full((num_points,), float("inf"))
        for gt_index in range(num_gt):
            gt_cost = cost[:, gt_index]
            available = int(torch.isfinite(gt_cost).sum())
            if available == 0:
                continue
            top_ious = ious[:, gt_index][candidates[:, gt_index]]
            k = int(top_ious.topk(min(self.max_k, available)).values.sum().clamp(min=1.0))
            k = min(k, available)
            selected = gt_cost.topk(k, largest=False).indices
            for point_index in selected.tolist():
                if gt_cost[point_index] < best_cost[point_index]:
                    best_cost[point_index] = gt_cost[point_index]
                    assigned[point_index] = gt_index
                    iou_targets[point_index] = ious[point_index, gt_index]
        return assigned, iou_targets


@ASSIGNERS.register()
class TaskAlignedAssigner:
    """Assigns locations to ground-truth boxes by task alignment.

    For each ground-truth box, the candidates are the locations whose centre
    lies inside it (and, with ``center_radius``, also within that many
    strides of its centre). Each candidate is scored by the alignment metric
    ``t = s ** alpha * u ** beta``, where ``s`` is the predicted score for
    the box's class and ``u`` the IoU of the predicted box with it; the box
    takes its ``top_k`` highest-``t`` candidates. A location chosen by
    several boxes keeps the one its prediction overlaps most. A box with no
    location inside it (smaller than the stride) takes the location nearest
    its centre, so tiny objects are still learned. Ties -- all metrics zero
    early in training -- go to the locations nearest the box centre.

    The third return value is the soft classification target for each
    positive: ``t`` rescaled per box so that its best location's target
    equals that location's IoU (``t / max t * max u``). Training towards it
    makes the classification score track box quality, so the highest score
    at inference also tends to be the tightest box.

    Args:
        top_k: Positives per ground-truth box (at most).
        alpha: Exponent of the classification score in the metric.
        beta: Exponent of the IoU in the metric.
        center_radius: Optional extra centre prior, in strides; ``None``
            uses every location inside the box.
        soft_labels: Return the normalized alignment as the positives'
            classification target; ``False`` returns 1 for every positive
            (hard labels, as :class:`DynamicTopKAssigner` trains with).
    """

    def __init__(
        self,
        top_k: int = 13,
        alpha: float = 1.0,
        beta: float = 6.0,
        center_radius: float | None = None,
        soft_labels: bool = True,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        self.top_k = int(top_k)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.center_radius = center_radius
        self.soft_labels = bool(soft_labels)

    @torch.no_grad()
    def assign(
        self,
        points: Tensor,
        strides: Tensor,
        pred_scores: Tensor,
        pred_boxes: Tensor,
        gt_boxes: Tensor,
        gt_labels: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute the assignment for one image.

        Args: as :meth:`DynamicTopKAssigner.assign`.

        Returns:
            ``(assigned_gt, iou_targets, alignment)``: (N,) index into the GT
            arrays or -1 for background; (N,) IoU of each positive's
            predicted box with its GT; (N,) normalized alignment in
            ``[0, 1]``, the positives' soft classification target. Zeros
            for background.
        """
        num_points = points.shape[0]
        num_gt = gt_boxes.shape[0]
        assigned = points.new_full((num_points,), -1, dtype=torch.long)
        iou_targets = points.new_zeros(num_points)
        alignment = points.new_zeros(num_points)
        if num_gt == 0 or num_points == 0:
            return assigned, iou_targets, alignment

        x, y = points[:, 0], points[:, 1]
        candidates = (
            (x[:, None] >= gt_boxes[None, :, 0]) & (x[:, None] <= gt_boxes[None, :, 2])
            & (y[:, None] >= gt_boxes[None, :, 1]) & (y[:, None] <= gt_boxes[None, :, 3])
        )  # (N, M)
        centers = (gt_boxes[:, :2] + gt_boxes[:, 2:]) / 2
        distance = torch.cdist(points.to(centers.dtype), centers)  # (N, M)
        if self.center_radius is not None:
            radius = self.center_radius * strides[:, None]
            candidates &= (
                ((x[:, None] - centers[None, :, 0]).abs() <= radius)
                & ((y[:, None] - centers[None, :, 1]).abs() <= radius)
            )
        empty = ~candidates.any(dim=0)
        if empty.any():  # boxes smaller than the stride: nearest location
            nearest = distance[:, empty].argmin(dim=0)
            candidates[nearest, empty.nonzero().squeeze(1)] = True

        ious = pairwise_iou(pred_boxes, gt_boxes).clamp(min=0.0)  # (N, M)
        scores = pred_scores[:, gt_labels].clamp(min=0.0)  # (N, M)
        metric = scores.pow(self.alpha) * ious.pow(self.beta)
        # Closeness in (0, 1] breaks ties without reordering real metrics.
        closeness = 1.0 / (1.0 + distance / strides[:, None])
        ranking = torch.where(candidates, metric + 1e-9 * closeness,
                              torch.full_like(metric, -1.0))
        k = min(self.top_k, num_points)
        top = ranking.topk(k, dim=0).indices  # (k, M)
        selected = torch.zeros_like(candidates)
        selected.scatter_(0, top, True)
        selected &= candidates

        positive = selected.any(dim=1)
        if not positive.any():
            return assigned, iou_targets, alignment
        # Several boxes chose one location: the best-overlapping box wins
        # (the higher metric when the overlaps tie, as at initialization).
        preference = torch.where(selected, ious + 1e-6 * metric, torch.full_like(ious, -1.0))
        owner = preference.argmax(dim=1)
        assigned[positive] = owner[positive]
        rows = positive.nonzero().squeeze(1)
        owners = owner[rows]
        iou_targets[rows] = ious[rows, owners]

        if not self.soft_labels:
            alignment[rows] = 1.0
            return assigned, iou_targets, alignment
        kept = torch.zeros_like(selected)
        kept[rows, owners] = True
        kept_metric = torch.where(kept, metric, torch.zeros_like(metric))
        kept_iou = torch.where(kept, ious, torch.zeros_like(ious))
        max_metric = kept_metric.amax(dim=0)  # (M,)
        max_iou = kept_iou.amax(dim=0)
        scale = max_iou / max_metric.clamp(min=1e-12)
        alignment[rows] = (metric[rows, owners] * scale[owners]).clamp(0.0, 1.0)
        return assigned, iou_targets, alignment
