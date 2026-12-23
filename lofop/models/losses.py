"""Loss functions for LOFOP-Detect.

Functional implementations (stateless, easily unit-tested); the detector owns
the weighting and normalization. Rationale for each choice:
docs/lofop-detect.md section 2.5.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def sigmoid_focal_loss(
    logits: Tensor,
    targets: Tensor,
    *,
    gamma: float = 2.0,
    alpha: float = 0.25,
) -> Tensor:
    """Per-element sigmoid focal loss (no reduction).

    Args:
        logits: Raw predictions, any shape.
        targets: Same shape as ``logits``, 0 or 1. A value in between is
            accepted, but the loss is then smallest away from it (a target of
            0.3 settles at 0.12): use :func:`quality_focal_loss` instead.
        gamma: Down-weighting exponent for easy examples.
        alpha: Positive-class balance factor.
    """
    prob = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return alpha_t * (1.0 - p_t) ** gamma * ce


def quality_focal_loss(logits: Tensor, targets: Tensor, *, beta: float = 2.0) -> Tensor:
    """Per-element Quality Focal Loss for soft targets (no reduction).

    ``|target - p| ** beta * BCE(p, target)``, from Generalized Focal Loss (Li
    et al., 2020). Like the focal loss it fades out on predictions that are
    already right, but "right" means equal to the target, so the loss is
    smallest exactly there for every target in ``[0, 1]``.

    Args:
        logits: Raw predictions, any shape.
        targets: Same shape as ``logits``; values in ``[0, 1]``, e.g. the IoU
            of the predicted box.
        beta: Down-weighting exponent for predictions close to their target.
    """
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (targets - torch.sigmoid(logits)).abs() ** beta * ce


def connected_zero(*tensors: Tensor) -> Tensor:
    """A zero loss that depends on every tensor, for terms a batch may lack.

    A batch without objects has no box, mask or keypoint loss. The outputs
    behind those terms would then get no gradient at all, and
    DistributedDataParallel fails on the next step because it waits for one.
    Starting each such term from this zero gives them a zero gradient. It sums
    an empty slice, so the value is exactly 0 even if an output overflowed.
    """
    return sum(tensor.flatten()[:0].sum() for tensor in tensors)


def pairwise_iou(boxes_a: Tensor, boxes_b: Tensor) -> Tensor:
    """IoU between two box sets, xyxy. Shapes (N,4) x (M,4) -> (N,M)."""
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]).clamp(min=0) * \
             (boxes_a[:, 3] - boxes_a[:, 1]).clamp(min=0)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]).clamp(min=0) * \
             (boxes_b[:, 3] - boxes_b[:, 1]).clamp(min=0)
    lt = torch.max(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = torch.min(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=1e-7)


def giou_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Per-pair generalized IoU loss (no reduction). Shapes (N,4) x (N,4)."""
    area_p = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
    area_t = (target[:, 2] - target[:, 0]).clamp(min=0) * \
             (target[:, 3] - target[:, 1]).clamp(min=0)
    lt = torch.max(pred[:, :2], target[:, :2])
    rb = torch.min(pred[:, 2:], target[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    union = (area_p + area_t - inter).clamp(min=1e-7)
    iou = inter / union

    hull_lt = torch.min(pred[:, :2], target[:, :2])
    hull_rb = torch.max(pred[:, 2:], target[:, 2:])
    hull_wh = (hull_rb - hull_lt).clamp(min=0)
    hull = (hull_wh[:, 0] * hull_wh[:, 1]).clamp(min=1e-7)
    giou = iou - (hull - union) / hull
    return 1.0 - giou


def ciou_loss(pred: Tensor, target: Tensor, eps: float = 1e-7) -> Tensor:
    """Per-pair Complete-IoU loss (no reduction). Shapes (N,4) x (N,4), xyxy.

    ``1 - CIoU`` with ``CIoU = IoU - rho^2 / c^2 - alpha * v``: ``rho`` is the
    distance between box centres, ``c`` the diagonal of the smallest enclosing
    box, and ``v`` measures aspect-ratio disagreement,
    ``(4 / pi^2) * (atan(w_t / h_t) - atan(w_p / h_p))^2``, weighted by
    ``alpha = v / (1 - IoU + v)``. Unlike GIoU, the centre term still pulls
    when one box contains the other, and the aspect term shapes the box once
    the centres agree. ``alpha`` is treated as a constant (no gradient), as in
    the original formulation.
    """
    pred_wh = (pred[:, 2:] - pred[:, :2]).clamp(min=0)
    target_wh = (target[:, 2:] - target[:, :2]).clamp(min=0)
    lt = torch.max(pred[:, :2], target[:, :2])
    rb = torch.min(pred[:, 2:], target[:, 2:])
    inter_wh = (rb - lt).clamp(min=0)
    inter = inter_wh[:, 0] * inter_wh[:, 1]
    union = pred_wh[:, 0] * pred_wh[:, 1] + target_wh[:, 0] * target_wh[:, 1] - inter
    iou = inter / union.clamp(min=eps)

    hull_wh = torch.max(pred[:, 2:], target[:, 2:]) - torch.min(pred[:, :2], target[:, :2])
    diagonal = (hull_wh ** 2).sum(dim=1).clamp(min=eps)
    centre_pred = (pred[:, :2] + pred[:, 2:]) / 2
    centre_target = (target[:, :2] + target[:, 2:]) / 2
    rho = ((centre_pred - centre_target) ** 2).sum(dim=1)

    aspect_pred = torch.atan(pred_wh[:, 0] / pred_wh[:, 1].clamp(min=eps))
    aspect_target = torch.atan(target_wh[:, 0] / target_wh[:, 1].clamp(min=eps))
    v = (4.0 / math.pi ** 2) * (aspect_target - aspect_pred) ** 2
    with torch.no_grad():
        alpha = v / (1.0 - iou + v).clamp(min=eps)
    return 1.0 - (iou - rho / diagonal - alpha * v)


def dfl_loss(logits: Tensor, target: Tensor) -> Tensor:
    """Distribution Focal Loss per box (no reduction across boxes).

    Each box side is predicted as a distribution over integer bins
    ``0..reg_max``; a continuous target ``t`` sits between bins ``floor(t)``
    and ``floor(t) + 1``. The loss is the cross-entropy towards both
    neighbours, weighted by proximity, so the distribution concentrates
    around ``t`` and its expectation can represent any value in between.

    Args:
        logits: (N, 4, reg_max + 1) raw bin logits per side.
        target: (N, 4) target distances in bin units, clamped internally to
            ``[0, reg_max - 0.01]``.

    Returns:
        (N,) loss per box, averaged over its four sides.
    """
    reg_max = logits.shape[-1] - 1
    target = target.clamp(min=0.0, max=reg_max - 0.01)
    left = target.floor().long()
    right = left + 1
    weight_left = right.to(target.dtype) - target
    weight_right = 1.0 - weight_left
    log_probs = F.log_softmax(logits, dim=-1)
    loss = -(
        log_probs.gather(-1, left.unsqueeze(-1)).squeeze(-1) * weight_left
        + log_probs.gather(-1, right.unsqueeze(-1)).squeeze(-1) * weight_right
    )
    return loss.mean(dim=-1)
