"""LF-DETR segmentation: NMS-free instance segmentation (``lf-detr-*-seg``).

:class:`LofopDETRSegment` adds masks to :class:`~lofop.models.LFDETR` the way
the dense ``lofop-*-seg`` models do -- a shared bank of prototype masks
(:class:`~lofop.models.StencilHead`) combined per detection -- with one
difference: the combination weights come from the decoder's **queries**,
not from pyramid locations. Each final query predicts its box, its class
scores and its mask coefficients together, so a detection's mask is::

    sigmoid(coefficients[query] . prototypes)   cropped to the query's box

Training matches each object to one query (the same one-to-one assignment
the box losses use) and supervises that query's mask inside the object's
box. Inference thresholds and sorts the queries and assembles masks for the
kept ones only -- still **no NMS**. The export is an NMS-free query graph
with two more outputs, ``coefficients`` (B, Q, K) and ``prototypes``
(B, K, H/4, W/4), which :class:`lofop.runtime.Detector` turns into masks.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.lf_detr import _MLP, LFDETR
from lofop.models.losses import connected_zero
from lofop.models.seg_head import StencilHead
from lofop.models.segmenter import _box_region
from lofop.registries import MODELS

__all__ = ["LofopDETRSegment"]


@MODELS.register()
class LofopDETRSegment(LFDETR):
    """LF-DETR with instance masks: NMS-free segmentation.

    Args:
        backbone, neck, head: As for :class:`~lofop.models.LFDETR`.
        mask_head: A :class:`~lofop.models.StencilHead` built with
            ``dense_coefficients=False`` (the queries predict coefficients)
            and ``width`` equal to the pyramid width.
        mask_weight: Weight of the mask loss term.
        mask_threshold: Probability above which an output mask pixel is on.
        mask_sample_size: Max matched queries supervised for masks per image.
        **kwargs: As for :class:`~lofop.models.LofopQuery`.

    Training targets may carry ``"masks"`` -- (M, Hm, Wm) binary masks
    aligned with ``"boxes"``; images without them add detection losses only.
    ``predict`` adds ``"masks"``: a (K, H, W) bool tensor per image.
    """

    def __init__(
        self,
        backbone: nn.Module,
        neck: nn.Module,
        head: nn.Module,
        mask_head: StencilHead,
        mask_weight: float = 2.0,
        mask_threshold: float = 0.5,
        mask_sample_size: int = 64,
        **kwargs: Any,
    ) -> None:
        super().__init__(backbone, neck, head, **kwargs)
        if not isinstance(mask_head, StencilHead):
            raise ModelError("LofopDETRSegment requires a StencilHead",
                             context={"got": type(mask_head).__name__})
        if mask_head.dense_coefficients:
            raise ModelError(
                "LofopDETRSegment's queries predict the mask coefficients; build its "
                "StencilHead with dense_coefficients: false",
            )
        self.mask_head = mask_head
        self.mask_weight = float(mask_weight)
        self.mask_threshold = float(mask_threshold)
        self.mask_sample_size = int(mask_sample_size)
        self.mask_coefficients = _MLP(head.width, head.width, mask_head.num_prototypes, depth=2)

    @property
    def num_prototypes(self) -> int:
        return self.mask_head.num_prototypes

    def segment(
        self, images: Tensor, select: Tensor | None = None
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Every output the model makes, in one pass.

        Args:
            images: (B, 3, H, W) batch.
            select: Optional query selection to replay (see
                :meth:`LumenHead.decode <lofop.models.LumenHead.decode>`).

        Returns:
            ``(class_logits, boxes, index, coefficients, prototypes)``:
            per-layer logits and normalised ``cxcywh`` boxes as
            :meth:`forward` returns them, the selected token indices,
            (B, Q, K) tanh coefficients of the final queries and the
            (B, K, H/4, W/4) prototype bank.
        """
        out, coefficients, prototypes = self._segment(images, select)
        return out.class_logits, out.boxes, out.index, coefficients, prototypes

    def _segment(self, images: Tensor, select: Tensor | None = None,
                 denoising: Any = None) -> tuple[Any, Tensor, Tensor]:
        features = self.neck(self.backbone(images))
        out = self.head.decode_queries(features, select, denoising)
        coefficients = torch.tanh(self.mask_coefficients(out.queries))
        return out, coefficients, self.mask_head.prototypes(features)

    def compute_losses(self, images: Tensor, targets: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        """Set-prediction (and denoising) losses plus the mask loss on the final matches."""
        denoising = self._denoising_queries(targets, images)
        out, coefficients, prototypes = self._segment(images, denoising=denoising)
        class_logits, boxes = out.class_logits, out.boxes
        image_size = float(images.shape[-1])
        losses = self._set_losses(class_logits, boxes, targets, images)
        losses = self._add_denoising_losses(
            losses, [out.denoising_logits, out.denoising_boxes], denoising, targets, images)
        proto_h, proto_w = prototypes.shape[-2:]
        scale_x = proto_w / images.shape[-1]
        scale_y = proto_h / images.shape[-2]
        # Keeps every mask parameter in the graph even for a batch without
        # masks, so distributed training never sees an unused parameter.
        total_mask = connected_zero(coefficients, prototypes)
        instances = 0
        for image_index, target in enumerate(targets):
            gt_masks = target.get("masks")
            if gt_masks is None or gt_masks.shape[0] == 0:
                continue
            target_boxes = target["boxes"].to(images.device)
            final_logits = class_logits[image_index, -1]
            pixel_boxes = self.head.to_corners(boxes[image_index, -1], image_size)
            slots, gt_index = self.matcher.match(
                final_logits, pixel_boxes, target_boxes,
                target["labels"].to(images.device), image_size,
            )
            if slots.numel() == 0:
                continue
            if slots.numel() > self.mask_sample_size:
                pick = torch.randperm(slots.numel(), device=slots.device)
                pick = pick[: self.mask_sample_size]
                slots, gt_index = slots[pick], gt_index[pick]
            gt_masks = gt_masks.to(images.device)
            if gt_masks.shape[-2:] != (proto_h, proto_w):
                gt_masks = F.interpolate(
                    gt_masks.unsqueeze(1).float(), size=(proto_h, proto_w), mode="nearest"
                ).squeeze(1)
            logits = torch.einsum(
                "pk,khw->phw", coefficients[image_index][slots], prototypes[image_index]
            )
            # As for the dense models: supervise inside the object's box only
            # (inference crops to the predicted box), normalised by box area.
            region = _box_region(target_boxes[gt_index], proto_h, proto_w, scale_x, scale_y)
            bce = F.binary_cross_entropy_with_logits(
                logits, gt_masks[gt_index].float(), reduction="none")
            per_instance = (bce * region).sum(dim=(1, 2)) / region.sum(dim=(1, 2)).clamp(min=1.0)
            total_mask = total_mask + per_instance.sum()
            instances += int(slots.numel())

        losses["mask"] = self.mask_weight * total_mask / max(instances, 1)
        losses["total"] = losses["total"] + losses["mask"]
        return losses

    @torch.no_grad()
    def predict(self, images: Tensor) -> list[dict[str, Any]]:
        """Detections as :meth:`LofopQuery.predict` returns them, plus ``"masks"``."""
        if self._channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        class_logits, boxes, _, coefficients, prototypes = self.segment(images)
        results = self._select_slots(class_logits, boxes, images)
        height, width = images.shape[-2:]
        proto_h, proto_w = prototypes.shape[-2:]
        for image_index, result in enumerate(results):
            slots = result.pop("slots")
            if slots.numel() == 0:
                result["masks"] = torch.zeros(
                    (0, height, width), dtype=torch.bool, device=images.device)
                continue
            logits = torch.einsum(
                "pk,khw->phw", coefficients[image_index][slots], prototypes[image_index]
            )
            masks = logits.sigmoid() * _box_region(
                result["boxes"], proto_h, proto_w, proto_w / width, proto_h / height
            )
            masks = F.interpolate(
                masks.unsqueeze(1), size=(height, width), mode="bilinear", align_corners=False,
            ).squeeze(1)
            result["masks"] = masks > self.mask_threshold
        return results
