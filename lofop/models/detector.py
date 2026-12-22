"""LofopDetect: the LOFOP flagship detector.

Assembles a registered backbone, neck, and head; computes training losses via
dynamic label assignment; decodes predictions through the native C++
class-aware NMS -- or, with an NMS-free head (consistent dual assignment, the
default of the ``lofop-n/s/m/ex`` and ``lofop-mb-n/s`` configs), takes the
one-to-one branch's top-scoring locations with no NMS at all.
Everything is config-driven -- see lofop/configs/lofop-detect/.
Design: docs/lofop-detect.md.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from lofop.core.exceptions import ModelError
from lofop.models.assigner import DynamicTopKAssigner, OneToOneAssigner
from lofop.models.blocks import fuse_modules
from lofop.models.head import ApexHead, HeadOutputs
from lofop.models.losses import (
    ciou_loss,
    connected_zero,
    dfl_loss,
    giou_loss,
    quality_focal_loss,
    sigmoid_focal_loss,
)
from lofop.ops import nms, soft_nms
from lofop.registries import MODELS


def flatten_levels(maps: list[Tensor], channels: int) -> Tensor:
    """Concatenate per-level (B, C, H, W) maps into (B, N, C) location rows.

    Same location ordering as :meth:`ApexHead.level_points`, so row ``i``
    of any flattened map corresponds to point ``i``. Shared by the task
    variants (segmentation coefficients, keypoint offsets).
    """
    batch = maps[0].shape[0]
    return torch.cat(
        [level.permute(0, 2, 3, 1).reshape(batch, -1, channels) for level in maps], dim=1
    )


def class_offset_boxes(boxes: Tensor, labels: Tensor) -> Tensor:
    """Tensor form of :func:`lofop.ops.class_offset_boxes`.

    Same band layout, computed in float64 and returned as contiguous float32,
    so it produces exactly the coordinates the list version (and the C++ SDK)
    hand to the native kernel. Runs on the CPU, where the suppression kernels
    run, which also keeps float64 off devices without it (MPS).
    """
    if boxes.numel() == 0:
        return boxes.detach().to("cpu", torch.float32).contiguous()
    wide = boxes.detach().to("cpu", torch.float64)
    lo = wide.min()
    stride = wide.max() - lo + 1.0
    _, rank = torch.unique(labels.detach().cpu(), sorted=True, return_inverse=True)
    shifted = wide - lo + (rank.to(torch.float64) * stride).unsqueeze(1)
    return shifted.to(torch.float32).contiguous()


@MODELS.register()
class LofopDetect(nn.Module):
    """Anchor-free multi-scale detector.

    Args:
        backbone: Feature extractor returning ``[C3, C4, C5]`` (typically a
            built ``backbone/RidgeNet`` spec).
        neck: Fusion module mapping those to ``[P3, P4, P5]``.
        head: Dense prediction head (an :class:`ApexHead`).
        box_weight: Weight of the box (IoU-family) loss term.
        box_loss: ``"giou"`` (v1 default) or ``"ciou"`` (Complete IoU, v2).
        dfl_weight: Weight of the Distribution Focal Loss term; used when the
            head regresses distributions (``reg_max > 0``).
        score_threshold: Minimum score for a detection at inference.
        nms_iou: IoU threshold for class-aware NMS.
        max_detections: Detections kept per image after NMS.
        nms_mode: Duplicate-removal strategy at inference.
            ``"one_to_one"`` (the default when the head is NMS-free, i.e.
            built with ``nms_free=True``) decodes the head's one-to-one
            branch: each location's best class, the top ``max_detections``
            scoring at least ``score_threshold``, no suppression at all.
            The others decode the one-to-many branch (the only branch of a
            head without ``nms_free``): ``"greedy"`` (the default there) is
            classic class-aware NMS; ``"soft"`` decays overlapping scores
            instead of dropping (better in crowds); ``"free"`` keeps only
            locations that are the local score peak of their 3x3
            neighborhood on their pyramid level.
        soft_nms_sigma: Gaussian decay width for ``nms_mode="soft"``.
        assigner: The label assigner used in training: a built assigner,
            or ``None`` for :class:`~lofop.models.assigner.DynamicTopKAssigner`
            (the v1 default). The v2 configs build
            ``assigner/TaskAlignedAssigner``. An assigner whose ``assign``
            returns a third value (a per-location alignment in ``[0, 1]``)
            has it used as the positives' classification target.
        one_to_one_assigner: The assigner of an NMS-free head's one-to-one
            branch: a built assigner, or ``None`` for
            :meth:`OneToOneAssigner.consistent_with` the one-to-many
            ``assigner`` -- the same alignment metric, one location per
            box, soft (IoU) class targets. Only for heads built with
            ``nms_free=True``.
        o2o_weight: Weight of the one-to-one branch's loss terms against the
            one-to-many ones (an NMS-free head only). ``1.0`` (the default)
            sums them unweighted, as in v2.

    Training an NMS-free head sums both branches' losses: the one-to-many
    terms under their usual keys (``cls``, ``box``, ``quality``, ``dfl``)
    and the one-to-one terms under ``o2o_cls``, ``o2o_box``, ...
    """

    _NMS_MODES = ("greedy", "soft", "free", "one_to_one")
    _BOX_LOSSES = {"giou": giou_loss, "ciou": ciou_loss}

    def __init__(
        self,
        backbone: nn.Module,
        neck: nn.Module,
        head: ApexHead,
        box_weight: float = 2.0,
        box_loss: str = "giou",
        dfl_weight: float = 0.5,
        score_threshold: float = 0.25,
        nms_iou: float = 0.6,
        max_detections: int = 300,
        nms_mode: str | None = None,
        soft_nms_sigma: float = 0.5,
        assigner: Any = None,
        one_to_one_assigner: Any = None,
        o2o_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if o2o_weight < 0:
            raise ModelError("o2o_weight must be >= 0", context={"o2o_weight": o2o_weight})
        if not isinstance(head, ApexHead):
            got = type(head).__name__
            raise ModelError("LofopDetect requires an ApexHead", context={"got": got})
        if box_loss not in self._BOX_LOSSES:
            raise ModelError(
                "Unknown box_loss", context={"got": box_loss, "known": list(self._BOX_LOSSES)}
            )
        self.backbone = backbone
        self.neck = neck
        self.head = head
        if assigner is not None and not callable(getattr(assigner, "assign", None)):
            raise ModelError(
                "assigner must have an assign() method",
                context={"got": type(assigner).__name__},
            )
        self.assigner = assigner if assigner is not None else DynamicTopKAssigner()
        if not head.nms_free and one_to_one_assigner is not None:
            raise ModelError("one_to_one_assigner needs a head built with nms_free=True")
        if one_to_one_assigner is not None and not callable(
            getattr(one_to_one_assigner, "assign", None)
        ):
            raise ModelError(
                "one_to_one_assigner must have an assign() method",
                context={"got": type(one_to_one_assigner).__name__},
            )
        self.one_to_one_assigner = (
            None if not head.nms_free
            else one_to_one_assigner if one_to_one_assigner is not None
            else OneToOneAssigner.consistent_with(self.assigner)
        )
        self.box_weight = box_weight
        self.box_loss = box_loss
        self.dfl_weight = dfl_weight
        self.score_threshold = score_threshold
        self.nms_iou = nms_iou
        self.max_detections = max_detections
        self.nms_mode = nms_mode if nms_mode is not None else (
            "one_to_one" if head.nms_free else "greedy"
        )
        self.soft_nms_sigma = soft_nms_sigma
        self.o2o_weight = float(o2o_weight)
        self._channels_last = False

    @property
    def nms_mode(self) -> str:
        """The inference decode; see the class docstring. Settable."""
        # A module pickled whole before nms_mode became a property stored a
        # plain attribute.
        return self.__dict__.get("_nms_mode") or self.__dict__.get("nms_mode", "greedy")

    @nms_mode.setter
    def nms_mode(self, mode: str) -> None:
        if mode not in self._NMS_MODES:
            raise ModelError(
                "Unknown nms_mode", context={"got": mode, "known": list(self._NMS_MODES)}
            )
        if mode == "one_to_one" and not self.head.nms_free:
            raise ModelError(
                "nms_mode 'one_to_one' needs an NMS-free head (nms_free=True), "
                "which has a one-to-one branch to decode",
                context={"known": ["greedy", "soft", "free"]},
            )
        self._nms_mode = mode

    @property
    def nms_free(self) -> bool:
        """Whether inference decodes the one-to-one branch, with no NMS."""
        return self.nms_mode == "one_to_one"

    def inference_parameters(self) -> list[nn.Parameter]:
        """The parameters inference uses.

        Every parameter, except that an NMS-free head's branch which
        ``nms_mode`` does not decode is left out: decoding one-to-one, the
        one-to-many branch only trains (and is not exported); decoding with
        NMS, the one-to-one branch is unused.
        """
        if not self.head.nms_free:
            return list(self.parameters())
        unused = "one_to_many" if self.nms_free else "one_to_one"
        skip = {id(p) for p in self.head.branch_parameters(unused)}
        return [p for p in self.parameters() if id(p) not in skip]

    def _features(self, images: Tensor) -> list[Tensor]:
        """Fused pyramid features ``[P3, P4, P5]`` for a batch of images."""
        return self.neck(self.backbone(images))

    def forward(self, images: Tensor) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
        """Raw per-level head outputs for a batch of images.

        An NMS-free head returns both branches in training (see
        :meth:`ApexHead.forward`); in eval mode the branch ``nms_mode``
        decodes -- the one-to-one branch alone for ``"one_to_one"``.
        """
        features = self._features(images)
        if self.head.nms_free and not self.training:
            return self.head(features, branch=self._decoded_branch())
        return self.head(features)

    def _decoded_branch(self) -> str:
        """The head branch inference decodes: ``"one_to_one"`` when NMS-free."""
        return "one_to_one" if self.nms_free else "one_to_many"

    def _training_outputs(self, features: list[Tensor]) -> HeadOutputs:
        """Head outputs for the losses: both branches of an NMS-free head,
        whatever the module's mode."""
        return self.head(features, branch="both" if self.head.nms_free else "one_to_many")

    def _flatten(
        self, cls_out: list[Tensor], box_out: list[Tensor], quality_out: list[Tensor]
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Concatenate per-level maps into per-image rows: (B, N, ...)."""
        batch = cls_out[0].shape[0]
        cls = torch.cat(
            [level.permute(0, 2, 3, 1).reshape(batch, -1, self.head.num_classes)
             for level in cls_out], dim=1)
        box = torch.cat(
            [level.permute(0, 2, 3, 1).reshape(batch, -1, 4) for level in box_out], dim=1)
        quality = torch.cat(
            [level.permute(0, 2, 3, 1).reshape(batch, -1) for level in quality_out], dim=1)
        return cls, box, quality

    def compute_losses(self, images: Tensor, targets: list[dict[str, Tensor]]) -> dict[str, Tensor]:
        """Training losses for a batch.

        Args:
            images: (B, 3, H, W) input batch.
            targets: Per image: ``{"boxes": (M, 4) xyxy pixels, "labels": (M,)}``.

        Returns:
            ``{"cls": ..., "box": ..., "quality": ..., "total": ...}`` scalar
            tensors (box/quality are zero when the batch has no objects),
            plus ``"dfl"`` when the head regresses distributions, plus the
            one-to-one branch's ``"o2o_*"`` terms for an NMS-free head;
            ``"total"`` sums them all.
        """
        if self.head.nms_free:  # both branches, whatever the module's mode
            outputs = self._training_outputs(self._features(images))
        else:
            outputs = self.forward(images)
        losses, _ = self._detection_losses(outputs, images, targets)
        return losses

    def _detection_losses(
        self,
        outputs: tuple[list[Tensor], list[Tensor], list[Tensor]],
        images: Tensor,
        targets: list[dict[str, Tensor]],
    ) -> tuple[dict[str, Tensor], list[dict[str, Tensor]]]:
        """Detection losses plus per-image assignment aux for task variants.

        The aux list carries, per image, the flattened-location ``positive``
        mask and ``assigned`` ground-truth indices so subclasses (segmentation,
        pose) can supervise their extra branches on the same assignment
        without re-running the assigner. When ``outputs`` carries an NMS-free
        head's ``one_to_one`` outputs, that branch's losses -- assigned by
        :attr:`one_to_one_assigner` and scaled by :attr:`o2o_weight` -- are
        added as ``o2o_*`` terms, and each image's aux also carries that
        branch's ``o2o_positive`` / ``o2o_assigned``.
        """
        losses, aux = self._branch_losses(outputs, images, targets, self.assigner)
        one_to_one = getattr(outputs, "one_to_one", None)
        if one_to_one is not None:
            extra, extra_aux = self._branch_losses(
                one_to_one, images, targets, self.one_to_one_assigner
            )
            weight = getattr(self, "o2o_weight", 1.0)
            if weight != 1.0:
                extra = {key: value * weight for key, value in extra.items()}
            total = losses["total"] + extra.pop("total")
            losses.update({f"o2o_{key}": value for key, value in extra.items()})
            losses["total"] = total
            for info, o2o_info in zip(aux, extra_aux):
                info["o2o_positive"] = o2o_info["positive"]
                info["o2o_assigned"] = o2o_info["assigned"]
        return losses, aux

    def _branch_losses(
        self,
        outputs: tuple[list[Tensor], list[Tensor], list[Tensor]],
        images: Tensor,
        targets: list[dict[str, Tensor]],
        assigner: Any,
        background_quality: float = 0.25,
    ) -> tuple[dict[str, Tensor], list[dict[str, Tensor]]]:
        """One head branch's losses, with positives chosen by ``assigner``.

        ``background_quality`` weighs the background quality-calibration term
        (see below).
        """
        cls_out, box_out, quality_out = outputs
        points, strides = self.head.level_points(cls_out)
        cls, box, quality = self._flatten(cls_out, box_out, quality_out)
        box_logits = getattr(outputs, "box_logits", None)
        bins = self.head.reg_max + 1
        if box_logits is not None:
            box_logits = flatten_levels(box_logits, 4 * bins)
        box_loss = self._BOX_LOSSES[self.box_loss]

        total_cls = images.new_zeros(())
        total_box = connected_zero(box)  # keeps the box output in the graph without objects
        total_dfl = images.new_zeros(())
        total_quality = images.new_zeros(())
        total_pos = 0
        aux: list[dict[str, Tensor]] = []
        for image_index, target in enumerate(targets):
            gt_boxes = target["boxes"]
            gt_labels = target["labels"]
            decoded = self.head.decode_boxes(points, box[image_index])
            assigned, iou_targets, *rest = assigner.assign(
                points, strides, cls[image_index].detach().sigmoid(), decoded.detach(),
                gt_boxes, gt_labels,
            )
            alignment = rest[0] if rest else None
            # A soft class target (the box's IoU, for the one-to-one branch) needs a
            # loss that is smallest at the target; the focal loss is only for 0 / 1.
            soft = alignment is not None and getattr(assigner, "soft_labels", True)
            cls_loss = quality_focal_loss if soft else sigmoid_focal_loss
            positive = assigned >= 0
            aux.append({"positive": positive, "assigned": assigned})
            cls_targets = torch.zeros_like(cls[image_index])
            if positive.any():
                cls_targets[positive, gt_labels[assigned[positive]]] = (
                    1.0 if alignment is None else alignment[positive].to(cls_targets.dtype)
                )
                matched = gt_boxes[assigned[positive]]
                total_box = total_box + box_loss(decoded[positive], matched).sum()
                if box_logits is not None:
                    # Target distances from each positive location to its
                    # GT edges, in stride units (the distribution's bins).
                    centre = points[positive]
                    edges = torch.cat([centre - matched[:, :2], matched[:, 2:] - centre], dim=1)
                    total_dfl = total_dfl + dfl_loss(
                        box_logits[image_index][positive].reshape(-1, 4, bins),
                        edges / strides[positive].unsqueeze(1),
                    ).sum()
                total_pos += int(positive.sum())
            # Quality on positives: plain BCE against assigned IoU (full
            # weight -- this drives the localization-quality estimate).
            # Quality on background: a separate, gently weighted calibration
            # term pushing it toward 0. Without it background quality is
            # unsupervised/arbitrary and inflates the fused score
            # sqrt(cls * quality), producing low-confidence false positives.
            # The sigmoid^2 modulation and the 0.25 factor keep the thousands
            # of easy negatives from competing with the few positives for the
            # quality branch's gradient budget (measured: full-weight
            # background supervision costs ~4 mAP on the fixed benchmark).
            q_logits = quality[image_index]
            if positive.any():
                total_quality = total_quality + F.binary_cross_entropy_with_logits(
                    q_logits[positive], iou_targets[positive], reduction="sum"
                )
            negative = ~positive
            neg_logits = q_logits[negative]
            neg_bce = F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits), reduction="none"
            )
            neg_modulation = neg_logits.detach().sigmoid() ** 2
            total_quality = total_quality + background_quality * (
                neg_modulation * neg_bce).sum()
            total_cls = total_cls + cls_loss(cls[image_index], cls_targets).sum()

        norm = max(total_pos, 1)
        losses = {
            "cls": total_cls / norm,
            "box": self.box_weight * total_box / norm,
            "quality": total_quality / norm,
        }
        losses["total"] = losses["cls"] + losses["box"] + losses["quality"]
        if box_logits is not None:
            losses["dfl"] = self.dfl_weight * total_dfl / norm
            losses["total"] = losses["total"] + losses["dfl"]
        return losses, aux

    def fuse(self) -> LofopDetect:
        """Fold every Conv2d + BatchNorm2d pair into one convolution, in place.

        Works for v1 and v2 components alike (see
        :func:`lofop.models.blocks.fuse_modules`). Switches to eval mode: the
        fused weights bake in the batch-norm running statistics, so a fused
        model is for inference and export only -- fusing before training, or
        loading an unfused checkpoint into it, is not supported. Outputs match
        the unfused model to float32 rounding.
        """
        fuse_modules(self)
        return self

    def optimize_for_inference(self) -> LofopDetect:
        """Switch to eval mode and channels_last memory format, in place.

        channels_last routes the depthwise convolutions onto the fast oneDNN
        CPU path (measured 1.6x forward speedup at 640px, neutral at 128px;
        outputs identical to float tolerance). ``predict`` converts inputs to
        match automatically afterwards. Opt-in because training and export
        paths expect the default layout.
        """
        self.eval()
        self.to(memory_format=torch.channels_last)
        self._channels_last = True
        return self

    @torch.no_grad()
    def predict(self, images: Tensor) -> list[dict[str, Any]]:
        """Detect objects in a batch.

        Returns, per image: ``{"boxes": (K, 4) xyxy tensor, "scores": (K,),
        "labels": (K,)}`` sorted by score, at most ``max_detections`` each.
        """
        if self._channels_last:
            images = images.contiguous(memory_format=torch.channels_last)
        # Through __call__, so a model compiled with nn.Module.compile()
        # (Detector.compile) runs its compiled forward here.
        results = self._decode_batch(self(images), images)
        for result in results:
            result.pop("locations")
        return results

    def _decode_batch(
        self,
        outputs: tuple[list[Tensor], list[Tensor], list[Tensor]],
        images: Tensor,
    ) -> list[dict[str, Any]]:
        """Threshold + class-aware NMS for a batch of raw head outputs.

        Each result additionally carries ``locations`` -- the flattened
        pyramid-location index of every kept detection -- which task variants
        use to gather their per-location extras (mask coefficients, keypoint
        offsets); :meth:`predict` strips it from the public output.
        """
        if self.nms_free:
            one_to_one = getattr(outputs, "one_to_one", None)
            return self._decode_one_to_one(
                one_to_one if one_to_one is not None else outputs, images
            )
        cls_out, box_out, quality_out = outputs
        points, _ = self.head.level_points(cls_out)
        cls, box, quality = self._flatten(cls_out, box_out, quality_out)
        scores_all = (cls.sigmoid() * quality.sigmoid().unsqueeze(-1)).sqrt()
        peaks = self._peak_mask(cls_out, quality_out) if self.nms_mode == "free" else None

        results = []
        for image_index in range(images.shape[0]):
            scores, labels = scores_all[image_index].max(dim=1)
            keep_mask = scores >= self.score_threshold
            if peaks is not None:
                keep_mask &= peaks[image_index]
            if not keep_mask.any():
                results.append(self._empty_result(images))
                continue
            location_index = keep_mask.nonzero(as_tuple=False).squeeze(1)
            boxes = self.head.decode_boxes(points[keep_mask], box[image_index][keep_mask])
            scores, labels = scores[keep_mask], labels[keep_mask]
            if self.nms_mode == "free":
                # Peak selection already removed duplicates; just rank.
                index = scores.argsort(descending=True)
                if self.max_detections > 0:
                    index = index[: self.max_detections]
            elif self.nms_mode == "soft":
                shifted = class_offset_boxes(boxes, labels)
                keep, kept_scores = soft_nms(
                    shifted.contiguous(), scores.contiguous(),
                    sigma=self.soft_nms_sigma, score_threshold=self.score_threshold,
                    max_keep=self.max_detections,
                )
                index = torch.as_tensor(keep, dtype=torch.long, device=images.device)
                scores = torch.as_tensor(
                    kept_scores, dtype=boxes.dtype, device=images.device
                )
                results.append({
                    "boxes": boxes[index], "scores": scores, "labels": labels[index],
                    "locations": location_index[index],
                })
                continue
            else:
                # Class-aware NMS via the class-band shift done in tensor
                # math; contiguous float32 tensors hit the zero-copy native
                # path in lofop.ops instead of a per-element Python list
                # conversion.
                shifted = class_offset_boxes(boxes, labels)
                keep = nms(
                    shifted.contiguous(), scores.contiguous(),
                    iou_threshold=self.nms_iou, max_keep=self.max_detections,
                )
                index = torch.as_tensor(keep, dtype=torch.long, device=images.device)
            results.append({
                "boxes": boxes[index], "scores": scores[index], "labels": labels[index],
                "locations": location_index[index],
            })
        return results

    def _decode_one_to_one(
        self,
        outputs: tuple[list[Tensor], list[Tensor], list[Tensor]],
        images: Tensor,
    ) -> list[dict[str, Any]]:
        """The one-to-one branch's detections: top-k, no suppression of any kind.

        Per location its best class; locations scoring at least
        ``score_threshold``, highest first, at most ``max_detections``. The
        sort is stable, so equal scores keep location order -- exactly how
        ``lofop.runtime`` and the C++ SDK rank an exported graph's slots.
        """
        cls_out, box_out, quality_out = outputs
        points, _ = self.head.level_points(cls_out)
        cls, box, quality = self._flatten(cls_out, box_out, quality_out)
        scores_all = (cls.sigmoid() * quality.sigmoid().unsqueeze(-1)).sqrt()
        results = []
        for image_index in range(images.shape[0]):
            scores, labels = scores_all[image_index].max(dim=1)
            kept = (scores >= self.score_threshold).nonzero(as_tuple=False).squeeze(1)
            order = scores[kept].sort(descending=True, stable=True).indices
            if self.max_detections > 0:
                order = order[: self.max_detections]
            index = kept[order]
            results.append({
                "boxes": self.head.decode_boxes(points[index], box[image_index][index]),
                "scores": scores[index], "labels": labels[index], "locations": index,
            })
        return results

    @staticmethod
    def _peak_mask(cls_out: list[Tensor], quality_out: list[Tensor]) -> Tensor:
        """(B, N) mask of locations that are their 3x3 neighborhood's score
        peak on their own pyramid level -- the NMS-free selection rule."""
        masks = []
        for cls_map, quality_map in zip(cls_out, quality_out):
            fused = (cls_map.sigmoid().amax(dim=1, keepdim=True)
                     * quality_map.sigmoid()).sqrt()
            pooled = F.max_pool2d(fused, kernel_size=3, stride=1, padding=1)
            masks.append((fused >= pooled).squeeze(1).flatten(1))
        return torch.cat(masks, dim=1)

    @staticmethod
    def _empty_result(images: Tensor) -> dict[str, Any]:
        device = images.device
        return {
            "boxes": torch.zeros((0, 4), device=device),
            "scores": torch.zeros((0,), device=device),
            "labels": torch.zeros((0,), dtype=torch.long, device=device),
            "locations": torch.zeros((0,), dtype=torch.long, device=device),
        }
