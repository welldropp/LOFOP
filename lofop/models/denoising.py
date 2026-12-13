"""Contrastive denoising (CDN) queries for LOFOP's query heads.

One-to-one matching gives each object a single query, so early in training
a query gets a learning signal only when the matcher happens to pick it, and
the pick changes from step to step. Denoising adds a second, stable training
task: the decoder also receives **noised copies of the ground-truth boxes**
as extra queries, whose correct answers are known without any matching.

For every object, each denoising group holds two queries:

* a **positive** query -- the true box with small corner noise (less than
  ``box_noise`` times half the box size), trained to reconstruct the object's
  box and class;
* a **negative** query -- the same box pushed further (between one and two
  times that noise), trained to predict *no object*. This is the
  *contrastive* part: the decoder learns to reject a box that is close to an
  object but not on it, which is exactly what keeps it from emitting a second
  box for one object.

A query's content is the embedding of its object's class, which is replaced
by a random class with probability ``label_noise``; the target stays the
true class, so the decoder also learns to correct labels.

An attention mask stops the ordinary (matching) queries from reading the
denoising queries -- they would otherwise see the answers -- and keeps the
groups from reading each other. Denoising queries may read the matching
queries.

Denoising exists only in training: :meth:`ContrastiveDenoising.build` is
called from ``compute_losses``, so prediction and every exported graph are
unchanged and cost nothing extra.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from lofop.core.exceptions import ModelError

__all__ = ["ContrastiveDenoising", "DenoisingQueries", "drop_unused_denoising_keys"]


@dataclass
class DenoisingQueries:
    """Denoising queries for one batch, ready to prepend to the matching queries.

    Attributes:
        content: (B, D, width) query content (noised class embeddings).
        reference: (B, D, 4) reference boxes, normalised ``cxcywh`` in logit
            space (the heads' convention).
        positive: (B, D) bool, the positive queries of real objects.
        negative: (B, D) bool, the negative queries of real objects.
        target_index: (B, D) long, the object each query was made from
            (meaningful where ``positive`` or ``negative``).
        groups: Number of denoising groups.
    """

    content: Tensor
    reference: Tensor
    positive: Tensor
    negative: Tensor
    target_index: Tensor
    groups: int

    @property
    def count(self) -> int:
        """Denoising queries per image (``D``)."""
        return int(self.content.shape[1])

    def attention_mask(self, matching: int) -> Tensor:
        """(D + Q, D + Q) bool self-attention mask for ``Q`` matching queries.

        ``True`` blocks attention. Matching queries (after the ``D``
        denoising ones) never see denoising queries -- those carry the
        answers -- and each denoising group sees only itself and the
        matching queries. ``Q`` is the head's actual query count, which
        LF-DETR caps at the number of pyramid locations for small inputs.
        """
        count, device = self.count, self.content.device
        per_group = count // self.groups
        mask = torch.zeros(count + matching, count + matching, dtype=torch.bool, device=device)
        mask[count:, :count] = True
        group = torch.arange(count, device=device) // per_group
        mask[:count, :count] = group.view(-1, 1) != group.view(1, -1)
        return mask


class ContrastiveDenoising(nn.Module):
    """Builds contrastive denoising queries from training targets.

    Args:
        num_classes: Number of object categories.
        width: Query width of the decoder.
        budget: Denoising queries per image, positives and negatives
            together. The number of groups is ``budget // (2 * M)`` for a
            batch whose most crowded image has ``M`` objects (at least one).
        box_noise: Corner noise scale, relative to half the box size:
            positives move by less than this, negatives by one to two times it.
        label_noise: Probability that a query's class embedding is replaced
            by a random class.
    """

    def __init__(
        self,
        num_classes: int,
        width: int,
        budget: int = 200,
        box_noise: float = 1.0,
        label_noise: float = 0.25,
    ) -> None:
        super().__init__()
        if budget < 2:
            raise ModelError("denoising budget must be >= 2 (one positive, one negative)",
                             context={"budget": budget})
        if box_noise <= 0 or not 0.0 <= label_noise <= 1.0:
            raise ModelError("box_noise must be > 0 and label_noise in [0, 1]",
                             context={"box_noise": box_noise, "label_noise": label_noise})
        self.num_classes = num_classes
        self.budget = int(budget)
        self.box_noise = float(box_noise)
        self.label_noise = float(label_noise)
        # One extra row for the padding slots of less crowded images.
        self.label_embed = nn.Embedding(num_classes + 1, width)
        nn.init.normal_(self.label_embed.weight, std=0.02)

    def build(
        self, targets: list[dict[str, Tensor]], image_size: float, device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> DenoisingQueries | None:
        """Denoising queries for a batch, or ``None`` when it has no objects.

        Args:
            targets: Per image ``{"boxes": (M, 4) xyxy pixels, "labels": (M,)}``.
            image_size: Side length the pixel boxes are expressed in.
        """
        counts = [int(t["boxes"].shape[0]) for t in targets]
        most = max(counts, default=0)
        if most == 0:
            return None
        batch = len(targets)
        groups = max(1, self.budget // (2 * most))

        boxes = torch.zeros(batch, most, 4, device=device, dtype=dtype)
        labels = torch.full((batch, most), self.num_classes, device=device, dtype=torch.long)
        valid = torch.zeros(batch, most, device=device, dtype=torch.bool)
        for index, (target, objects) in enumerate(zip(targets, counts)):
            if objects:
                boxes[index, :objects] = target["boxes"].to(device=device, dtype=dtype)
                labels[index, :objects] = target["labels"].to(device)
                valid[index, :objects] = True
        boxes = (boxes / float(image_size)).clamp(0.0, 1.0)

        # Layout per image: group g holds [positives of objects 0..M-1,
        # negatives of objects 0..M-1] at offset g * 2M.
        corners = boxes.repeat(1, 2 * groups, 1)  # (B, D, 4) xyxy, normalised
        object_index = torch.arange(most, device=device).repeat(2 * groups)
        is_negative = torch.arange(2 * most, device=device).repeat(groups) >= most
        query_labels = labels.repeat(1, 2 * groups)
        query_valid = valid.repeat(1, 2 * groups)

        half = torch.stack(
            [corners[..., 2] - corners[..., 0], corners[..., 3] - corners[..., 1]] * 2, dim=-1
        ) / 2.0
        magnitude = torch.rand_like(corners)
        magnitude = magnitude + is_negative.view(1, -1, 1).to(dtype)  # negatives: [1, 2)
        sign = torch.randint_like(corners, 0, 2) * 2.0 - 1.0
        noised = (corners + sign * magnitude * half * self.box_noise).clamp(0.0, 1.0)
        x1, y1, x2, y2 = noised.unbind(-1)
        x2, y2 = torch.maximum(x1, x2), torch.maximum(y1, y2)
        cxcywh = torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=-1)
        reference = _inverse_sigmoid(cxcywh)

        flip = (torch.rand(query_labels.shape, device=device) < self.label_noise) & query_valid
        random_labels = torch.randint_like(query_labels, 0, self.num_classes)
        query_labels = torch.where(flip, random_labels, query_labels)
        content = self.label_embed(query_labels).to(dtype)

        return DenoisingQueries(
            content=content,
            reference=reference,
            positive=query_valid & ~is_negative.view(1, -1),
            negative=query_valid & is_negative.view(1, -1),
            target_index=object_index.view(1, -1).expand(batch, -1),
            groups=groups,
        )

    def placeholder_loss(self) -> Tensor:
        """A zero that depends on every parameter (for batches without objects)."""
        return 0.0 * self.label_embed.weight.sum()


def _inverse_sigmoid(x: Tensor, eps: float = 1e-5) -> Tensor:
    x = x.clamp(min=eps, max=1.0 - eps)
    return torch.log(x / (1.0 - x))


def drop_unused_denoising_keys(module: nn.Module, state_dict: dict, prefix: str) -> None:
    """Make checkpoints portable across heads with and without denoising.

    Denoising weights are used only in training, so they never decide what a
    model predicts. A head without denoising ignores them in a checkpoint;
    a head with denoising keeps its own (fresh) ones when a checkpoint has
    none. Call from a head's ``_load_from_state_dict``.
    """
    key = prefix + "denoising."
    if getattr(module, "denoising", None) is None:
        for name in [k for k in state_dict if k.startswith(key)]:
            del state_dict[name]
        return
    for name, value in module.denoising.state_dict().items():
        state_dict.setdefault(key + name, value)
