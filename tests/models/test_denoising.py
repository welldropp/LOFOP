"""Contrastive denoising (CDN) queries in SlateHead and LumenHead."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from lofop.core.config import Config  # noqa: E402
from lofop.core.exceptions import ModelError  # noqa: E402
from lofop.models import LumenHead, SlateHead  # noqa: E402
from lofop.models.denoising import ContrastiveDenoising  # noqa: E402
from lofop.models.query_head import denoising_losses  # noqa: E402
from lofop.registries import HUB  # noqa: E402
from lofop.zoo import CONFIG_DIR  # noqa: E402

SIZE = 96.0


def targets():
    return [
        {"boxes": torch.tensor([[20.0, 20.0, 60.0, 70.0], [40.0, 30.0, 80.0, 60.0]]),
         "labels": torch.tensor([1, 2])},
        {"boxes": torch.tensor([[30.0, 30.0, 50.0, 50.0]]), "labels": torch.tensor([0])},
    ]


def build_model(stem: str, num_classes: int = 3):
    cfg = Config.load(CONFIG_DIR / f"{stem}.yaml", resolve=False)
    cfg.num_classes = num_classes
    cfg.resolve()
    return HUB.build(cfg.model)


class TestBuild:
    @staticmethod
    def test_layout_groups_and_padding():
        torch.manual_seed(0)
        builder = ContrastiveDenoising(num_classes=3, width=16, budget=12)
        queries = builder.build(targets(), SIZE, torch.device("cpu"))
        # The most crowded image has 2 objects: 12 // (2 * 2) = 3 groups of 4.
        assert queries.groups == 3 and queries.count == 12
        assert queries.content.shape == (2, 12, 16) and queries.reference.shape == (2, 12, 4)
        group = [True, True, False, False]  # [pos, pos, neg, neg] per group
        assert queries.positive[0].tolist() == group * 3
        assert queries.negative[0].tolist() == [not g for g in group] * 3
        # Image 1 has one object; its second slot in each half is padding.
        assert queries.positive[1].tolist() == [True, False, False, False] * 3
        assert queries.negative[1].tolist() == [False, False, True, False] * 3
        assert queries.target_index[0].tolist() == [0, 1, 0, 1] * 3

    @staticmethod
    def test_no_objects_no_queries():
        builder = ContrastiveDenoising(num_classes=3, width=16)
        empty = [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}]
        assert builder.build(empty, SIZE, torch.device("cpu")) is None
        assert builder.placeholder_loss().item() == 0.0

    @staticmethod
    def test_positives_stay_close_and_negatives_move_further():
        torch.manual_seed(0)
        builder = ContrastiveDenoising(num_classes=3, width=16, budget=400, box_noise=0.4,
                                       label_noise=0.0)
        box = torch.tensor([[30.0, 30.0, 66.0, 60.0]])  # well inside: no clamping
        queries = builder.build([{"boxes": box, "labels": torch.tensor([2])}], SIZE,
                                torch.device("cpu"))
        cxcywh = queries.reference[0].sigmoid()
        corners = torch.cat([cxcywh[:, :2] - cxcywh[:, 2:] / 2,
                             cxcywh[:, :2] + cxcywh[:, 2:] / 2], dim=1)
        truth = box[0] / SIZE
        half = torch.tensor([36.0, 30.0, 36.0, 30.0]) / SIZE / 2
        shift = (corners - truth).abs() / (half * 0.4)
        positive, negative = queries.positive[0], queries.negative[0]
        assert shift[positive].max() <= 1.0 + 1e-3
        # Negatives move 1-2x on every corner; a corner pair that crosses over
        # is reordered, which can shorten one corner's apparent move.
        assert shift[negative].max() <= 2.0 + 1e-3
        assert shift[negative].mean() > 1.2 > shift[positive].mean()
        # With no label noise every query embeds its object's true class.
        expected = builder.label_embed.weight[2]
        assert torch.allclose(queries.content[0], expected.expand_as(queries.content[0]))

    @staticmethod
    def test_label_noise_replaces_classes():
        torch.manual_seed(0)
        builder = ContrastiveDenoising(num_classes=50, width=16, budget=200, label_noise=1.0)
        queries = builder.build(targets()[:1], SIZE, torch.device("cpu"))
        true = builder.label_embed.weight[torch.tensor([1, 2])].repeat(100, 1)
        changed = (queries.content[0] - true).abs().sum(dim=1) > 0
        assert changed.float().mean() > 0.8

    @staticmethod
    def test_attention_mask():
        torch.manual_seed(0)
        builder = ContrastiveDenoising(num_classes=3, width=16, budget=8)
        queries = builder.build(targets(), SIZE, torch.device("cpu"))  # 2 groups of 4
        mask = queries.attention_mask(matching=5)
        assert mask.shape == (13, 13)
        assert mask[8:, :8].all()  # matching queries never see denoising ones
        assert not mask[:, 8:].any()  # everyone may read the matching queries
        assert not mask[:4, :4].any() and not mask[4:8, 4:8].any()
        assert mask[:4, 4:8].all() and mask[4:8, :4].all()

    @staticmethod
    @pytest.mark.parametrize("kwargs", [{"budget": 1}, {"box_noise": 0.0},
                                        {"label_noise": 1.5}])
    def test_rejects_bad_settings(kwargs):
        with pytest.raises(ModelError):
            ContrastiveDenoising(num_classes=3, width=16, **kwargs)


def pyramid(width, sizes=(12, 6, 3)):
    return [torch.rand(2, width, s, s) for s in sizes]


@pytest.mark.parametrize("head_type", ["slate", "lumen"])
class TestHeads:
    @staticmethod
    def make(head_type):
        torch.manual_seed(0)
        if head_type == "slate":
            return SlateHead(num_classes=3, width=32, num_queries=20, num_layers=2,
                             denoising_queries=12).eval()
        return LumenHead(num_classes=3, width=32, num_queries=20, num_layers=2,
                         num_heads=4, feedforward=64, denoising_queries=12).eval()

    def test_matching_queries_cannot_see_the_denoising_ones(self, head_type):
        head = self.make(head_type)
        features = pyramid(32)
        queries = head.denoising.build(targets(), SIZE, torch.device("cpu"))
        with torch.no_grad():
            plain_logits, plain_boxes = head(features)
            logits, boxes, dn_logits, dn_boxes = head.forward_with_denoising(features, queries)
        assert torch.allclose(logits, plain_logits, atol=1e-5)
        assert torch.allclose(boxes, plain_boxes, atol=1e-5)
        layers = 2
        assert dn_logits.shape == (2, layers, queries.count, 3)
        assert dn_boxes.shape == (2, layers, queries.count, 4)

    def test_groups_cannot_see_each_other(self, head_type):
        head = self.make(head_type)
        features = pyramid(32)
        queries = head.denoising.build(targets(), SIZE, torch.device("cpu"))
        per_group = queries.count // queries.groups
        with torch.no_grad():
            _, _, before, _ = head.forward_with_denoising(features, queries)
            # Disturb every group but the first (not by a constant: LayerNorm removes it).
            queries.content[:, per_group:] = torch.randn_like(queries.content[:, per_group:])
            _, _, after, _ = head.forward_with_denoising(features, queries)
        assert torch.allclose(before[:, :, :per_group], after[:, :, :per_group], atol=1e-5)
        assert not torch.allclose(before[:, :, per_group:], after[:, :, per_group:])

    def test_checkpoints_load_with_or_without_denoising(self, head_type):
        with_dn = self.make(head_type)
        torch.manual_seed(1)
        cls = SlateHead if head_type == "slate" else LumenHead
        kwargs = {"num_classes": 3, "width": 32, "num_queries": 20, "num_layers": 2}
        if head_type == "lumen":
            kwargs.update(num_heads=4, feedforward=64)
        without = cls(**kwargs).eval()
        # A 1.3.0 checkpoint (no denoising weights) loads into a denoising head...
        with_dn.load_state_dict(without.state_dict())
        # ...and a denoising checkpoint into a head without it; predictions agree.
        without.load_state_dict(self.make(head_type).state_dict())
        features = pyramid(32)
        with torch.no_grad():
            reference = self.make(head_type)(features)
            assert all(torch.equal(a, b) for a, b in zip(without(features), reference))


class TestLosses:
    @staticmethod
    def test_perfect_reconstruction_costs_almost_nothing():
        torch.manual_seed(0)
        builder = ContrastiveDenoising(num_classes=3, width=16, budget=8)
        batch = targets()
        queries = builder.build(batch, SIZE, torch.device("cpu"))
        logits = torch.full((2, 1, queries.count, 3), -12.0)
        boxes = torch.full((2, 1, queries.count, 4), 0.5)
        for image, target in enumerate(batch):
            for slot in queries.positive[image].nonzero(as_tuple=True)[0]:
                obj = queries.target_index[image, slot]
                logits[image, 0, slot, target["labels"][obj]] = 12.0
                boxes[image, 0, slot] = SlateHead.to_normalised(target["boxes"][obj], SIZE)
        losses = denoising_losses(logits, boxes, queries, batch, SIZE)
        assert all(float(v) < 1e-4 for v in losses.values())
        # A negative that claims its object is penalised.
        negative = queries.negative[0].nonzero(as_tuple=True)[0][0]
        logits[0, 0, negative, 1] = 12.0
        assert float(denoising_losses(logits, boxes, queries, batch, SIZE)["dn_cls"]) > 1.0


@pytest.mark.parametrize("stem", ["lf-detr-n", "q-n", "lf-detr-n-seg"])
class TestModels:
    @staticmethod
    def test_configs_train_with_denoising(stem):
        model = build_model(stem).train()
        assert model.head.denoising is not None
        losses = model.compute_losses(torch.rand(2, 3, 96, 96), targets())
        assert {"dn_cls", "dn_box", "dn_giou"} <= set(losses)
        assert float(losses["dn_box"]) > 0
        losses["total"].backward()
        assert model.head.denoising.label_embed.weight.grad.abs().sum() > 0

    @staticmethod
    def test_a_batch_without_objects_still_uses_every_parameter(stem):
        model = build_model(stem).train()
        empty = [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}] * 2
        losses = model.compute_losses(torch.rand(2, 3, 96, 96), empty)
        assert float(losses["dn_cls"]) == 0.0
        losses["total"].backward()
        assert model.head.denoising.label_embed.weight.grad is not None

    @staticmethod
    def test_prediction_ignores_denoising(stem):
        torch.manual_seed(0)
        model = build_model(stem).eval()
        model.score_threshold = 0.0
        state = model.state_dict()
        model.head.denoising = None
        images = torch.rand(1, 3, 96, 96)
        without = model.predict(images)[0]
        restored = build_model(stem).eval()
        restored.load_state_dict(state)
        restored.score_threshold = 0.0
        with_dn = restored.predict(images)[0]
        assert torch.equal(without["boxes"], with_dn["boxes"])
