"""The class loss of soft targets (a box's IoU) must be smallest at the target."""

import pytest

torch = pytest.importorskip("torch")

from lofop import Detector  # noqa: E402
from lofop.models import (  # noqa: E402
    DynamicTopKAssigner,
    OneToOneAssigner,
    TaskAlignedAssigner,
    quality_focal_loss,
    sigmoid_focal_loss,
)
from lofop.models.head import HeadOutputs  # noqa: E402

TARGETS = [i / 10 for i in range(1, 10)]


def best_probability(loss, target):
    """The predicted probability at which ``loss`` is smallest for ``target``."""
    p = torch.linspace(0.001, 0.999, 9981, dtype=torch.float64)
    return float(p[loss(torch.logit(p), torch.full_like(p, target)).argmin()])


@pytest.mark.parametrize("target", TARGETS)
def test_quality_focal_loss_is_smallest_at_the_target(target):
    assert best_probability(quality_focal_loss, target) == pytest.approx(target, abs=2e-4)


def test_quality_focal_loss_ends_are_plain_focal_modulation():
    logits = torch.linspace(-6, 6, 13)
    for target in (0.0, 1.0):  # without the focal loss's alpha
        hard = torch.full_like(logits, target)
        alpha = 0.25 if target else 0.75
        assert torch.allclose(quality_focal_loss(logits, hard) * alpha,
                              sigmoid_focal_loss(logits, hard))


class Fixed:
    """Gives location 5 to the first box with a chosen class target."""

    def __init__(self, target, **attributes):
        self.target = target
        self.__dict__.update(attributes)

    def assign(self, points, strides, scores, boxes, gt_boxes, gt_labels):
        assigned = torch.full((points.shape[0],), -1, dtype=torch.long)
        value = torch.zeros(points.shape[0])
        if len(gt_boxes):
            assigned[5], value[5] = 0, self.target
        return assigned, value.clone(), value


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Detector("lofop-n", num_classes=1, image_size=64, device="cpu").model.train()


def class_loss(model, assigner, logit, objects=1):
    """``cls`` of one head branch whose class logits are all ``logit``, and its gradient."""
    images = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        outputs = model.head(model._features(images), branch="one_to_one")
    cls = [torch.full_like(level, logit).requires_grad_() for level in outputs[0]]
    made = HeadOutputs(cls, outputs[1], outputs[2], outputs.box_logits)
    target = {"boxes": torch.tensor([[4.0, 4.0, 40.0, 40.0]])[:objects],
              "labels": torch.tensor([0])[:objects]}
    losses, _ = model._branch_losses(made, images, [target], assigner)
    grads = torch.cat([g.flatten() for g in torch.autograd.grad(losses["cls"], cls)])
    return losses["cls"].detach(), grads


@pytest.mark.parametrize("target", TARGETS)
def test_detector_settles_a_soft_target_at_its_value(model, target):
    """No pull at the target, and a pull towards it from both sides."""
    at = float(torch.logit(torch.tensor(target)))
    pull = [float(class_loss(model, Fixed(target), at + shift)[1][5]) for shift in (-0.5, 0, 0.5)]
    assert pull[1] == pytest.approx(0.0, abs=1e-5)
    assert pull[0] < 0 < pull[2]


def test_the_shipped_one_to_one_branch_has_soft_targets(model):
    assert isinstance(model.one_to_one_assigner, OneToOneAssigner)
    assert model.one_to_one_assigner.soft_labels and not model.assigner.soft_labels


@pytest.mark.parametrize("assigner", [
    DynamicTopKAssigner(), TaskAlignedAssigner(soft_labels=False),
    OneToOneAssigner(soft_labels=False), Fixed(1.0, soft_labels=False),
])
@pytest.mark.parametrize("objects", [0, 1])
def test_hard_targets_keep_the_focal_loss(model, assigner, objects):
    value, _ = class_loss(model, assigner, -1.0, objects)
    count = 84  # 8x8 + 4x4 + 2x2 locations
    logits = torch.full((count,), -1.0)
    background = sigmoid_focal_loss(logits, torch.zeros(count))[0]
    positive = sigmoid_focal_loss(logits, torch.ones(count))[0]
    # cls = (P positives + (N - P) background) / max(P, 1); solve for a whole P.
    counts = [p for p in range(count + 1) if torch.isclose(
        (p * positive + (count - p) * background) / max(p, 1), value, rtol=1e-5)]
    assert counts and (counts == [0]) == (objects == 0)


def test_images_without_objects_use_the_same_background_loss(model):
    """An image without objects must not switch the branch back to the focal loss."""
    value, _ = class_loss(model, OneToOneAssigner(), -1.0, objects=0)
    expected = quality_focal_loss(torch.full((84,), -1.0), torch.zeros(84)).sum()
    assert float(value) == pytest.approx(float(expected), rel=1e-5)
