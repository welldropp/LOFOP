"""A batch without objects must still give every trainable parameter a gradient.

DistributedDataParallel fails on the step after one that left a parameter
unused, so a single image batch without objects used to end a multi-GPU run.
``tests/training/test_scaling.py`` runs the real thing with two processes.
"""

import pytest

torch = pytest.importorskip("torch")

from lofop import Detector  # noqa: E402
from lofop.models.losses import connected_zero  # noqa: E402

MODELS = ["lofop-n", "lofop-n-v1", "lofop-n-v21", "lofop-mb-n", "lofop-seg", "lofop-seg-v21",
          "lofop-pos", "lf-detr-n", "lf-detr-n-v21", "lf-detr-seg", "lofop-q-n"]


def make_target(model, name, objects, *, labelled=True):
    """Targets of one 64 px image with ``objects`` (0 or 1) objects."""
    target = {"boxes": torch.tensor([[8.0, 8.0, 40.0, 48.0]])[:objects],
              "labels": torch.tensor([1])[:objects]}
    if hasattr(model, "mask_head"):
        target["masks"] = torch.ones(objects, 16, 16)
    if hasattr(model, "keypoint_head"):
        points = torch.full((objects, model.keypoint_head.num_keypoints, 3), 20.0)
        points[..., 2] = 2.0
        target["keypoints"] = points if labelled else points * 0.0
    return target


def without_gradient(model, targets):
    model.zero_grad(set_to_none=True)
    losses = model.compute_losses(torch.rand(len(targets), 3, 64, 64), targets)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()
    return [name for name, p in model.named_parameters() if p.requires_grad and p.grad is None]


@pytest.fixture(scope="module", params=MODELS)
def named_model(request):
    torch.manual_seed(0)
    return request.param, Detector(request.param, num_classes=2, image_size=64,
                                   device="cpu").model.train()


def test_every_parameter_gets_a_gradient_without_objects(named_model):
    name, model = named_model
    assert without_gradient(model, [make_target(model, name, 1)] * 2) == []
    assert without_gradient(model, [make_target(model, name, 0)] * 2) == []


def test_empty_batch_terms_are_exactly_zero(named_model):
    name, model = named_model
    losses = model.compute_losses(torch.rand(2, 3, 64, 64), [make_target(model, name, 0)] * 2)
    for key in ("box", "o2o_box", "dfl", "giou", "mask", "o2o_mask", "kpt", "o2o_kpt"):
        assert losses.get(key, torch.zeros(())).item() == 0.0, key


def test_pose_objects_without_labelled_keypoints():
    model = Detector("lofop-pos", num_classes=2, image_size=64, device="cpu").model.train()
    target = make_target(model, "lofop-pos", 1, labelled=False)
    assert without_gradient(model, [target] * 2) == []


def test_connected_zero_survives_overflow():
    values = torch.tensor([1.0, float("inf"), float("nan")], requires_grad=True)
    zero = connected_zero(values)
    zero.backward()
    assert zero.item() == 0.0 and values.grad.tolist() == [0.0, 0.0, 0.0]
