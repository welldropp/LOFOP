"""NMS-free CNN models: consistent dual assignment in ApexHead.

Covers the one-to-one branch (built, run, supervised), the one-to-one
assigner, the zero-NMS top-k decode, the default decode with NMS, the exported
``output_format: query`` graph (PyTorch vs lofop.runtime; the C++ leg lives in
tests/test_cross_path_parity.py), loading weights saved without the branch,
and the PyTorch-first conveniences (compile, half) on these models.
"""

from __future__ import annotations

import logging

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from PIL import Image  # noqa: E402

import lofop.models.detector as detector_module  # noqa: E402
from lofop import LOFOP, Detector  # noqa: E402
from lofop.core.exceptions import LofopError, ModelError  # noqa: E402
from lofop.models import (  # noqa: E402
    ApexHead,
    DynamicTopKAssigner,
    HeadOutputs,
    LofopDetect,
    OneToOneAssigner,
    OneToOneBranch,
    TaskAlignedAssigner,
)
from lofop.models.losses import pairwise_iou  # noqa: E402

NMS_FREE_VARIANTS = ["lofop-n", "lofop-s", "lofop-m", "lofop-ex", "lofop-mb-n", "lofop-mb-s"]
TASK_VARIANTS = ["lofop-seg", "lofop-s-seg", "lofop-ex-seg",
                 "lofop-pos", "lofop-s-pose", "lofop-ex-pose"]
SIZE = 64


def tiny(name="lofop-n", **kwargs):
    torch.manual_seed(0)
    return Detector(name, num_classes=3, image_size=SIZE, device="cpu", **kwargs)


def free(name="lofop-n"):
    """A tiny model that decodes without NMS."""
    return tiny(name, nms_mode="one_to_one")


def targets():
    return [
        {"boxes": torch.tensor([[8.0, 8.0, 40.0, 40.0], [30.0, 20.0, 60.0, 50.0]]),
         "labels": torch.tensor([0, 2])},
        {"boxes": torch.tensor([[5.0, 5.0, 20.0, 30.0]]), "labels": torch.tensor([1])},
    ]


def picture(width=72, height=48, seed=1):
    pixels = (np.random.RandomState(seed).rand(height, width, 3) * 255).astype("uint8")
    return Image.fromarray(pixels)


def grad_sum(module):
    return sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None)


# -- configs ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", NMS_FREE_VARIANTS)
def test_cnn_detect_variants_have_both_branches_and_default_to_nms(name):
    model = Detector(name, num_classes=80, device="cpu").model
    assert model.head.nms_free and isinstance(model.head.one_to_one, OneToOneBranch)
    assert isinstance(model.one_to_one_assigner, OneToOneAssigner)
    assert model.nms_mode == "greedy" and not model.nms_free
    model.nms_mode = "one_to_one"
    assert model.nms_free


@pytest.mark.parametrize("name", TASK_VARIANTS)
def test_segmentation_and_pose_have_both_branches_and_default_to_nms(name):
    model = Detector(name, num_classes=3, device="cpu").model
    assert model.head.nms_free and model.nms_mode == "greedy"
    assert (model.mask_head if "seg" in name else model.keypoint_head).one_to_one
    assert Detector(name, num_classes=3, device="cpu", nms_mode="one_to_one").model.nms_free


@pytest.mark.parametrize("name", ["lofop-n-v1", "lofop-s-v1", "lofop-n-seg-v1",
                                  "lofop-n-pose-v1"])
def test_other_cnn_variants_keep_the_single_branch_head(name):
    model = Detector(name, num_classes=3, device="cpu").model
    assert not model.head.nms_free and not hasattr(model.head, "one_to_one")
    assert model.nms_mode == "greedy" and model.one_to_one_assigner is None


def test_one_to_one_assigner_is_consistent_with_the_one_to_many_assigner():
    model = tiny().model
    many, one = model.assigner, model.one_to_one_assigner
    assert isinstance(many, TaskAlignedAssigner)
    assert (one.alpha, one.beta, one.center_radius) == (
        many.alpha, many.beta, many.center_radius)
    # Soft (IoU) class targets for the one-to-one branch, whatever the
    # one-to-many branch trains with (the configs give it hard targets).
    assert one.soft_labels and not many.soft_labels
    assert not OneToOneAssigner.consistent_with(many, soft_labels=False).soft_labels
    v1 = OneToOneAssigner.consistent_with(DynamicTopKAssigner())
    assert (v1.alpha, v1.beta, v1.center_radius) == (1.0, 6.0, DynamicTopKAssigner().center_radius)


def test_inference_parameters_leave_out_the_training_only_branch():
    model = free().model
    total = sum(p.numel() for p in model.parameters())
    inference = sum(p.numel() for p in model.inference_parameters())
    one_to_many = sum(p.numel() for p in model.head.branch_parameters("one_to_many"))
    one_to_one = sum(p.numel() for p in model.head.one_to_one.parameters())
    assert one_to_many == one_to_one > 0
    assert inference == total - one_to_many
    used = {id(p) for p in model.inference_parameters()}
    assert used >= {id(p) for p in model.head.one_to_one.parameters()}
    model.nms_mode = "greedy"  # NMS decodes the one-to-many branch instead
    assert sum(p.numel() for p in model.inference_parameters()) == total - one_to_one
    used = {id(p) for p in model.inference_parameters()}
    assert not used & {id(p) for p in model.head.one_to_one.parameters()}


# -- the head ---------------------------------------------------------------------------


def test_head_runs_both_branches_in_training_and_one_to_one_in_eval():
    head = ApexHead(num_classes=3, width=16, reg_max=4, nms_free=True)
    features = [torch.rand(2, 16, s, s) for s in (8, 4, 2)]
    head.train()
    outputs = head(features)
    assert isinstance(outputs, HeadOutputs) and isinstance(outputs.one_to_one, HeadOutputs)
    assert outputs.one_to_one.one_to_one is None
    assert [t.shape for t in outputs[0]] == [t.shape for t in outputs.one_to_one[0]]
    head.eval()
    calls = []
    head.cls_tower.register_forward_hook(lambda *_: calls.append("many"))
    head.one_to_one.cls_tower.register_forward_hook(lambda *_: calls.append("one"))
    evaluated = head(features)
    assert evaluated.one_to_one is None and set(calls) == {"one"}  # one-to-one only
    assert torch.equal(evaluated[0][0], head(features, branch="one_to_one")[0][0])
    calls.clear()
    head(features, branch="one_to_many")
    assert set(calls) == {"many"}


def test_head_without_the_branch_is_unchanged_and_refuses_one_to_one():
    torch.manual_seed(0)
    plain = ApexHead(num_classes=3, width=16, reg_max=4)
    torch.manual_seed(0)
    dual = ApexHead(num_classes=3, width=16, reg_max=4, nms_free=True)
    # The one-to-many weights draw the same random numbers either way.
    for name, value in plain.state_dict().items():
        assert torch.equal(value, dual.state_dict()[name])
    features = [torch.rand(1, 16, s, s) for s in (8, 4, 2)]
    plain.train()
    assert plain(features).one_to_one is None
    for branch in ("one_to_one", "both"):
        with pytest.raises(ModelError, match="no one-to-one branch"):
            plain(features, branch=branch)
    with pytest.raises(ModelError, match="Unknown head branch"):
        dual(features, branch="sideways")
    assert list(plain.branch_parameters("one_to_one")) == []


def test_v1_style_head_gets_its_own_scales_in_the_one_to_one_branch():
    head = ApexHead(num_classes=2, width=16, reg_max=0, nms_free=True).eval()
    assert head.one_to_one.scales.shape == (3,)
    outputs = head([torch.rand(1, 16, s, s) for s in (8, 4, 2)])
    assert outputs.box_logits is None and (outputs[1][0] >= 0).all()


# -- the one-to-one assigner -----------------------------------------------------------


def grid(side=8, stride=8):
    ys, xs = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    points = torch.stack([xs.reshape(-1), ys.reshape(-1)], 1).float() * stride + stride / 2
    return points, torch.full((points.shape[0],), float(stride))


def test_one_to_one_assigner_gives_each_box_exactly_one_location():
    points, strides = grid()
    gt = torch.tensor([[0.0, 0.0, 30.0, 30.0], [32.0, 32.0, 64.0, 64.0], [10.0, 40.0, 20.0, 60.0]])
    labels = torch.tensor([0, 1, 1])
    scores = torch.rand(points.shape[0], 2)
    boxes = torch.cat([points - 6.0, points + 6.0], 1)
    assigned, ious, alignment = OneToOneAssigner(soft_labels=False).assign(
        points, strides, scores, boxes, gt, labels)
    positive = assigned >= 0
    assert sorted(assigned[positive].tolist()) == [0, 1, 2]  # one location per box
    assert (alignment[positive] == 1.0).all() and (alignment[~positive] == 0).all()
    assert (ious[~positive] == 0).all()
    # The chosen location is the box's best by the task-aligned metric.
    for box in range(3):
        location = int((assigned == box).nonzero())
        x, y = points[location]
        assert gt[box, 0] <= x <= gt[box, 2] and gt[box, 1] <= y <= gt[box, 3]


def test_one_to_one_assigner_settles_contested_locations_optimally():
    points = torch.tensor([[10.0, 10.0], [20.0, 10.0], [30.0, 10.0]])
    strides = torch.full((3,), 8.0)
    gt = torch.tensor([[0.0, 0.0, 25.0, 20.0], [5.0, 0.0, 40.0, 20.0]])
    labels = torch.tensor([0, 0])
    scores = torch.tensor([[0.8], [0.9], [0.3]])
    boxes = torch.tensor([[0.0, 0.0, 25.0, 20.0], [0.0, 0.0, 28.0, 20.0], [5.0, 0.0, 40.0, 20.0]])
    assigned, _, _ = OneToOneAssigner(beta=1.0, candidates=3).assign(
        points, strides, scores, boxes, gt, labels)
    metric = scores.expand(3, 2) * pairwise_iou(boxes, gt).clamp(min=0)
    metric[2, 0] = 0.0  # location 2 lies outside box 0: not a candidate
    # Both boxes want location 1, and box 0 wants it most: taking the best
    # pair first would leave box 1 with location 0 -- not the optimum.
    assert int(metric[:, 0].argmax()) == int(metric[:, 1].argmax()) == 1
    assert float(metric[1, 0]) > float(metric[1, 1])
    totals = {(a, b): float(metric[a, 0] + metric[b, 1])
              for a in range(3) for b in range(3) if a != b}
    best = max(totals, key=totals.get)
    assert best == (0, 1) and totals[best] > totals[(1, 0)]
    assert int(assigned[0]) == 0 and int(assigned[1]) == 1 and int(assigned[2]) == -1


def test_one_to_one_assigner_edge_cases():
    points, strides = grid(side=4)
    empty = OneToOneAssigner().assign(points, strides, torch.rand(16, 2),
                                      torch.rand(16, 4), torch.zeros((0, 4)),
                                      torch.zeros(0, dtype=torch.long))
    assert (empty[0] == -1).all()
    tiny_box = torch.tensor([[13.0, 13.0, 14.0, 14.0]])  # smaller than the stride
    assigned, _, _ = OneToOneAssigner().assign(points, strides, torch.rand(16, 2),
                                               torch.rand(16, 4) * 30, tiny_box,
                                               torch.tensor([1]))
    assert int((assigned >= 0).sum()) == 1
    with pytest.raises(ValueError):
        OneToOneAssigner(candidates=0)


# -- training ---------------------------------------------------------------------------


def test_training_sums_both_branches_losses():
    model = tiny().model.train()
    losses = model.compute_losses(torch.rand(2, 3, SIZE, SIZE), targets())
    for key in ("cls", "box", "quality", "dfl"):
        assert torch.isfinite(losses[key]) and torch.isfinite(losses[f"o2o_{key}"])
    parts = sum(value for key, value in losses.items() if key != "total")
    assert torch.allclose(losses["total"], parts)


def test_losses_cover_both_branches_in_eval_mode_too():
    model = tiny().model.eval()  # e.g. a validation loss
    losses = model.compute_losses(torch.rand(2, 3, SIZE, SIZE), targets())
    assert {"cls", "o2o_cls", "o2o_box"} <= set(losses)
    with pytest.raises(ModelError, match="no one-to-one branch"):
        tiny("lofop-n-v1").model.head([torch.rand(1, 64, s, s) for s in (8, 4, 2)],
                                      branch="both")


def test_dual_assignment_gradients():
    model = tiny().model.train()
    images = torch.rand(2, 3, SIZE, SIZE)
    losses = model.compute_losses(images, targets())
    losses["total"].backward()
    for module in (model.backbone, model.neck, model.head.cls_tower, model.head.box_pred,
                   model.head.one_to_one.cls_tower, model.head.one_to_one.box_pred,
                   model.head.one_to_one.quality_pred):
        assert grad_sum(module) > 0
    # The one-to-one terms train their own branch only: the one-to-many
    # branch alone shapes the shared backbone and neck.
    model.zero_grad()
    losses = model.compute_losses(images, targets())
    sum(v for k, v in losses.items() if k.startswith("o2o_")).backward()
    assert grad_sum(model.head.one_to_one) > 0
    assert grad_sum(model.backbone) == 0 and grad_sum(model.neck) == 0
    assert grad_sum(model.head.cls_tower) == 0
    # ... and the one-to-many terms never reach the one-to-one branch.
    model.zero_grad()
    losses = model.compute_losses(images, targets())
    sum(v for k, v in losses.items() if k in ("cls", "box", "quality", "dfl")).backward()
    assert grad_sum(model.head.one_to_one) == 0 and grad_sum(model.backbone) > 0


def test_one_to_one_assigner_supervises_one_location_per_box(monkeypatch):
    model = tiny().model.train()
    seen = []
    original = model.one_to_one_assigner.assign

    def spy(*args):
        result = original(*args)
        seen.append((int((result[0] >= 0).sum()), int(args[4].shape[0])))
        return result

    monkeypatch.setattr(model.one_to_one_assigner, "assign", spy)
    model.compute_losses(torch.rand(2, 3, SIZE, SIZE), targets())
    assert seen == [(2, 2), (1, 1)]


@pytest.mark.parametrize("mode", ["one_to_one", "greedy"])
def test_detector_trains_and_reloads_in_its_decode_mode(tmp_path, mode):
    from lofop.data.synthetic import generate_shapes_dataset

    data = generate_shapes_dataset(tmp_path / "shapes", num_images=8, image_size=SIZE, seed=3)
    model = tiny(nms_mode=mode)
    metrics = model.train(train_data=data, val_data=data, epochs=1, batch_size=4, workers=0,
                          checkpoint_dir=tmp_path / "run", device="cpu")
    assert 0.0 <= metrics.map50 <= 1.0
    again = LOFOP(tmp_path / "run" / "best.pt", device="cpu")
    assert again.model.head.nms_free and again.model.nms_mode == mode
    other = LOFOP(tmp_path / "run" / "best.pt", device="cpu", nms_mode="soft")
    assert other.model.nms_mode == "soft"  # the caller still decides


def test_a_checkpoint_remembers_a_mode_set_on_the_model(tmp_path):
    model = tiny()
    model.model.nms_mode = "one_to_one"
    again = LOFOP(model.save(tmp_path / "free.pt"), device="cpu")
    assert again.model.nms_mode == "one_to_one"
    model.model.nms_mode = "greedy"
    assert LOFOP(model.save(tmp_path / "nms.pt"), device="cpu").model.nms_mode == "greedy"


def test_a_checkpoint_that_names_no_mode_decodes_with_nms(tmp_path):
    """LOFOP 1.3.2 wrote none: its models follow the default."""
    path = tiny().save(tmp_path / "old.pt")
    checkpoint = torch.load(path, weights_only=False)
    del checkpoint["lofop"]["config"]["model"]["nms_mode"]
    torch.save(checkpoint, path)
    assert LOFOP(path, device="cpu").model.nms_mode == "greedy"


# -- zero-NMS inference -----------------------------------------------------------------


def no_suppression(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("NMS ran")

    monkeypatch.setattr(detector_module, "nms", refuse)
    monkeypatch.setattr(detector_module, "soft_nms", refuse)


def test_inference_is_top_k_of_the_one_to_one_branch_with_no_nms(monkeypatch):
    no_suppression(monkeypatch)
    model = free().model.eval()
    model.score_threshold, model.max_detections = 0.05, 7
    images = torch.rand(2, 3, SIZE, SIZE)
    results = model.predict(images)
    with torch.no_grad():
        cls_out, box_out, quality_out = model.head(model._features(images), branch="one_to_one")
        points, _ = model.head.level_points(cls_out)
        cls, box, quality = model._flatten(cls_out, box_out, quality_out)
        scores = (cls.sigmoid() * quality.sigmoid().unsqueeze(-1)).sqrt()
    for index, result in enumerate(results):
        best, labels = scores[index].max(dim=1)
        expected = [i for i in best.argsort(descending=True, stable=True).tolist()
                    if best[i] >= 0.05][:7]
        assert len(result["scores"]) == len(expected) <= 7
        assert torch.equal(result["scores"], best[expected])
        assert torch.equal(result["labels"], labels[expected])
        assert torch.equal(result["boxes"], model.head.decode_boxes(points[expected],
                                                                    box[index][expected]))
        assert (result["scores"][:-1] >= result["scores"][1:]).all()


def test_threshold_and_cap(monkeypatch):
    no_suppression(monkeypatch)
    model = free().model.eval()
    images = torch.rand(1, 3, SIZE, SIZE)
    model.score_threshold, model.max_detections = 0.0, 0
    everything = model.predict(images)[0]
    assert len(everything["scores"]) == 8 * 8 + 4 * 4 + 2 * 2  # every location
    model.max_detections = 5
    assert len(model.predict(images)[0]["scores"]) == 5
    model.score_threshold = 1.0
    assert len(model.predict(images)[0]["scores"]) == 0


def test_predict_in_training_mode_still_decodes_one_to_one(monkeypatch):
    no_suppression(monkeypatch)
    model = free().model
    model.score_threshold = 0.0
    images = torch.rand(1, 3, SIZE, SIZE)
    model.eval()
    expected = model.predict(images)[0]
    model.train()
    for module in model.modules():  # freeze batch-norm statistics updates
        if isinstance(module, torch.nn.BatchNorm2d):
            module.eval()
    got = model.predict(images)[0]
    assert torch.allclose(got["scores"], expected["scores"])


@pytest.mark.parametrize("options", [{}, {"nms_mode": "greedy"}], ids=["default", "greedy"])
def test_the_default_decodes_the_one_to_many_branch_with_nms(monkeypatch, options):
    calls = []
    original = detector_module.nms
    monkeypatch.setattr(detector_module, "nms",
                        lambda *a, **k: calls.append(1) or original(*a, **k))
    model = tiny(**options).model.eval()
    model.score_threshold = 0.0
    hooks = []
    model.head.cls_tower.register_forward_hook(lambda *_: hooks.append("many"))
    model.head.one_to_one.cls_tower.register_forward_hook(lambda *_: hooks.append("one"))
    model.predict(torch.rand(1, 3, SIZE, SIZE))
    assert calls and set(hooks) == {"many"}


def test_nms_mode_validation():
    model = tiny().model
    for mode in ("greedy", "soft", "free", "one_to_one"):
        model.nms_mode = mode
    with pytest.raises(ModelError, match="Unknown nms_mode"):
        model.nms_mode = "none"
    plain = tiny("lofop-n-v1").model
    with pytest.raises(ModelError, match="needs an NMS-free head"):
        plain.nms_mode = "one_to_one"
    with pytest.raises(ModelError, match="needs an NMS-free head"):
        tiny("lofop-n-v1", nms_mode="one_to_one")
    with pytest.raises(ModelError, match="nms_free=True"):
        LofopDetect(model.backbone, model.neck, plain.head,
                    one_to_one_assigner=OneToOneAssigner())


@pytest.mark.parametrize("variant, head", [("n-seg", "mask_head"), ("n-pose", "keypoint_head")])
def test_an_nms_free_task_model_needs_its_one_to_one_tower(variant, head):
    from lofop.sdk import _resolve_model_spec

    cfg = _resolve_model_spec(variant)
    cfg.model[head].one_to_one = False
    with pytest.raises(LofopError, match="nms_free: false"):
        Detector(cfg, num_classes=3, device="cpu")


def pose_targets():
    keypoints = torch.tensor([[[40., 40., 2.], [60., 50., 2.], [50., 80., 0.]],
                              [[90., 90., 2.], [100., 95., 1.], [110., 118., 2.]]])
    return [{"boxes": torch.tensor([[20., 20., 80., 90.], [80., 80., 124., 124.]]),
             "labels": torch.tensor([0, 1]), "keypoints": keypoints}]


@pytest.mark.parametrize("training", [True, False])
def test_pose_trains_both_keypoint_towers(training):
    torch.manual_seed(0)
    model = Detector("lofop-pos", num_classes=2, num_keypoints=3, device="cpu").model
    model.train(training)
    losses = model.compute_losses(torch.rand(1, 3, 128, 128), pose_targets())
    assert {"kpt", "o2o_kpt", "o2o_cls"} <= set(losses)
    parts = [v for k, v in losses.items() if k != "total"]
    torch.testing.assert_close(losses["total"], sum(parts))
    losses["total"].backward()
    for branch in ("one_to_many", "one_to_one"):
        assert all(grad_sum(m) > 0 for m in model.keypoint_head.branch_modules(branch))


def test_the_one_to_one_keypoint_loss_leaves_the_backbone_alone():
    torch.manual_seed(0)
    model = Detector("lofop-pos", num_classes=2, num_keypoints=3, device="cpu").model.train()
    model.compute_losses(torch.rand(1, 3, 128, 128), pose_targets())["o2o_kpt"].backward()
    assert grad_sum(model.backbone) == grad_sum(model.neck) == 0
    assert grad_sum(model.keypoint_head.o2o_offset_pred) > 0


def test_pose_predicts_from_the_tower_its_mode_decodes():
    torch.manual_seed(0)
    model = Detector("lofop-pos", num_classes=2, num_keypoints=3, device="cpu",
                     nms_mode="one_to_one").model.eval()
    model.score_threshold, model.max_detections = 0.0, 5
    x = torch.rand(1, 3, 128, 128)
    before = model.predict(x)[0]["keypoints"]
    assert before.shape == (5, 3, 3)
    with torch.no_grad():
        model.keypoint_head.offset_pred.bias.add_(3.0)       # unused when NMS-free
    torch.testing.assert_close(model.predict(x)[0]["keypoints"], before)
    with torch.no_grad():
        model.keypoint_head.o2o_offset_pred.bias.add_(3.0)
    assert not torch.allclose(model.predict(x)[0]["keypoints"], before)
    used = {id(p) for p in model.inference_parameters()}
    assert not used & {id(p) for p in model.keypoint_head.tower.parameters()}


@pytest.mark.parametrize("name, tower", [("lofop-seg", "mask_head"),
                                         ("lofop-pos", "keypoint_head")])
def test_old_task_weights_load_and_decode_with_nms(name, tower, tmp_path, caplog):
    """A bare state_dict from before seg / pose had the one-to-one branch."""
    model = Detector(name, num_classes=2, device="cpu").model
    old = {k: v for k, v in model.state_dict().items()
           if not k.startswith(("head.one_to_one.", f"{tower}.o2o_"))}
    torch.save(old, tmp_path / "old.pt")
    loaded = Detector(name, num_classes=2, checkpoint=tmp_path / "old.pt", device="cpu")
    assert loaded.model.nms_mode == "greedy"
    loaded.predict(Image.new("RGB", (64, 64)))


# -- export -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = tmp_path_factory.mktemp("nms_free_export")
    model = free()
    model.model.score_threshold, model.model.max_detections = 0.01, 30
    return model, model.export(root / "model.onnx"), root


def test_export_is_a_query_graph_with_the_nms_free_contract(exported):
    pytest.importorskip("onnxruntime")
    from lofop.runtime import Detector as RuntimeDetector

    _, path, _ = exported
    runtime = RuntimeDetector(path)
    assert runtime.output_format == "query" and runtime.metadata["nms_free"] is True
    assert runtime.metadata["box_format"] == "xyxy"
    assert runtime.metadata["score_kind"] == "probabilities"
    assert runtime.max_detections == 30


@pytest.mark.parametrize("shape", [(72, 48), (40, 90), (64, 64)])
def test_torch_and_runtime_agree_with_no_nms(exported, shape, monkeypatch):
    pytest.importorskip("onnxruntime")
    import lofop.runtime.detector as runtime_module

    def refuse(*_args, **_kwargs):
        raise AssertionError("NMS ran")

    monkeypatch.setattr(runtime_module, "select_dense", refuse)
    no_suppression(monkeypatch)
    model, path, _ = exported
    image = picture(*shape)
    ours = model.predict(image, conf=0.01)[0]
    theirs = LOFOP(path).predict(image, conf=0.01)[0]
    assert len(ours) == len(theirs) > 0
    assert list(ours.labels) == list(theirs.labels)
    assert np.abs(np.array(ours.boxes) - np.array(theirs.boxes)).max() < 1e-3
    assert np.abs(np.array(ours.scores) - np.array(theirs.scores)).max() < 1e-5


def test_export_nms_free_flag_picks_the_branch(exported):
    pytest.importorskip("onnxruntime")
    from lofop.runtime import Detector as RuntimeDetector

    model, _, root = exported
    dense = model.export(root / "dense.onnx", nms_free=False)
    assert RuntimeDetector(dense).output_format == "dense"
    assert model.model.nms_mode == "one_to_one"  # restored
    model.model.nms_mode = "greedy"
    try:
        assert RuntimeDetector(model.export(root / "greedy.onnx")).output_format == "dense"
        query = model.export(root / "query.onnx", nms_free=True)
        assert RuntimeDetector(query).output_format == "query"
        assert model.model.nms_mode == "greedy"
    finally:
        model.model.nms_mode = "one_to_one"


def test_the_default_export_is_a_dense_graph_for_nms(tmp_path):
    pytest.importorskip("onnxruntime")
    from lofop.runtime import Detector as RuntimeDetector

    runtime = RuntimeDetector(tiny().export(tmp_path / "model.onnx"))
    assert runtime.output_format == "dense" and not runtime.metadata.get("nms_free")


def test_a_dense_export_follows_the_models_nms_settings(tmp_path):
    """Its NMS runs in the runtime, which must use the model's IoU and cap."""
    pytest.importorskip("onnxruntime")
    model = tiny()
    model.model.nms_iou, model.model.max_detections = 0.3, 12
    path = model.export(tmp_path / "model.onnx")
    ours = model.predict(picture(), conf=0.01)[0]
    theirs = LOFOP(path).predict(picture(), conf=0.01)[0]
    assert 0 < len(ours) <= 12 and list(ours.labels) == list(theirs.labels)
    assert np.abs(np.array(ours.boxes) - np.array(theirs.boxes)).max() < 1e-3
    loose = LOFOP(path, nms_iou=0.95, max_detections=300)  # the caller still decides
    assert (loose.runtime.nms_iou, loose.runtime.max_detections) == (0.95, 300)
    assert len(loose.predict(picture(), conf=0.01)[0]) > len(theirs)


def test_dense_export_matches_torch_greedy(exported):
    pytest.importorskip("onnxruntime")
    model, _, root = exported
    model.model.nms_mode = "greedy"
    try:
        path = model.export(root / "fallback.onnx")
        image = picture()
        ours = model.predict(image, conf=0.01)[0]
        theirs = LOFOP(path).predict(image, conf=0.01)[0]
        assert list(ours.labels) == list(theirs.labels)
        assert np.abs(np.array(ours.scores) - np.array(theirs.scores)).max() < 1e-5
    finally:
        model.model.nms_mode = "one_to_one"


@pytest.mark.torchscript
def test_torchscript_export_carries_the_query_contract(exported):
    import json

    model, _, root = exported
    path = model.export(root / "model.torchscript", format="torchscript")
    files = {"lofop.json": ""}
    torch.jit.load(str(path), _extra_files=files)
    contract = json.loads(files["lofop.json"])
    assert contract["output_format"] == "query" and contract["nms_free"] is True


# -- weights without the branch ------------------------------------------------------------


def test_weights_without_the_one_to_one_branch_load_and_fall_back_to_nms(tmp_path, caplog):
    dual = tiny()
    state = {k: v for k, v in dual.model.state_dict().items()
             if not k.startswith("head.one_to_one.")}
    path = tmp_path / "old.pt"
    torch.save(state, path)
    with caplog.at_level(logging.WARNING):
        loaded = Detector("lofop-n", num_classes=3, image_size=SIZE, device="cpu",
                          checkpoint=path)
    assert loaded.model.nms_mode == "greedy"
    assert "one-to-one" in caplog.text
    for key, value in state.items():
        assert torch.equal(loaded.model.state_dict()[key], value)
    broken = dict(state)
    broken.pop("head.cls_pred.bias")
    torch.save(broken, path)
    with pytest.raises(ModelError, match="do not fit"):
        Detector("lofop-n", num_classes=3, image_size=SIZE, device="cpu", checkpoint=path)


# -- PyTorch-first conveniences ----------------------------------------------------------


@pytest.mark.parametrize("mode", ["one_to_one", "greedy"])
def test_compile_predicts_like_the_uncompiled_model(tmp_path, mode):
    model = tiny(nms_mode=mode)
    image = picture()
    before = model.predict(image, conf=0.0)[0]
    assert model.compile(backend="eager") is model and model.compiled
    assert "compiled" in repr(model)
    after = model.predict(image, conf=0.0)[0]
    assert np.allclose(before.boxes, after.boxes) and np.allclose(before.scores, after.scores)
    assert model.export(tmp_path / "compiled.onnx").is_file()  # export is unaffected
    assert LOFOP(model.save(tmp_path / "compiled.pt"), device="cpu").model.head.nms_free


def test_half_runs_the_nms_free_decode():
    model = free().half()
    result = model.predict(picture(), conf=0.0)[0]
    assert model.dtype == torch.float16 and len(result) > 0
    assert all(isinstance(score, float) for score in result.scores)
    assert model.float().dtype == torch.float32
