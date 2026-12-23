"""TaskAlignedAssigner: positives ranked by score ** alpha * iou ** beta."""

import pytest

torch = pytest.importorskip("torch")

from lofop.models.assigner import DynamicTopKAssigner, TaskAlignedAssigner  # noqa: E402
from lofop.models.losses import pairwise_iou  # noqa: E402

STRIDE = 8


def grid(size=64, stride=STRIDE):
    """Location centres of one pyramid level, row-major, and their strides."""
    centres = torch.arange(stride / 2, size, stride)
    ys, xs = torch.meshgrid(centres, centres, indexing="ij")
    points = torch.stack([xs.flatten(), ys.flatten()], dim=1)
    return points, torch.full((points.shape[0],), float(stride))


def boxes_around(points, half=6.0):
    """A predicted box centred on every location."""
    return torch.cat([points - half, points + half], dim=1)


def index_of(points, x, y):
    return int(((points[:, 0] == x) & (points[:, 1] == y)).nonzero())


class TestTargetMatching:
    @staticmethod
    def test_each_box_takes_its_top_k_by_alignment_metric():
        points, strides = grid()
        gt = torch.tensor([[0.0, 0.0, 32.0, 32.0]])
        labels = torch.tensor([1])
        torch.manual_seed(0)
        scores = torch.rand(points.shape[0], 3)
        pred = boxes_around(points, half=10.0)
        assigner = TaskAlignedAssigner(top_k=4, alpha=1.0, beta=6.0)
        assigned, iou_targets, alignment = assigner.assign(points, strides, scores, pred, gt,
                                                           labels)

        inside = (points[:, 0] <= 32) & (points[:, 1] <= 32)
        ious = pairwise_iou(pred, gt)[:, 0]
        metric = scores[:, 1] * ious ** 6
        expected = set(torch.where(inside, metric, torch.full_like(metric, -1))
                       .topk(4).indices.tolist())
        assert set((assigned == 0).nonzero().flatten().tolist()) == expected
        assert (assigned[~inside] == -1).all()
        positive = assigned >= 0
        assert torch.allclose(iou_targets[positive], ious[positive])
        assert (iou_targets[~positive] == 0).all() and (alignment[~positive] == 0).all()

    @staticmethod
    def test_iou_outweighs_score_at_beta_six():
        points, strides = grid()
        gt = torch.tensor([[16.0, 16.0, 48.0, 48.0]])
        labels = torch.tensor([0])
        pred = boxes_around(points, half=2.0)            # poor boxes everywhere
        scores = torch.full((points.shape[0], 1), 0.1)
        confident = index_of(points, 20, 20)               # sure of the class, bad box
        tight = index_of(points, 44, 44)                   # unsure of the class, exact box
        scores[confident] = 0.95
        pred[tight] = gt[0]
        assigned, _, _ = TaskAlignedAssigner(top_k=1).assign(points, strides, scores, pred, gt,
                                                             labels)
        assert assigned[tight] == 0 and assigned[confident] == -1

    @staticmethod
    def test_shared_location_goes_to_the_best_overlapping_box():
        points, strides = grid()
        gt = torch.tensor([[0.0, 0.0, 40.0, 40.0], [8.0, 8.0, 48.0, 48.0]])
        labels = torch.tensor([0, 0])
        scores = torch.full((points.shape[0], 1), 0.5)
        pred = boxes_around(points)
        shared = index_of(points, 28, 28)                  # inside both boxes
        pred[shared] = torch.tensor([9.0, 9.0, 47.0, 47.0])  # hugs the second box
        assigned, iou_targets, _ = TaskAlignedAssigner(top_k=64).assign(
            points, strides, scores, pred, gt, labels)
        assert assigned[shared] == 1
        assert iou_targets[shared] == pytest.approx(pairwise_iou(pred[shared:shared + 1],
                                                                 gt[1:])[0, 0].item())

    @staticmethod
    def test_ties_at_initialization_go_to_the_box_centre():
        points, strides = grid()
        gt = torch.tensor([[8.0, 8.0, 56.0, 56.0]])        # centre (32, 32)
        pred = torch.zeros(points.shape[0], 4)              # no overlap anywhere yet
        scores = torch.full((points.shape[0], 1), 0.01)
        assigned, _, _ = TaskAlignedAssigner(top_k=4).assign(points, strides, scores, pred, gt,
                                                             torch.tensor([0]))
        chosen = points[assigned == 0]
        assert set(map(tuple, chosen.tolist())) == {(28.0, 28.0), (36.0, 28.0), (28.0, 36.0),
                                                    (36.0, 36.0)}

    @staticmethod
    def test_box_smaller_than_the_stride_gets_the_nearest_location():
        points, strides = grid()
        gt = torch.tensor([[13.0, 13.0, 14.0, 14.0]])       # no location centre inside
        assigned, _, _ = TaskAlignedAssigner().assign(points, strides,
                                                      torch.rand(points.shape[0], 1),
                                                      boxes_around(points), gt,
                                                      torch.tensor([0]))
        assert (assigned == 0).nonzero().flatten().tolist() == [index_of(points, 12, 12)]

    @staticmethod
    def test_center_radius_limits_candidates():
        points, strides = grid()
        gt = torch.tensor([[0.0, 0.0, 64.0, 64.0]])
        assigned, _, _ = TaskAlignedAssigner(top_k=64, center_radius=1.0).assign(
            points, strides, torch.rand(points.shape[0], 1), boxes_around(points), gt,
            torch.tensor([0]))
        chosen = points[assigned == 0]
        assert ((chosen - 32).abs() <= STRIDE).all() and len(chosen) == 4

    @staticmethod
    def test_no_ground_truth():
        points, strides = grid()
        assigned, iou_targets, alignment = TaskAlignedAssigner().assign(
            points, strides, torch.rand(points.shape[0], 2), boxes_around(points),
            torch.zeros(0, 4), torch.zeros(0, dtype=torch.long))
        assert (assigned == -1).all() and not iou_targets.any() and not alignment.any()


class TestSoftLabels:
    @staticmethod
    def test_alignment_is_normalized_to_each_boxes_best_iou():
        points, strides = grid()
        gt = torch.tensor([[0.0, 0.0, 32.0, 32.0], [32.0, 32.0, 64.0, 64.0]])
        torch.manual_seed(1)
        scores = torch.rand(points.shape[0], 2)
        pred = boxes_around(points, half=12.0)
        assigned, iou_targets, alignment = TaskAlignedAssigner(top_k=5).assign(
            points, strides, scores, pred, gt, torch.tensor([0, 1]))
        for box in range(2):
            mine = assigned == box
            assert mine.any()
            assert alignment[mine].max().item() == pytest.approx(iou_targets[mine].max().item())
            assert ((alignment[mine] >= 0) & (alignment[mine] <= 1)).all()

    @staticmethod
    def test_hard_labels():
        points, strides = grid()
        assigned, _, alignment = TaskAlignedAssigner(soft_labels=False).assign(
            points, strides, torch.rand(points.shape[0], 1), boxes_around(points),
            torch.tensor([[0.0, 0.0, 32.0, 32.0]]), torch.tensor([0]))
        assert (alignment[assigned >= 0] == 1).all() and (alignment[assigned < 0] == 0).all()

    @staticmethod
    def test_rejects_bad_top_k():
        with pytest.raises(ValueError):
            TaskAlignedAssigner(top_k=0)


class TestDetectorWiring:
    @staticmethod
    def test_registry_and_v2_default():
        from lofop import Detector
        from lofop.registries import HUB

        built = HUB.build({"type": "assigner/TaskAlignedAssigner", "top_k": 7})
        assert isinstance(built, TaskAlignedAssigner) and built.top_k == 7
        assert isinstance(Detector("lofop-n", num_classes=2, device="cpu").model.assigner,
                          TaskAlignedAssigner)
        assert isinstance(Detector("lofop-n-v1", num_classes=2, device="cpu").model.assigner,
                          DynamicTopKAssigner)

    @staticmethod
    def test_alignment_becomes_the_classification_target(monkeypatch):
        import lofop.models.detector as detector_module
        from lofop import Detector

        det = Detector("lofop-n", num_classes=2, image_size=64, device="cpu")
        seen = []
        original = detector_module.quality_focal_loss  # the loss of soft targets

        def spy(logits, targets, **kwargs):
            seen.append(targets.detach().clone())
            return original(logits, targets, **kwargs)

        class Fixed:
            @staticmethod
            def assign(points, strides, scores, boxes, gt_boxes, gt_labels):
                assigned = torch.full((points.shape[0],), -1, dtype=torch.long)
                assigned[:3] = 0
                alignment = torch.zeros(points.shape[0])
                alignment[:3] = torch.tensor([0.9, 0.5, 0.1])
                return assigned, alignment.clone(), alignment

        monkeypatch.setattr(detector_module, "quality_focal_loss", spy)
        det.model.assigner = Fixed()
        det.model.train()
        targets = [{"boxes": torch.tensor([[4.0, 4.0, 40.0, 40.0]]), "labels": torch.tensor([1])}]
        losses = det.model.compute_losses(torch.rand(1, 3, 64, 64), targets)
        losses["total"].backward()
        # One-to-many branch first; lofop-n's NMS-free head then scores its
        # one-to-one branch with its own assigner.
        cls_targets, one_to_one_targets = seen
        assert int((one_to_one_targets > 0).sum()) == 1
        assert cls_targets[:3, 1].tolist() == pytest.approx([0.9, 0.5, 0.1])
        assert cls_targets[3:].sum() == 0 and cls_targets[:, 0].sum() == 0

    @staticmethod
    def test_task_aligned_training_step_runs_on_every_v2_task():
        from lofop import Detector

        for variant in ("lofop-n", "lofop-seg", "lofop-pos"):
            det = Detector(variant, num_classes=1, image_size=64, device="cpu")
            det.model.train()
            target = {"boxes": torch.tensor([[8.0, 8.0, 40.0, 48.0]]),
                      "labels": torch.tensor([0])}
            if variant == "lofop-seg":
                target["masks"] = torch.zeros(1, 64, 64, dtype=torch.bool)
                target["masks"][0, 8:48, 8:40] = True
            if variant == "lofop-pos":
                target["keypoints"] = torch.rand(1, 17, 3) * 40
            losses = det.model.compute_losses(torch.rand(1, 3, 64, 64), [target])
            assert torch.isfinite(losses["total"])
            losses["total"].backward()
