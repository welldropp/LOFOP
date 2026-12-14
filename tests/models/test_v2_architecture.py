"""LOFOP-Detect v2: RidgeNetV2, SwiftNetV2, DeltaFusionV2, DFL head, CIoU, fuse."""

import math

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from lofop import Detector  # noqa: E402
from lofop.core.exceptions import ModelError  # noqa: E402
from lofop.models import (  # noqa: E402
    ApexHead,
    DeltaFusion,
    DeltaFusionV2,
    FusedMBConv,
    HeadOutputs,
    LofopDetect,
    NeXtBlock,
    RidgeNet,
    RidgeNetV2,
    ShuffleUnit,
    SwiftNet,
    SwiftNetV2,
    channel_shuffle,
    ciou_loss,
    dfl_loss,
    fuse_conv_bn,
    giou_loss,
    structured_widths,
)
from lofop.models.blocks import SPPF as SPPFBlock  # noqa: E402
from lofop.models.blocks import ConvNormAct, WeightedFuse  # noqa: E402

VARIANTS = ["mb-n", "mb-s", "n", "s", "m", "ex"]
# Parameter targets at 80 classes (what inference runs), pinned to +-10%.
TARGETS = {"mb-n": 0.9e6, "mb-s": 3.4e6, "n": 1.8e6, "s": 5.0e6, "m": 11.0e6, "ex": 22.0e6}
NECK_WIDTH = {"mb-n": 64, "mb-s": 96, "n": 64, "s": 96, "m": 128, "ex": 160}


def warm_batchnorm(model, size=64, steps=3):
    """Give BatchNorm non-trivial running statistics before fusing."""
    model.train()
    with torch.no_grad():
        for _ in range(steps):
            model(torch.rand(2, 3, size, size) * 2 - 0.5)
    model.eval()


def max_relative_diff(a, b):
    return float(((a - b).abs() / (b.abs() + 1.0)).max())


class TestVariants:
    @staticmethod
    @pytest.mark.parametrize("variant", VARIANTS)
    def test_forward_shapes(variant):
        det = Detector(variant, num_classes=5, image_size=64, device="cpu")
        model = det.model
        images = torch.rand(2, 3, 64, 64)
        with torch.no_grad():
            features = model.backbone(images)
            assert [f.shape[-1] for f in features] == [8, 4, 2]
            assert tuple(f.shape[1] for f in features) == tuple(model.backbone.out_channels)
            pyramid = model.neck(features)
            assert [tuple(p.shape) for p in pyramid] == [
                (2, NECK_WIDTH[variant], s, s) for s in (8, 4, 2)
            ]
            outputs = model.head(pyramid)
        assert isinstance(outputs, HeadOutputs)
        cls_out, box_out, quality_out = outputs
        for level, side in enumerate((8, 4, 2)):
            assert cls_out[level].shape == (2, 5, side, side)
            assert box_out[level].shape == (2, 4, side, side)
            assert quality_out[level].shape == (2, 1, side, side)
            assert outputs.box_logits[level].shape == (2, 4 * 17, side, side)
            assert (box_out[level] >= 0).all()

    @staticmethod
    @pytest.mark.parametrize("variant", VARIANTS)
    def test_parameter_budget(variant):
        # The budget is the deployed model's: these variants are NMS-free, and
        # their one-to-many head branch only trains (one more head's worth).
        det = Detector(variant, num_classes=80, device="cpu")
        inference = sum(p.numel() for p in det.model.inference_parameters())
        assert abs(inference - TARGETS[variant]) <= 0.1 * TARGETS[variant]
        branch = sum(p.numel() for p in det.model.head.one_to_one.parameters())
        assert det.num_parameters == inference + branch

    @staticmethod
    @pytest.mark.parametrize("variant", VARIANTS)
    def test_components_and_predict(variant):
        det = Detector(variant, num_classes=3, image_size=64, device="cpu")
        backbone = SwiftNetV2 if variant.startswith("mb") else RidgeNetV2
        assert isinstance(det.model.backbone, backbone)
        assert isinstance(det.model.neck, DeltaFusionV2)
        assert det.model.head.reg_max == 16 and det.model.box_loss == "ciou"
        det.model.score_threshold = 0.0
        [result] = det.model.predict(torch.rand(1, 3, 64, 64))
        assert result["boxes"].shape[1] == 4 and len(result["boxes"]) > 0

    @staticmethod
    def test_size_ordering():
        sizes = [Detector(v, device="cpu").num_parameters for v in ("n", "s", "m", "ex")]
        assert sizes == sorted(sizes)


class TestV1Compatibility:
    @staticmethod
    @pytest.mark.parametrize(("variant", "params", "backbone"), [
        ("n-v1", 1_306_129, RidgeNet), ("s-v1", 3_844_297, RidgeNet),
        ("ex-v1", 20_120_785, RidgeNet), ("mb-n-v1", 885_689, SwiftNet),
        ("mb-s-v1", 3_387_105, SwiftNet),
    ])
    def test_frozen_v1_variants_are_unchanged(variant, params, backbone):
        det = Detector(variant, num_classes=80, device="cpu")
        assert det.num_parameters == params
        assert isinstance(det.model.backbone, backbone)
        assert isinstance(det.model.neck, DeltaFusion)
        assert det.model.head.reg_max == 0 and det.model.box_loss == "giou"

    @staticmethod
    def test_v1_head_state_dict_is_unchanged():
        head = ApexHead(3, 32, num_convs=2)
        keys = set(head.state_dict())
        assert "scales" in keys and head.box_pred.out_channels == 4
        pyramid = [torch.rand(1, 32, s, s) for s in (8, 4, 2)]
        assert head(pyramid).box_logits is None

    @staticmethod
    def test_v1_checkpoint_loads_into_v1_variant(tmp_path):
        source = Detector("n-v1", num_classes=3, device="cpu")
        path = source.save(tmp_path / "old.pt")
        again = Detector("n-v1", num_classes=3, device="cpu", checkpoint=path)
        for a, b in zip(source.model.state_dict().values(), again.model.state_dict().values()):
            assert torch.equal(a, b)

    @staticmethod
    def test_v1_loss_keys_unchanged():
        model = Detector("n-v1", num_classes=3, device="cpu").model.train()
        targets = [{"boxes": torch.tensor([[4.0, 4.0, 40.0, 40.0]]), "labels": torch.tensor([1])}]
        assert set(model.compute_losses(torch.rand(1, 3, 64, 64), targets)) == {
            "cls", "box", "quality", "total",
        }


class TestRidgeNetV2:
    @staticmethod
    def test_structured_widths():
        assert structured_widths(32) == (32, 64, 128, 256)
        assert structured_widths(48, 1.5) == (48, 72, 112, 160)
        with pytest.raises(ModelError):
            structured_widths(0)

    @staticmethod
    def test_layout():
        net = RidgeNetV2(base_width=16, depths=(1, 2, 2, 1))
        assert net.stem.conv.kernel_size == (4, 4) and net.stem.conv.stride == (4, 4)
        assert all(isinstance(b, FusedMBConv) for b in net.stages[0])
        assert all(isinstance(b, FusedMBConv) for b in net.stages[1])
        assert all(isinstance(b, NeXtBlock) for b in list(net.stages[2])[1:])
        assert all(isinstance(b, NeXtBlock) for b in list(net.stages[3])[1:])
        assert net.stages[2][0].conv.kernel_size == (2, 2)  # ConvNeXt-style downsample
        assert net.stages[2][1].spatial.conv.kernel_size == (7, 7)
        out = net(torch.rand(1, 3, 64, 64))
        assert [tuple(f.shape) for f in out] == [(1, 32, 8, 8), (1, 64, 4, 4), (1, 128, 2, 2)]

    @staticmethod
    def test_explicit_widths_and_validation():
        net = RidgeNetV2(widths=(8, 16, 24, 40), depths=(1, 1, 1, 1))
        assert net.out_channels == (16, 24, 40)
        with pytest.raises(ModelError):
            RidgeNetV2(depths=(1, 1, 1))
        with pytest.raises(ModelError):
            RidgeNetV2(depths=(1, 0, 1, 1))

    @staticmethod
    def test_fused_mbconv_residual_rule():
        assert FusedMBConv(16, 16).use_residual
        assert not FusedMBConv(16, 32).use_residual
        assert not FusedMBConv(16, 16, stride=2).use_residual
        single = FusedMBConv(16, 16, expansion=1.0)
        assert isinstance(single.project, nn.Identity)


class TestSwiftNetV2:
    @staticmethod
    def test_channel_shuffle_interleaves_halves():
        x = torch.arange(6.0).reshape(1, 6, 1, 1)
        assert channel_shuffle(x).flatten().tolist() == [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]

    @staticmethod
    def test_shuffle_unit_keeps_half_the_channels_untouched():
        unit = ShuffleUnit(16, 16).eval()
        x = torch.rand(1, 16, 8, 8)
        with torch.no_grad():
            out = unit(x)
        # After the shuffle the untouched half sits on even channels.
        assert torch.equal(out[:, 0::2], x[:, :8])

    @staticmethod
    def test_shuffle_unit_downsamples_and_rejects_bad_widths():
        assert ShuffleUnit(16, 32, stride=2)(torch.rand(1, 16, 8, 8)).shape == (1, 32, 4, 4)
        with pytest.raises(ModelError):
            ShuffleUnit(16, 15, stride=2)
        with pytest.raises(ModelError):
            ShuffleUnit(16, 32)

    @staticmethod
    def test_stage_types_and_activations():
        net = SwiftNetV2((16, 32, 48, 64), (1, 2, 2, 1))
        assert all(isinstance(b, ShuffleUnit) for stage in net.stages[:2] for b in stage)
        deep = [m for stage in net.stages[2:] for m in stage.modules()]
        assert any(isinstance(m, nn.Hardswish) for m in deep)
        assert any(isinstance(m, nn.Hardsigmoid) for m in deep)  # squeeze-excite gate
        early = [m for stage in net.stages[:2] for m in stage.modules()]
        assert any(isinstance(m, nn.ReLU6) for m in early)
        assert not any(isinstance(m, nn.Hardswish) for m in early)
        out = net(torch.rand(1, 3, 64, 64))
        assert [f.shape[1] for f in out] == [32, 48, 64]


class TestDeltaFusionV2:
    @staticmethod
    def test_sppf_and_weighted_fusion_present():
        neck = DeltaFusionV2((16, 32, 64), width=24)
        assert isinstance(neck.sppf, SPPFBlock)
        assert neck.mid_fuse.weights.numel() == 3
        out = neck([torch.rand(1, 16, 8, 8), torch.rand(1, 32, 4, 4), torch.rand(1, 64, 2, 2)])
        assert [tuple(o.shape) for o in out] == [(1, 24, 8, 8), (1, 24, 4, 4), (1, 24, 2, 2)]

    @staticmethod
    def test_fusion_weights_are_normalized_and_learnable():
        fuse = WeightedFuse(2, 4, eps=0.0)
        fuse.refine = nn.Identity()
        a, b = torch.full((1, 4, 2, 2), 2.0), torch.full((1, 4, 2, 2), 6.0)
        with torch.no_grad():
            fuse.weights.copy_(torch.tensor([3.0, 1.0]))
        assert torch.allclose(fuse(a, b), torch.full_like(a, 3.0))  # (3*2 + 1*6) / 4
        with torch.no_grad():
            fuse.weights.copy_(torch.tensor([1.0, -5.0]))  # negative weight -> relu 0
        assert torch.allclose(fuse(a, b), a)
        fuse.weights.data.fill_(1.0)
        fuse(a, b).sum().backward()
        assert fuse.weights.grad is not None and fuse.weights.grad.abs().sum() > 0

    @staticmethod
    def test_sppf_receptive_field_grows():
        block = SPPFBlock(8, 8, kernel_size=5)
        assert block.merge.conv.in_channels == 4 * block.reduce.conv.out_channels

    @staticmethod
    def test_rejects_wrong_level_count():
        with pytest.raises(ModelError):
            DeltaFusionV2((16, 32))


class TestDistributionHead:
    @staticmethod
    def test_expected_distance_matches_manual_expectation():
        head = ApexHead(2, 16, num_convs=1, reg_max=4)
        logits = torch.randn(1, 20, 3, 3)
        probs = logits.reshape(1, 4, 5, 3, 3).softmax(dim=2)
        manual = (probs * torch.arange(5.0).reshape(1, 1, 5, 1, 1)).sum(dim=2)
        assert torch.allclose(head.expected_distance(logits), manual, atol=1e-6)

    @staticmethod
    def test_branch_widths_and_scales():
        head = ApexHead(2, 16, num_convs=2, reg_max=16, cls_width=24, reg_width=32)
        assert head.cls_pred.in_channels == 24 and head.box_pred.in_channels == 32
        assert head.box_pred.out_channels == 68 and head.scales is None
        with pytest.raises(ModelError):
            ApexHead(2, 16, reg_max=-1)


class TestLosses:
    @staticmethod
    def test_ciou_zero_for_identical_boxes():
        boxes = torch.tensor([[0.0, 0.0, 10.0, 20.0], [5.0, 5.0, 7.0, 9.0]])
        assert torch.allclose(ciou_loss(boxes, boxes), torch.zeros(2), atol=1e-6)

    @staticmethod
    def test_ciou_penalizes_centre_offset_inside_containing_box():
        target = torch.tensor([[0.0, 0.0, 100.0, 100.0]])
        centred = torch.tensor([[40.0, 40.0, 60.0, 60.0]])
        corner = torch.tensor([[0.0, 0.0, 20.0, 20.0]])
        # GIoU cannot tell these apart (same IoU, same hull); CIoU can.
        assert torch.allclose(giou_loss(centred, target), giou_loss(corner, target))
        assert ciou_loss(corner, target) > ciou_loss(centred, target)

    @staticmethod
    def test_ciou_aspect_term():
        target = torch.tensor([[0.0, 0.0, 40.0, 20.0]])
        same_aspect = torch.tensor([[0.0, 0.0, 20.0, 10.0]])
        other_aspect = torch.tensor([[0.0, 0.0, 10.0, 20.0]])
        # Identical IoU (200 / 800), identical centre distance from the corner.
        iou_same = 200.0 / 800.0
        assert float(ciou_loss(other_aspect, target)) > float(ciou_loss(same_aspect, target))
        assert float(ciou_loss(same_aspect, target)) > 1.0 - iou_same

    @staticmethod
    def test_dfl_integer_target_is_cross_entropy():
        logits = torch.randn(3, 4, 9)
        target = torch.full((3, 4), 2.0)
        expected = -torch.log_softmax(logits, dim=-1)[..., 2].mean(dim=-1)
        assert torch.allclose(dfl_loss(logits, target), expected, atol=1e-6)

    @staticmethod
    def test_dfl_is_minimized_by_the_two_neighbour_distribution():
        target = torch.tensor([[2.25, 0.0, 5.5, 7.0]])
        logits = torch.full((1, 4, 9), -30.0)
        for side, t in enumerate(target[0].tolist()):
            low = math.floor(t)
            weight = low + 1 - t
            logits[0, side, low] = math.log(max(weight, 1e-12))
            if low + 1 <= 8:
                logits[0, side, low + 1] = math.log(max(1 - weight, 1e-12))
        best = dfl_loss(logits, target)
        worse = dfl_loss(logits + torch.randn_like(logits), target)
        assert best < worse

    @staticmethod
    def test_ciou_dfl_backward_gradients():
        pred = torch.tensor([[10.0, 12.0, 50.0, 60.0]], requires_grad=True)
        target = torch.tensor([[14.0, 10.0, 48.0, 70.0]])
        logits = torch.randn(1, 4, 17, requires_grad=True)
        loss = ciou_loss(pred, target).sum() + dfl_loss(logits, torch.rand(1, 4) * 16).sum()
        loss.backward()
        assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
        assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0

    @staticmethod
    def test_detector_losses_backpropagate_into_the_distribution():
        model = Detector("n", num_classes=3, device="cpu").model.train()
        targets = [
            {"boxes": torch.tensor([[8.0, 8.0, 40.0, 50.0]]), "labels": torch.tensor([2])},
            {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.long)},
        ]
        losses = model.compute_losses(torch.rand(2, 3, 64, 64), targets)
        # The NMS-free head adds its one-to-one branch's terms (o2o_*).
        terms = {"cls", "box", "quality", "dfl"}
        assert set(losses) == terms | {f"o2o_{t}" for t in terms} | {"total"}
        assert all(torch.isfinite(v) for v in losses.values())
        assert float(losses["dfl"]) > 0 and float(losses["box"]) > 0
        assert float(losses["o2o_dfl"]) > 0 and float(losses["o2o_box"]) > 0
        losses["total"].backward()
        grad = model.head.box_pred.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
        assert model.neck.mid_fuse.weights.grad is not None

    @staticmethod
    def test_unknown_box_loss_rejected():
        det = Detector("n", num_classes=2, device="cpu")
        with pytest.raises(ModelError, match="box_loss"):
            LofopDetect(det.model.backbone, det.model.neck, det.model.head, box_loss="iou")


class TestFuse:
    @staticmethod
    def test_fuse_conv_bn_matches():
        conv = nn.Conv2d(4, 6, 3, padding=1, bias=True)
        norm = nn.BatchNorm2d(6)
        norm.running_mean.uniform_(-1, 1)
        norm.running_var.uniform_(0.5, 2)
        norm.weight.data.uniform_(0.5, 1.5)
        norm.bias.data.uniform_(-1, 1)
        norm.eval()
        x = torch.rand(2, 4, 8, 8)
        with torch.no_grad():
            assert torch.allclose(fuse_conv_bn(conv, norm)(x), norm(conv(x)), atol=1e-5)

    @staticmethod
    @pytest.mark.parametrize("variant", [*VARIANTS, "n-v1", "mb-n-v1", "n-seg", "n-pose"])
    def test_detector_fuse_is_numerically_equivalent(variant):
        torch.manual_seed(0)
        det = Detector(variant, num_classes=3, image_size=64, device="cpu")
        warm_batchnorm(det.model)
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            before = det.model(x)
            batchnorms_before = sum(isinstance(m, nn.BatchNorm2d) for m in det.model.modules())
            assert det.fuse() is det
            after = det.model(x)
        assert batchnorms_before > 0
        assert not any(isinstance(m, nn.BatchNorm2d) for m in det.model.modules())
        assert not det.model.training
        for maps_before, maps_after in zip(before, after):
            for a, b in zip(maps_before, maps_after):
                assert max_relative_diff(b, a) < 1e-4

    @staticmethod
    def test_fused_predictions_match():
        torch.manual_seed(1)
        det = Detector("s", num_classes=3, image_size=64, device="cpu")
        warm_batchnorm(det.model)
        det.model.score_threshold = 0.0
        image = torch.rand(3, 64, 64)
        before = det.predict(image)[0]
        after = det.fuse().predict(image)[0]
        assert before.labels[:20] == after.labels[:20]
        assert torch.allclose(torch.tensor(before.boxes[:20]), torch.tensor(after.boxes[:20]),
                              atol=1e-3)
        assert torch.allclose(torch.tensor(before.scores), torch.tensor(after.scores), atol=1e-5)

    @staticmethod
    def test_fuse_is_idempotent_and_folds_layer_scale():
        block = NeXtBlock(8, layer_scale=0.5).train()
        with torch.no_grad():
            for _ in range(3):
                block(torch.rand(2, 8, 8, 8) * 3)
        block.eval()
        x = torch.rand(1, 8, 8, 8)
        with torch.no_grad():
            before = block(x)
            assert block.fuse() and block.gamma is None
            assert not block.fuse()
            assert torch.allclose(block(x), before, atol=1e-5)
        assert ConvNormAct(4, 4).eval().fuse()


class TestExport:
    @staticmethod
    @pytest.mark.parametrize("variant", ["n", "mb-n"])
    def test_onnx_export_verifies(variant, tmp_path):
        pytest.importorskip("onnx")
        pytest.importorskip("onnxruntime")
        from lofop.deploy import export_onnx

        det = Detector(variant, num_classes=3, image_size=64, device="cpu")
        warm_batchnorm(det.model)
        path = export_onnx(det.model, tmp_path / f"{variant}.onnx", image_size=64)
        assert path.stat().st_size > 0
        dynamic = export_onnx(det.model, tmp_path / f"{variant}-dyn.onnx", image_size=64,
                              dynamic=True)
        assert dynamic.is_file()

    @staticmethod
    def test_fused_model_exports_and_matches_unfused(tmp_path):
        pytest.importorskip("onnx")
        ort = pytest.importorskip("onnxruntime")
        from lofop.deploy import export_onnx
        from lofop.deploy.onnx_export import DenseExportWrapper

        det = Detector("s", num_classes=3, image_size=64, device="cpu")
        warm_batchnorm(det.model)
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            reference_boxes, reference_scores = DenseExportWrapper(det.model)(x)
        path = export_onnx(det.fuse().model, tmp_path / "fused.onnx", image_size=64)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        boxes, scores = session.run(None, {"images": x.numpy()})
        assert max_relative_diff(torch.from_numpy(boxes), reference_boxes) < 1e-4
        assert float((torch.from_numpy(scores) - reference_scores).abs().max()) < 1e-4
