"""RepConv: three training branches that merge into one convolution."""

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from lofop.models.blocks import (  # noqa: E402
    ConvNormAct,
    RepConv,
    WeightedFuse,
    fuse_modules,
    has_branches,
    is_fused,
    reparameterize,
)
from lofop.models.neck import DeltaFusionV2  # noqa: E402


def randomize_norms(module, seed=0):
    """Non-trivial batch-norm statistics and affine terms, as after training."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for norm in module.modules():
            if isinstance(norm, nn.BatchNorm2d):
                shape = norm.running_mean.shape
                norm.running_mean.copy_(torch.randn(shape, generator=generator) * 0.5)
                norm.running_var.copy_(torch.rand(shape, generator=generator) + 0.5)
                norm.weight.copy_(torch.randn(shape, generator=generator))
                norm.bias.copy_(torch.randn(shape, generator=generator) * 0.2)
    return module


class TestRepConv:
    @staticmethod
    @pytest.mark.parametrize(("cin", "cout", "stride", "groups", "kernel"), [
        (16, 16, 1, 1, 3),     # all three branches
        (16, 16, 2, 1, 3),     # stride 2: no identity branch
        (8, 24, 1, 1, 3),      # channel change: no identity branch
        (16, 16, 1, 4, 3),     # grouped, with identity
        (16, 16, 1, 16, 5),    # depthwise 5x5
    ])
    def test_fuse_is_numerically_equivalent(cin, cout, stride, groups, kernel):
        block = randomize_norms(RepConv(cin, cout, kernel, stride, groups)).eval()
        assert (block.identity is not None) == (cin == cout and stride == 1)
        x = torch.randn(2, cin, 17, 23)
        with torch.no_grad():
            expected = block(x)
            assert block.fuse()
            merged = block(x)
        assert block.fused and block.point is None and block.identity is None
        assert isinstance(block.conv, nn.Conv2d) and block.conv.kernel_size == (kernel, kernel)
        assert (merged - expected).abs().max().item() < 1e-4

    @staticmethod
    def test_fused_block_is_one_convolution_and_fuse_is_idempotent():
        block = randomize_norms(RepConv(8, 8)).eval()
        block.fuse()
        convs = [m for m in block.modules() if isinstance(m, nn.Conv2d)]
        norms = [m for m in block.modules() if isinstance(m, nn.BatchNorm2d)]
        assert len(convs) == 1 and convs[0].bias is not None and not norms
        assert block.fuse() is False

    @staticmethod
    def test_branches_train():
        block = RepConv(8, 8).train()
        block(torch.randn(2, 8, 6, 6)).sum().backward()
        for name in ("conv", "point"):
            assert getattr(block, name).weight.grad is not None
        assert block.identity.weight.grad is not None

    @staticmethod
    def test_rejects_even_kernels():
        with pytest.raises(ValueError, match="odd"):
            RepConv(4, 4, kernel_size=2)

    @staticmethod
    def test_loads_a_conv_norm_act_checkpoint_with_identical_outputs():
        old = randomize_norms(ConvNormAct(16, 16)).eval()
        block = RepConv(16, 16).eval()
        block.load_state_dict(old.state_dict())       # strict: every key accounted for
        x = torch.randn(1, 16, 9, 9)
        with torch.no_grad():
            assert (block(x) - old(x)).abs().max().item() < 1e-6
            block.fuse()
            assert (block(x) - old(x)).abs().max().item() < 1e-5
        # The added branches start silent but can still learn.
        fresh = RepConv(16, 16)
        fresh.load_state_dict(old.state_dict())
        assert fresh.point_norm.weight.abs().sum() == 0 and fresh.identity.weight.abs().sum() == 0
        fresh.train()(torch.randn(2, 16, 5, 5)).sum().backward()
        assert fresh.point_norm.weight.grad.abs().sum() > 0

    @staticmethod
    def test_helpers():
        model = nn.Sequential(RepConv(4, 4), ConvNormAct(4, 4))
        assert has_branches(model) and not is_fused(model)
        assert reparameterize(model.eval()) == 1
        assert not has_branches(model) and not is_fused(model)   # ConvNormAct still has BN
        fuse_modules(model)
        assert is_fused(model)


class TestDeltaFusionRep:
    @staticmethod
    def test_rep_neck_fuses_to_the_same_outputs():
        torch.manual_seed(0)
        neck = randomize_norms(DeltaFusionV2((16, 32, 64), width=16, rep=True)).eval()
        reps = [m for m in neck.modules() if isinstance(m, RepConv)]
        assert len(reps) == 6                          # 4 fusion refinements + 2 downsamples
        assert all(isinstance(m.refine, RepConv) for m in neck.modules()
                   if isinstance(m, WeightedFuse))
        features = [torch.randn(1, 16, 16, 16), torch.randn(1, 32, 8, 8), torch.randn(1, 64, 4, 4)]
        with torch.no_grad():
            expected = neck(features)
            fuse_modules(neck)
            merged = neck(features)
        for a, b in zip(expected, merged):
            assert (a - b).abs().max().item() < 1e-4

    @staticmethod
    def test_rep_false_keeps_the_v1_3_layout_and_its_checkpoints_load():
        plain = randomize_norms(DeltaFusionV2((16, 32, 64), width=16)).eval()
        assert not any(isinstance(m, RepConv) for m in plain.modules())
        rep = DeltaFusionV2((16, 32, 64), width=16, rep=True).eval()
        rep.load_state_dict(plain.state_dict())
        features = [torch.randn(1, 16, 16, 16), torch.randn(1, 32, 8, 8), torch.randn(1, 64, 4, 4)]
        with torch.no_grad():
            for a, b in zip(plain(features), rep(features)):
                assert (a - b).abs().max().item() < 1e-5


class TestDetectorIntegration:
    @staticmethod
    def test_v2_configs_use_rep_and_model_fuse_merges_it():
        from lofop import Detector

        det = Detector("lofop-n", num_classes=3, image_size=64, device="cpu")
        assert det.model.neck.downsamples[0].__class__ is RepConv
        assert has_branches(det.model)
        randomize_norms(det.model)
        image = torch.rand(1, 3, 64, 64)
        det.model.eval()
        with torch.no_grad():
            before = det.model(image)
            det.fuse()
            after = det.model(image)
        assert det.fused and not has_branches(det.model)
        for level_a, level_b in zip(before, after):
            for a, b in zip(level_a, level_b):
                assert (a - b).abs().max().item() < 1e-3

    @staticmethod
    def test_export_merges_branches_on_a_copy(tmp_path):
        onnx = pytest.importorskip("onnx")
        from lofop import Detector

        rep = Detector("lofop-n", num_classes=3, image_size=64, device="cpu")
        path = rep.export(tmp_path / "rep.onnx")
        assert has_branches(rep.model)                 # the caller's model still trains
        plain_cfg = {"model": dict(rep.model_config["model"])}
        plain_cfg["model"]["neck"] = {**plain_cfg["model"]["neck"], "rep": False}
        plain = Detector(plain_cfg, num_classes=3, image_size=64, device="cpu")
        plain_path = plain.export(tmp_path / "plain.onnx")

        def ops(file):
            return sorted(node.op_type for node in onnx.load(str(file)).graph.node)

        # Same graph as the network without RepConv: zero inference overhead.
        assert ops(path) == ops(plain_path)
