"""v2.1 opt-in options of the Phase 1 core models.

Fusable batch-norm head towers and a light classification tower (ApexHead,
StencilHead), NMS-free segmentation, LF-DETR query count and P4/P5
cross-attention, and the one-to-one loss weight / gradient scale. The v2
models must stay exactly as they were: same state-dict layout, same outputs.
"""

import copy
import hashlib

import pytest

torch = pytest.importorskip("torch")

from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

from lofop import LOFOP  # noqa: E402
from lofop.core.exceptions import ModelError  # noqa: E402
from lofop.models.blocks import LevelConvNormAct, LevelTower, is_fused  # noqa: E402
from lofop.models.head import ApexHead  # noqa: E402
from lofop.models.lf_detr import LumenHead  # noqa: E402
from lofop.models.seg_head import StencilHead  # noqa: E402

# sha256 of the sorted "key:shape" state-dict lines, recorded from the v2 code
# before the v2.1 options existed. A change here breaks every saved checkpoint.
V2_FINGERPRINTS = {
    "lofop-n": "da4fd5c30679f77c5f417a8ec87673e40365f520957e5418d9f633e4c25a9eb1",
    "lofop-s": "c3dd48e80f24a03faebe5b91a4f125f8c7180d25841ac15d4afff2f3947527b0",
    "lofop-seg": "97b005a0499b81a2c2557f0fd1c0bf9d2f2949099fab6bf8de9f785c9fdf0974",
    "lf-detr-n": "72dfd1587d466182dc4ffda0125287995893a41538b903d99db087213b2ff80f",
}


def _fingerprint(state) -> str:
    text = "\n".join(f"{k}:{tuple(v.shape)}" for k, v in sorted(state.items()))
    return hashlib.sha256(text.encode()).hexdigest()


def _total_flops(model, size: int = 640) -> float:
    model.eval()
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        model.predict(torch.rand(1, 3, size, size))
    return counter.get_total_flops()


def _randomize_norm_stats(model) -> None:
    generator = torch.Generator().manual_seed(0)
    for module in model.modules():
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.copy_(torch.rand(module.running_mean.shape, generator=generator)
                                      * 0.2 - 0.1)
            module.running_var.copy_(torch.rand(module.running_var.shape, generator=generator)
                                     + 0.5)


# ------------------------------------------------------------ v2 unchanged


@pytest.mark.parametrize("name", sorted(V2_FINGERPRINTS))
def test_v2_core_models_keep_their_checkpoint_layout(name):
    state = LOFOP(name, num_classes=80).model.state_dict()
    if name == "lofop-seg":  # it only gained the one-to-one branch; the rest is unchanged
        added = ("head.one_to_one.", "mask_head.o2o_")
        assert all(any(k.startswith(p) for k in state) for p in added)
        state = {k: v for k, v in state.items() if not k.startswith(added)}
    assert _fingerprint(state) == V2_FINGERPRINTS[name]


def test_v2_defaults_build_the_group_norm_towers():
    head = ApexHead(80, 64, reg_max=16, nms_free=True)
    assert isinstance(head.cls_tower, torch.nn.Sequential)
    assert any(isinstance(m, torch.nn.GroupNorm) for m in head.cls_tower)
    assert head.norm == "gn" and not head.light_cls and head.o2o_grad_scale == 0.0
    model = LOFOP("lofop-seg").model
    assert model.mask_head.norm == "gn" and model.nms_mode == "greedy"
    assert LOFOP("lf-detr-n").model.head.cross_attention_levels is None


# ------------------------------------------------------ A1: fusable towers


def test_level_conv_keeps_per_level_statistics_and_fuses_exactly():
    layer = LevelConvNormAct(8, 8, levels=3)
    layer.train()
    for level in range(3):
        layer(torch.randn(4, 8, 6, 6) * (level + 1) + level, level)
    means = [norm.running_mean.clone() for norm in layer.norms]
    assert not torch.allclose(means[0], means[2])
    layer.eval()
    x = torch.randn(2, 8, 6, 6)
    before = [layer(x, level) for level in range(3)]
    assert layer.fuse() and layer.fused and not layer.fuse()
    for level in range(3):
        torch.testing.assert_close(layer(x, level), before[level], atol=1e-5, rtol=1e-5)


def test_light_tower_is_depthwise_separable():
    tower = LevelTower(64, 64, num_convs=2, levels=3, light=True)
    convs = [layer.conv for layer in tower.layers]
    assert [conv.groups for conv in convs] == [64, 1, 64, 1]
    assert [conv.kernel_size for conv in convs] == [(3, 3), (1, 1), (3, 3), (1, 1)]


@pytest.mark.parametrize("name", ["lofop-n-v21", "lofop-s-v21", "lofop-seg-v21"])
def test_v21_heads_fold_every_norm(name):
    model = LOFOP(name, num_classes=80).model.eval()
    _randomize_norm_stats(model)
    x = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        before = model(x)
        fused = copy.deepcopy(model).fuse()
        after = fused(x)
    assert is_fused(fused)
    assert not any(isinstance(m, (torch.nn.GroupNorm, torch.nn.BatchNorm2d))
                   for m in fused.modules())
    for want, got in zip(before, after):
        for a, b in zip(want, got):
            torch.testing.assert_close(b, a, atol=2e-4, rtol=1e-4)


def test_v2_heads_keep_group_norm_after_fuse():
    fused = LOFOP("lofop-n").model.eval().fuse()
    assert any(isinstance(m, torch.nn.GroupNorm) for m in fused.modules())


@pytest.mark.parametrize(("v2", "v21", "max_ratio"), [
    ("lofop-n", "lofop-n-v21", 0.85),
    ("lofop-s", "lofop-s-v21", 0.88),
    ("lofop-seg", "lofop-seg-v21", 0.80),
])
def test_v21_cuts_flops_and_parameters(v2, v21, max_ratio):
    old, new = LOFOP(v2).model, LOFOP(v21).model
    assert _total_flops(new) < max_ratio * _total_flops(old)
    count = lambda m: sum(p.numel() for p in m.inference_parameters())  # noqa: E731
    assert count(new) < count(old)


def test_unknown_head_norm_is_refused():
    with pytest.raises(ModelError, match="norm"):
        ApexHead(80, 64, norm="ln")
    with pytest.raises(ModelError, match="norm"):
        StencilHead(64, norm="ln")


# ------------------------------------------- B5: o2o weight and gradient


def _o2o_backbone_grad(scale: float) -> torch.Tensor:
    torch.manual_seed(0)
    model = LOFOP("lofop-n", num_classes=3).model.train()
    model.head.o2o_grad_scale = scale
    features = model._features(torch.rand(2, 3, 128, 128))
    outputs = model.head(features)
    loss = sum(level.sum() for level in outputs.one_to_one[0])
    loss.backward()
    grad = model.backbone.stem.conv.weight.grad
    return torch.zeros(1) if grad is None else grad.clone()


def test_o2o_grad_scale_controls_the_shared_gradient():
    assert float(_o2o_backbone_grad(0.0).abs().sum()) == 0.0
    full, tenth = _o2o_backbone_grad(1.0), _o2o_backbone_grad(0.1)
    assert float(full.abs().sum()) > 0
    torch.testing.assert_close(tenth, full * 0.1, atol=1e-5, rtol=1e-2)


def test_o2o_grad_scale_is_validated():
    with pytest.raises(ModelError, match="o2o_grad_scale"):
        ApexHead(80, 64, nms_free=True, o2o_grad_scale=1.5)


def _targets():
    masks = torch.zeros(1, 128, 128)
    masks[0, 20:60, 25:75] = 1
    return [{"boxes": torch.tensor([[25.0, 20.0, 75.0, 60.0]]),
             "labels": torch.tensor([1]), "masks": masks} for _ in range(2)]


def test_o2o_weight_scales_the_one_to_one_terms():
    images = torch.rand(2, 3, 128, 128)
    losses = {}
    for weight in (1.0, 0.5):
        torch.manual_seed(0)
        model = LOFOP("lofop-n", num_classes=3).model.train()
        model.o2o_weight = weight
        losses[weight] = model.compute_losses(images, _targets())
    for key in ("o2o_cls", "o2o_box", "o2o_quality", "o2o_dfl"):
        torch.testing.assert_close(losses[0.5][key], losses[1.0][key] * 0.5)
    torch.testing.assert_close(losses[0.5]["cls"], losses[1.0]["cls"])
    with pytest.raises(ModelError, match="o2o_weight"):
        type(model)(model.backbone, model.neck, model.head, o2o_weight=-1.0)


# ----------------------------------------------- A2: NMS-free lofop-seg


def test_nms_free_seg_trains_both_mask_branches():
    torch.manual_seed(0)
    model = LOFOP("lofop-seg-v21", num_classes=3).model.train()
    assert model.nms_mode == "greedy" and model.mask_head.one_to_one
    losses = model.compute_losses(torch.rand(2, 3, 128, 128), _targets())
    assert {"mask", "o2o_mask", "o2o_cls"} <= set(losses)
    losses["total"].backward()
    grad = model.mask_head.o2o_coeff_pred.weight.grad
    assert grad is not None and float(grad.abs().sum()) > 0
    # The o2o mask loss trains against detached prototypes.
    assert all(float(losses[k].detach()) >= 0 for k in ("mask", "o2o_mask"))


def test_nms_free_seg_predicts_from_the_one_to_one_tower(monkeypatch):
    model = LOFOP("lofop-seg-v21", num_classes=3, nms_mode="one_to_one").model.eval()
    model.score_threshold = 0.0
    model.max_detections = 5
    calls = []
    original = model.mask_head.coefficients
    monkeypatch.setattr(model.mask_head, "coefficients",
                        lambda feats, branch="one_to_many": calls.append(branch)
                        or original(feats, branch))
    result = model.predict(torch.rand(1, 3, 128, 128))[0]
    assert calls == ["one_to_one"]
    assert result["masks"].shape == (5, 128, 128)
    model.nms_mode = "greedy"
    model.predict(torch.rand(1, 3, 128, 128))
    assert calls[-1] == "one_to_many"


def test_seg_inference_parameters_skip_the_unused_coefficient_tower():
    model = LOFOP("lofop-seg-v21", nms_mode="one_to_one").model
    head = model.mask_head
    for used_tower, unused_tower in ((head.o2o_coeff_tower, head.coeff_tower),
                                     (head.coeff_tower, head.o2o_coeff_tower)):
        used = {id(p) for p in model.inference_parameters()}
        assert not any(id(p) in used for p in unused_tower.parameters())
        assert all(id(p) in used for p in used_tower.parameters())
        model.nms_mode = "greedy"


def test_nms_free_seg_needs_the_one_to_one_tower():
    base = LOFOP("lofop-seg-v21").model
    with pytest.raises(ModelError, match="one-to-one coefficient tower"):
        type(base)(base.backbone, base.neck, base.head, StencilHead(64))
    with pytest.raises(ModelError, match="one_to_one"):
        StencilHead(64).coefficients([torch.rand(1, 64, 8, 8)], "one_to_one")


def test_nms_free_seg_exports_a_query_graph(tmp_path):
    pytest.importorskip("onnxruntime")
    onnx = pytest.importorskip("onnx")
    import numpy as np

    from lofop.deploy.exporters import ExportConfig

    model = LOFOP("lofop-seg-v21", num_classes=3, nms_mode="one_to_one")
    path = model.export(tmp_path / "seg.onnx", config=ExportConfig(image_size=128))
    meta = {p.key: p.value for p in onnx.load(str(path)).metadata_props}
    assert meta["lofop.output_format"] == '"query"' and meta["lofop.nms_free"] == "true"
    assert meta["lofop.task"] == '"segment"'
    runtime = LOFOP(str(path))
    result = runtime.predict((np.random.rand(128, 128, 3) * 255).astype(np.uint8), conf=0.0)[0]
    assert result.masks is not None and result.masks.shape[0] == len(result.boxes)


# ------------------------------------- A3: LF-DETR queries, cross levels


@pytest.mark.parametrize(("name", "queries", "levels"), [
    ("lf-detr-n", 300, None), ("lf-detr-n-q150", 150, None), ("lf-detr-n-q100", 100, None),
    ("lf-detr-n-v21", 150, (1, 2)),
])
def test_lf_detr_query_configs(name, queries, levels):
    model = LOFOP(name).model
    assert model.head.num_queries == queries and model.max_detections == queries
    assert model.head.cross_attention_levels == levels


def test_cross_memory_equals_the_full_memory_tokens():
    model = LOFOP("lf-detr-n").model.eval()
    with torch.no_grad():
        features = model.neck(model.backbone(torch.rand(1, 3, 160, 160)))
        full, full_pos, _ = model.head._memory(features)
        model.head.cross_attention_levels = (1, 2)
        cross, cross_pos = model.head._cross_memory(features)
    skip = features[0].shape[-2] * features[0].shape[-1]
    torch.testing.assert_close(cross, full[:, skip:])
    torch.testing.assert_close(cross_pos, full_pos[:, skip:])


def test_cross_attention_levels_are_validated():
    assert LumenHead(80, 96, cross_attention_levels=[2, 1, 0]).cross_attention_levels is None
    assert LumenHead(80, 96, cross_attention_levels=[2, 1]).cross_attention_levels == (1, 2)
    for bad in ([], [3], [1, 1]):
        with pytest.raises(ModelError, match="cross_attention_levels"):
            LumenHead(80, 96, cross_attention_levels=bad)


def test_lf_detr_v21_cuts_decoder_flops():
    assert _total_flops(LOFOP("lf-detr-n-v21").model) < 0.7 * _total_flops(
        LOFOP("lf-detr-n").model)


def test_lf_detr_v21_loads_lf_detr_n_weights():
    """Same parameters: an lf-detr-n checkpoint loads into the v2.1 decoder."""
    LOFOP("lf-detr-n-v21").model.load_state_dict(LOFOP("lf-detr-n").model.state_dict())
