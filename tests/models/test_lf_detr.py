"""LF-DETR: components, training, NMS-free prediction, export and runtimes."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from lofop.core.config import Config  # noqa: E402
from lofop.core.exceptions import ModelError  # noqa: E402
from lofop.models import (  # noqa: E402
    LFDETR,
    LofopQuery,
    LumenEncoder,
    LumenHead,
    LumenNet,
    SlateHead,
)
from lofop.models.lf_detr import (  # noqa: E402
    LumenBlock,
    box_sine_embedding,
    sine_position_2d,
)
from lofop.registries import HUB  # noqa: E402
from lofop.zoo import CONFIG_DIR  # noqa: E402

SIZE = 96
VARIANTS = ("lf-detr-n", "lf-detr-s", "lf-detr-ex")


def build(name: str = "lf-detr-n", num_classes: int = 3) -> LFDETR:
    cfg = Config.load(CONFIG_DIR / f"{name}.yaml", resolve=False)
    cfg.num_classes = num_classes
    cfg.resolve()
    return HUB.build(cfg.model)


def targets():
    return [
        {"boxes": torch.tensor([[8.0, 10.0, 50.0, 60.0], [55.0, 40.0, 90.0, 88.0]]),
         "labels": torch.tensor([0, 2])},
        {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)},
    ]


# --------------------------------------------------------------- components


class TestPositionEncodings:
    @staticmethod
    def test_grid_encoding_shape_and_order():
        like = torch.zeros(1)
        pos = sine_position_2d(3, 5, 16, like)
        assert pos.shape == (15, 16)
        # Row-major: entry 1 is (y=0, x=1); the x-sine block differs, y does not.
        assert not torch.equal(pos[0, :4], pos[1, :4])
        assert torch.equal(pos[0, 8:], pos[1, 8:])
        assert torch.equal(pos[0, 8:12], pos[5, 8:12]) is False

    @staticmethod
    def test_grid_encoding_needs_a_multiple_of_four():
        with pytest.raises(ModelError, match="divisible by 4"):
            sine_position_2d(2, 2, 6, torch.zeros(1))

    @staticmethod
    def test_box_embedding_shape_and_distinctness():
        boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.5, 0.5, 0.4, 0.2]])
        embedded = box_sine_embedding(boxes, 32)
        assert embedded.shape == (2, 32)
        assert not torch.allclose(embedded[0], embedded[1])
        with pytest.raises(ModelError, match="divisible by 8"):
            box_sine_embedding(boxes, 12)


class TestLumenNet:
    @staticmethod
    def test_block_preserves_shape():
        block = LumenBlock(32, num_heads=4)
        x = torch.rand(2, 32, 5, 7)
        assert block(x).shape == x.shape

    @staticmethod
    def test_emits_three_levels_at_strides_8_16_32():
        backbone = LumenNet(widths=(16, 32, 64, 128), depths=(1, 1, 1, 1),
                            attention_stages=(2, 3))
        features = backbone(torch.rand(1, 3, 128, 128))
        assert [f.shape[1] for f in features] == list(backbone.out_channels) == [32, 64, 128]
        assert [f.shape[-1] for f in features] == [16, 8, 4]
        kinds = [type(stage[-1]).__name__ for stage in backbone.stages]
        assert kinds == ["RidgeBlock", "RidgeBlock", "LumenBlock", "LumenBlock"]

    @staticmethod
    @pytest.mark.parametrize("kwargs, match", [
        ({"widths": (16, 32, 64)}, "exactly 4"),
        ({"attention_stages": (4,)}, "stage indices"),
    ])
    def test_rejects_bad_layouts(kwargs, match):
        with pytest.raises(ModelError, match=match):
            LumenNet(**kwargs)


class TestLumenEncoder:
    @staticmethod
    def test_fuses_to_one_width():
        neck = LumenEncoder((32, 64, 128), width=48, num_heads=4, feedforward=64)
        feats = [torch.rand(1, 32, 16, 16), torch.rand(1, 64, 8, 8), torch.rand(1, 128, 4, 4)]
        out = neck(feats)
        assert [tuple(p.shape) for p in out] == [(1, 48, 16, 16), (1, 48, 8, 8), (1, 48, 4, 4)]

    @staticmethod
    @pytest.mark.parametrize("kwargs, match", [
        ({"in_channels": (8, 16)}, "3 input levels"),
        ({"in_channels": (8, 16, 32), "width": 30, "num_heads": 3}, "divisible by 4"),
        ({"in_channels": (8, 16, 32), "width": 32, "num_heads": 3}, "num_heads"),
    ])
    def test_rejects_bad_settings(kwargs, match):
        with pytest.raises(ModelError, match=match):
            LumenEncoder(**kwargs)

    @staticmethod
    def test_rejects_wrong_level_count():
        neck = LumenEncoder((8, 16, 32), width=32)
        with pytest.raises(ModelError, match="wrong number"):
            neck([torch.rand(1, 8, 4, 4)])


class TestLumenHead:
    @staticmethod
    def pyramid(width=32, size=64):
        return [torch.rand(2, width, size // s, size // s) for s in (8, 16, 32)]

    def test_outputs_proposals_plus_one_entry_per_layer(self):
        head = LumenHead(num_classes=5, width=32, num_queries=20, num_layers=3, num_heads=4)
        logits, boxes = head(self.pyramid())
        assert logits.shape == (2, 4, 20, 5)
        assert boxes.shape == (2, 4, 20, 4)
        assert float(boxes.min()) >= 0.0 and float(boxes.max()) <= 1.0

    def test_query_count_is_capped_by_locations(self):
        head = LumenHead(num_classes=2, width=32, num_queries=500, num_heads=4)
        logits, _ = head(self.pyramid(size=64))  # 64 + 16 + 4 locations
        assert logits.shape[2] == 84

    def test_untrained_layers_start_from_the_selected_proposals(self):
        # Box heads start at zero, so each decoder layer returns its input box.
        head = LumenHead(num_classes=2, width=32, num_queries=10, num_heads=4)
        _, boxes = head(self.pyramid())
        assert torch.allclose(boxes[:, 0], boxes[:, -1])

    @staticmethod
    @pytest.mark.parametrize("kwargs, match", [
        ({"num_classes": 0}, "num_classes"),
        ({"num_classes": 2, "num_queries": 0}, "num_queries"),
        ({"num_classes": 2, "num_layers": 0}, "num_layers"),
        ({"num_classes": 2, "width": 36, "num_heads": 4}, "divisible by 8"),
        ({"num_classes": 2, "width": 32, "num_heads": 5}, "num_heads"),
    ])
    def test_rejects_bad_settings(kwargs, match):
        with pytest.raises(ModelError, match=match):
            LumenHead(**kwargs)

    def test_rejects_mismatched_pyramid(self):
        head = LumenHead(num_classes=2, width=32, num_heads=4)
        with pytest.raises(ModelError, match="3 pyramid levels"):
            head(self.pyramid()[:2])
        with pytest.raises(ModelError, match="width does not match"):
            head(self.pyramid(width=16))


# ------------------------------------------------------------------- model


class TestLFDETR:
    @staticmethod
    @pytest.mark.parametrize("name", VARIANTS)
    def test_variants_build_and_run(name):
        model = build(name).eval()
        assert isinstance(model, LFDETR) and isinstance(model, LofopQuery)
        logits, boxes = model(torch.rand(1, 3, 128, 128))
        layers = model.head.num_layers + 1
        assert logits.shape[:2] == boxes.shape[:2] == (1, layers)
        assert logits.shape[-1] == 3

    @staticmethod
    def test_variants_grow_in_size():
        counts = [sum(p.numel() for p in build(n).parameters()) for n in VARIANTS]
        assert counts == sorted(counts) and counts[0] < 3e6 < counts[-1]

    @staticmethod
    def test_heads_are_not_interchangeable():
        lf = build()
        with pytest.raises(ModelError, match="LFDETR requires a LumenHead"):
            LFDETR(lf.backbone, lf.neck, SlateHead(num_classes=3, width=96))
        with pytest.raises(ModelError, match="LofopQuery requires a SlateHead"):
            LofopQuery(lf.backbone, lf.neck, lf.head)

    @staticmethod
    def test_losses_are_finite_and_reach_every_part():
        torch.manual_seed(0)
        model = build().train()
        losses = model.compute_losses(torch.rand(2, 3, SIZE, SIZE), targets())
        assert set(losses) == {"cls", "box", "giou", "dn_cls", "dn_box", "dn_giou", "total"}
        assert all(torch.isfinite(v) for v in losses.values())
        losses["total"].backward()
        for part in ("backbone", "neck", "head.proposal_class", "head.proposal_box",
                     "head.layers", "head.class_heads"):
            grads = [p.grad for n, p in model.named_parameters() if n.startswith(part)]
            assert any(g is not None and g.abs().sum() > 0 for g in grads), part

    @staticmethod
    def test_learns_a_single_image():
        torch.manual_seed(0)
        model = build(num_classes=2).train()
        image = torch.rand(1, 3, SIZE, SIZE)
        target = [{"boxes": torch.tensor([[10.0, 12.0, 60.0, 70.0]]),
                   "labels": torch.tensor([1])}]
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        first = None
        for _ in range(40):
            loss = model.compute_losses(image, target)["total"]
            first = float(loss) if first is None else first
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        assert float(loss) < 0.5 * first

    @staticmethod
    def test_predict_thresholds_sorts_and_caps_without_nms():
        torch.manual_seed(0)
        model = build().eval()
        model.score_threshold, model.max_detections = 0.0, 7
        [result] = model.predict(torch.rand(1, 3, SIZE, SIZE))
        assert result["boxes"].shape == (7, 4)
        scores = result["scores"]
        assert torch.all(scores[:-1] >= scores[1:])

    @staticmethod
    def test_fuse_keeps_outputs():
        torch.manual_seed(0)
        model = build().eval()
        x = torch.rand(1, 3, SIZE, SIZE)
        with torch.no_grad():
            before = model(x)
            model.fuse()
            after = model(x)
        assert torch.allclose(before[0], after[0], atol=1e-4)
        assert torch.allclose(before[1], after[1], atol=1e-4)


# ------------------------------------------------------------------- SDK


class TestSdk:
    @staticmethod
    @pytest.mark.parametrize("name", ["lf-detr-n", "LF-DETR-n", "lfdetr-n", "lf_detr_n"])
    def test_names_resolve(name):
        from lofop import LOFOP

        model = LOFOP(name, num_classes=2, image_size=SIZE, device="cpu")
        assert isinstance(model.model, LFDETR)

    @staticmethod
    def test_listed():
        from lofop import list_models

        assert list_models()["lf-detr"] == [
            *VARIANTS, "lf-detr-seg", "lf-detr-s-seg", "lf-detr-ex-seg",
            "lf-detr-n-v21", "lf-detr-n-q100", "lf-detr-n-q150"]
        assert not any(n.startswith("lf-detr") for n in list_models()["lofop"])

    @staticmethod
    def test_nms_mode_is_rejected():
        from lofop import LOFOP

        with pytest.raises(ModelError, match="NMS-free"):
            LOFOP("lf-detr-n", num_classes=2, image_size=SIZE, nms_mode="soft")

    @staticmethod
    def test_save_and_reload(tmp_path):
        from lofop import LOFOP

        torch.manual_seed(0)
        model = LOFOP("lf-detr-n", class_names=["a", "b"], image_size=SIZE, device="cpu")
        path = model.save(tmp_path / "lf.pt")
        again = LOFOP(path, device="cpu")
        assert isinstance(again.model, LFDETR)
        assert again.class_names == ["a", "b"]
        x = torch.rand(1, 3, SIZE, SIZE)
        with torch.no_grad():
            assert torch.equal(model.model.eval()(x)[0], again.model.eval()(x)[0])


# ------------------------------------------------------------------ export


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from lofop import LOFOP

    torch.manual_seed(0)
    model = LOFOP("lf-detr-n", class_names=["cat", "dog"], image_size=SIZE, device="cpu")
    path = model.export(tmp_path_factory.mktemp("lf") / "lf-detr-n.onnx")
    return model, path


class TestExport:
    @staticmethod
    def test_graph_and_contract(exported):
        import json

        import onnx

        _, path = exported
        proto = onnx.load(str(path))
        assert [o.name for o in proto.graph.output] == ["boxes", "scores", "query_index"]
        meta = {p.key[len("lofop."):]: json.loads(p.value) for p in proto.metadata_props}
        assert meta["task"] == "detect"
        assert meta["output_format"] == "query"
        assert meta["preprocess"] == {"resize": "letterbox"}
        assert meta["box_format"] == "xyxy" and meta["box_units"] == "pixels"
        assert meta["score_kind"] == "probabilities"
        assert meta["class_names"] == ["cat", "dog"]
        assert meta["image_size"] == SIZE
        assert meta["max_detections"] == 300

    @staticmethod
    def test_runtime_matches_pytorch(exported, tmp_path):
        np = pytest.importorskip("numpy")
        from PIL import Image

        from lofop import LOFOP

        model, path = exported
        image_path = tmp_path / "scene.png"
        rng = np.random.RandomState(1)
        Image.fromarray((rng.rand(70, 130, 3) * 255).astype("uint8")).save(image_path)
        want = model.predict(str(image_path), conf=0.005)[0]
        runtime = LOFOP(path)
        assert runtime.runtime.output_format == "query"
        got = runtime.predict(str(image_path), conf=0.005)[0]
        assert got.names == {0: "cat", 1: "dog"} or got.class_names == ["cat", "dog"]
        assert len(got.boxes) == len(want.boxes) > 10
        assert got.labels == want.labels
        assert np.allclose(got.boxes, want.boxes, atol=1e-3)
        assert np.allclose(got.scores, want.scores, atol=1e-6)

    @staticmethod
    def test_verification_tolerates_near_tied_selection(tmp_path):
        # At 320 px an untrained lf-detr-n has proposals ranked 300th and 301st
        # within ~1e-5 logits, so ONNX Runtime and torch may select different
        # slots. Verification replays the runtime's selection instead of failing.
        pytest.importorskip("onnxruntime")
        from lofop import LOFOP

        torch.manual_seed(0)
        model = LOFOP("lf-detr-n", num_classes=80, image_size=320, device="cpu")
        assert model.export(tmp_path / "tied.onnx").is_file()

    @staticmethod
    def test_verification_rejects_a_wrong_selection():
        from lofop.core.exceptions import LofopError
        from lofop.deploy.onnx_export import QueryExportWrapper

        torch.manual_seed(0)
        wrapper = QueryExportWrapper(build(num_classes=2))
        example = torch.rand(1, 3, SIZE, SIZE)
        with torch.no_grad():
            boxes, scores, index = wrapper(example)
            features = wrapper.model.neck(wrapper.model.backbone(example))
            *_, ranking = wrapper.model.head.decode(features)
            replayed = wrapper.reference(example, [boxes, scores, index.numpy()])
            assert torch.equal(replayed[0], boxes)
            worst = ranking.argsort(dim=1)[:, : index.shape[1]]  # the lowest-scoring tokens
            if not torch.equal(worst.sort().values, index.sort().values):
                with pytest.raises(LofopError, match="beyond near-ties"):
                    wrapper.reference(example, [boxes, scores, worst.numpy()])
            duplicated = index.clone()
            duplicated[0, 1] = duplicated[0, 0]
            with pytest.raises(LofopError, match="beyond near-ties"):
                wrapper.reference(example, [boxes, scores, duplicated.numpy()])

    @staticmethod
    def test_slate_variants_export_without_a_selection_output():
        from lofop.deploy.onnx_export import QueryExportWrapper

        cfg = Config.load(CONFIG_DIR / "q-n.yaml", resolve=False)
        cfg.num_classes = 2
        cfg.resolve()
        wrapper = QueryExportWrapper(HUB.build(cfg.model))
        assert wrapper.output_names == ("boxes", "scores")
        assert len(wrapper(torch.rand(1, 3, SIZE, SIZE))) == 2

    @staticmethod
    def test_dynamic_export_verifies_at_two_sizes(tmp_path):
        pytest.importorskip("onnxruntime")
        from lofop import LOFOP

        torch.manual_seed(0)
        model = LOFOP("lf-detr-n", num_classes=2, image_size=SIZE, device="cpu")
        # A dynamic graph keeps a fixed slot count; every verified size must
        # have at least that many pyramid locations (189 at 96 px).
        model.model.head.num_queries = 100
        assert model.export(tmp_path / "dyn.onnx", dynamic=True).is_file()

    @staticmethod
    @pytest.mark.torchscript
    def test_torchscript_export(tmp_path):
        from lofop import LOFOP

        torch.manual_seed(0)
        model = LOFOP("lf-detr-n", num_classes=2, image_size=SIZE, device="cpu")
        path = model.export(tmp_path / "lf.torchscript")
        loaded = torch.jit.load(str(path))
        boxes, scores, index = loaded(torch.rand(1, 3, SIZE, SIZE))
        assert boxes.shape[-1] == 4 and scores.shape[-1] == 2
        assert index.shape == boxes.shape[:2]

    @staticmethod
    def test_openvino_export(tmp_path):
        pytest.importorskip("openvino")
        from lofop import LOFOP

        torch.manual_seed(0)
        model = LOFOP("lf-detr-n", num_classes=2, image_size=SIZE, device="cpu")
        path = model.export(tmp_path / "lf.xml", format="openvino")
        assert path.is_file()


class TestSelectSlots:
    @staticmethod
    def test_no_suppression_stable_order_and_cap():
        from lofop.deploy.postprocess import select_slots

        boxes = [[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [40, 40, 50, 50]]
        scores = [[0.6, 0.1], [0.2, 0.9], [0.1, 0.6], [0.3, 0.3]]
        result = select_slots(boxes, scores, score_threshold=0.25, max_detections=0)
        # The overlapping first two slots both survive; ties keep slot order.
        assert result.labels == [1, 0, 1, 0]
        assert result.boxes[1] == [0.0, 0.0, 10.0, 10.0]
        assert result.boxes[2] == [20.0, 20.0, 30.0, 30.0]
        capped = select_slots(boxes, scores, score_threshold=0.25, max_detections=2)
        assert capped.scores == pytest.approx([0.9, 0.6])
        assert select_slots(boxes, scores, score_threshold=0.95).boxes == []


class TestAttention:
    @staticmethod
    def test_matches_a_reference_computation():
        from lofop.models.lf_detr import Attention

        torch.manual_seed(0)
        attention = Attention(16, num_heads=2).eval()
        q, kv = torch.rand(2, 3, 16), torch.rand(2, 5, 16)
        reference = torch.nn.functional.scaled_dot_product_attention(
            attention._split(attention.query(q)), attention._split(attention.key(kv)),
            attention._split(attention.value(kv)),
        ).transpose(1, 2).reshape(2, 3, 16)
        assert torch.allclose(attention(q, kv, kv), attention.output(reference), atol=1e-6)

    @staticmethod
    def test_rejects_indivisible_heads():
        from lofop.models.lf_detr import Attention

        with pytest.raises(ModelError, match="num_heads"):
            Attention(10, num_heads=3)
