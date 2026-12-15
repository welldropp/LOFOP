"""LF-DETR segmentation (``lf-detr-*-seg``): masks with no NMS, in torch and exported."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")

from lofop import LOFOP  # noqa: E402
from lofop.core.config import Config  # noqa: E402
from lofop.core.exceptions import LofopError, ModelError  # noqa: E402
from lofop.data.dataset import BoxAnnotation, Category, Dataset, Sample  # noqa: E402
from lofop.models import LFDETR, LofopDETRSegment, StencilHead  # noqa: E402
from lofop.registries import HUB  # noqa: E402
from lofop.zoo import CONFIG_DIR, list_models, native_variant  # noqa: E402

SIZE = 96
VARIANTS = ("lf-detr-seg", "lf-detr-s-seg", "lf-detr-ex-seg")


def build(stem: str = "lf-detr-n-seg", num_classes: int = 3) -> LofopDETRSegment:
    cfg = Config.load(CONFIG_DIR / f"{stem}.yaml", resolve=False)
    cfg.num_classes = num_classes
    cfg.resolve()
    return HUB.build(cfg.model)


def targets(with_masks: bool = True):
    boxes = torch.tensor([[8.0, 10.0, 50.0, 60.0], [55.0, 40.0, 90.0, 88.0]])
    first = {"boxes": boxes, "labels": torch.tensor([0, 2])}
    if with_masks:
        masks = torch.zeros(2, SIZE, SIZE)
        masks[0, 10:60, 8:30] = 1.0  # the left half of box 0
        masks[1, 40:88, 55:90] = 1.0
        first["masks"] = masks
    return [first, {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long)}]


def confident_masks(model: LofopDETRSegment) -> LofopDETRSegment:
    """Make every query's mask cover its box, so mask geometry is testable untrained."""
    with torch.no_grad():
        model.mask_coefficients.layers[-1].bias.fill_(4.0)
        model.mask_head.proto_pred.bias.fill_(1.0)
    return model


class TestModel:
    @staticmethod
    @pytest.mark.parametrize("name", VARIANTS)
    def test_variants_build_and_predict_masks(name):
        model = LOFOP(name, num_classes=3, image_size=SIZE, device="cpu").model
        assert isinstance(model, LofopDETRSegment) and isinstance(model, LFDETR)
        model.eval().score_threshold = 0.0
        [result] = model.predict(torch.rand(1, 3, SIZE, SIZE))
        assert result["masks"].dtype == torch.bool
        assert result["masks"].shape == (result["boxes"].shape[0], SIZE, SIZE)

    @staticmethod
    def test_names_and_aliases():
        names = list_models()["lf-detr"]
        assert [n for n in names if n.endswith("-seg")] == list(VARIANTS)
        for alias, stem in (("lf-detr-seg", "lf-detr-n-seg"), ("LF-DETR-n-seg", "lf-detr-n-seg"),
                            ("lfdetr-s-seg", "lf-detr-s-seg"), ("lf-detr-ex-seg.pt",
                                                                  "lf-detr-ex-seg")):
            assert native_variant(alias) == stem

    @staticmethod
    def test_sizes_grow():
        sizes = [sum(p.numel() for p in build(f"lf-detr-{v}-seg").parameters())
                 for v in ("n", "s", "ex")]
        assert sizes == sorted(sizes)

    @staticmethod
    def test_needs_a_prototype_only_stencil_head():
        base = build()
        with pytest.raises(ModelError, match="dense_coefficients: false"):
            LofopDETRSegment(base.backbone, base.neck, base.head,
                             StencilHead(width=96, num_prototypes=8))
        with pytest.raises(ModelError, match="requires a StencilHead"):
            LofopDETRSegment(base.backbone, base.neck, base.head, torch.nn.Identity())
        assert not hasattr(StencilHead(width=96, dense_coefficients=False), "coeff_tower")

    @staticmethod
    @pytest.mark.parametrize("with_masks", [True, False])
    def test_losses_reach_every_parameter(with_masks):
        torch.manual_seed(0)
        model = build().train()
        losses = model.compute_losses(torch.rand(2, 3, SIZE, SIZE), targets(with_masks))
        assert set(losses) == {"cls", "box", "giou", "dn_cls", "dn_box", "dn_giou", "mask",
                               "total"}
        assert all(torch.isfinite(v) for v in losses.values())
        assert (float(losses["mask"]) > 0) == with_masks
        losses["total"].backward()
        # Even a box-only batch keeps the mask branch in the graph (DDP-safe).
        assert [n for n, p in model.named_parameters() if p.grad is None] == []

    @staticmethod
    def test_learns_a_mask():
        torch.manual_seed(0)
        model = build(num_classes=3).train()
        image = torch.rand(1, 3, SIZE, SIZE)
        target = targets()[:1]
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        first = None
        for _ in range(40):
            loss = model.compute_losses(image, target)["mask"]
            first = float(loss) if first is None else first
            optimizer.zero_grad()
            model.compute_losses(image, target)["total"].backward()
            optimizer.step()
        assert float(model.compute_losses(image, target)["mask"]) < 0.5 * first

    @staticmethod
    def test_masks_stay_inside_their_boxes():
        torch.manual_seed(0)
        model = confident_masks(build()).eval()
        model.score_threshold, model.max_detections = 0.0, 20
        [result] = model.predict(torch.rand(1, 3, SIZE, SIZE))
        assert result["masks"].any()
        for box, mask in zip(result["boxes"], result["masks"]):
            ys, xs = mask.nonzero(as_tuple=True)
            if ys.numel():
                assert xs.min() >= box[0].floor() - 2 and xs.max() <= box[2].ceil() + 2
                assert ys.min() >= box[1].floor() - 2 and ys.max() <= box[3].ceil() + 2

    @staticmethod
    def test_detections_match_the_detection_path():
        # Masks are added on top: boxes, scores and labels equal LFDETR.predict's.
        torch.manual_seed(0)
        model = build().eval()
        model.score_threshold = 0.0
        images = torch.rand(2, 3, SIZE, SIZE)
        with_masks = model.predict(images)
        plain = LFDETR.predict(model, images)
        for a, b in zip(with_masks, plain):
            for key in ("boxes", "scores", "labels"):
                assert torch.equal(a[key], b[key])


class TestSdk:
    @staticmethod
    def test_trains_on_polygons_and_returns_masks(tmp_path):
        from PIL import Image

        Image.new("RGB", (80, 40), (30, 30, 30)).save(tmp_path / "wide.png")
        ann = BoxAnnotation(bbox=(10.0, 5.0, 50.0, 35.0), category_id=1,
                            segmentation=[[10.0, 5.0, 50.0, 5.0, 50.0, 35.0, 10.0, 35.0]])
        dataset = Dataset("wide", [Category(1, "thing")], image_root=tmp_path)
        dataset.add_sample(Sample(image="wide.png", width=80, height=40, annotations=[ann]))

        model = LOFOP("lf-detr-seg", num_classes=1, image_size=SIZE, device="cpu")
        assert model._task_extras()["include_masks"]
        model.train(train_data=dataset, epochs=1, batch_size=1, workers=0, amp=False,
                    checkpoint_dir=tmp_path / "run")
        result = model.predict(tmp_path / "wide.png", conf=0.0)[0]
        assert result.masks is not None and result.masks.shape[1:] == (40, 80)
        again = LOFOP(tmp_path / "run" / "last.pt", device="cpu")
        assert isinstance(again.model, LofopDETRSegment)


# ------------------------------------------------------------------ export


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    model = LOFOP("lf-detr-seg", class_names=["cat", "dog"], image_size=SIZE, device="cpu")
    confident_masks(model.model)
    path = model.export(tmp_path_factory.mktemp("lfseg") / "lf-detr-seg.onnx", nms_free=True)
    return model, path


class TestExport:
    @staticmethod
    def test_graph_and_contract(exported):
        import onnx

        _, path = exported
        proto = onnx.load(str(path))
        assert [o.name for o in proto.graph.output] == [
            "boxes", "scores", "query_index", "coefficients", "prototypes",
        ]
        meta = {p.key[len("lofop."):]: json.loads(p.value) for p in proto.metadata_props}
        assert meta["task"] == "segment" and meta["output_format"] == "query"
        assert meta["mask_threshold"] == 0.5
        assert meta["preprocess"] == {"resize": "letterbox"}
        assert meta["box_format"] == "xyxy" and meta["score_kind"] == "probabilities"

    @staticmethod
    def test_runtime_masks_match_pytorch(exported, tmp_path):
        np = pytest.importorskip("numpy")
        from PIL import Image

        model, path = exported
        image_path = tmp_path / "scene.png"
        rng = np.random.RandomState(3)
        Image.fromarray((rng.rand(70, 130, 3) * 255).astype("uint8")).save(image_path)
        want = model.predict(str(image_path), conf=0.005)[0]
        runtime = LOFOP(path)
        assert runtime.runtime.task == "segment"
        got = runtime.predict(str(image_path), conf=0.005)[0]
        assert len(got.boxes) == len(want.boxes) > 10
        # Untrained scores near-tie, so backends may order slots differently:
        # pair detections by box before comparing their masks.
        want_boxes = np.asarray(want.boxes)
        for box, mask in zip(got.boxes, got.masks):
            match = np.abs(want_boxes - np.asarray(box)).max(axis=1).argmin()
            assert np.allclose(want_boxes[match], box, atol=1e-3)
            disagree = (np.asarray(want.masks[match]) != np.asarray(mask)).mean()
            assert disagree < 0.01
        assert np.asarray(got.masks).any()
        assert got.masks.shape[1:] == (70, 130)

    @staticmethod
    def test_nms_free_requests_the_models_cannot_meet(tmp_path):
        with pytest.raises(LofopError, match="nms_free=True needs an NMS-free model"):
            LOFOP("lofop-n-v1", image_size=64, device="cpu").export(
                tmp_path / "dense.onnx", nms_free=True)
        with pytest.raises(LofopError, match="this model is NMS-free"):
            LOFOP("lf-detr-seg", image_size=SIZE, device="cpu").export(
                tmp_path / "q.onnx", nms_free=False)
        assert not list(tmp_path.iterdir())  # rejected before any work

    @staticmethod
    def test_cpp_sdk_reads_the_boxes(exported, tmp_path):
        import os
        import subprocess

        np = pytest.importorskip("numpy")
        from PIL import Image

        binary = os.environ.get("LOFOP_CPP_PARITY_DUMP")
        if not binary:
            pytest.skip("set LOFOP_CPP_PARITY_DUMP to the built lofop_parity_dump")
        model, path = exported
        rng = np.random.RandomState(4)
        image = Image.fromarray((rng.rand(70, 130, 3) * 255).astype("uint8"))
        image.save(tmp_path / "scene.ppm")
        image.save(tmp_path / "scene.png")
        out = subprocess.run([binary, str(path), str(tmp_path / "scene.ppm"), "0.005", "300"],
                             capture_output=True, text=True, check=True).stdout
        rows = [line.split("\t")[0].split() for line in out.splitlines()]
        got = LOFOP(path).predict(str(tmp_path / "scene.png"), conf=0.005)[0]
        assert len(rows) == len(got.boxes)
        assert sorted(int(r[0]) for r in rows) == sorted(got.labels)
