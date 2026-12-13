"""Developer tools on lofop.Detector: summary(), preview_batch(), predict(save=True)."""

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

import lofop.sdk as sdk  # noqa: E402
from lofop import Detector  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.core.table import format_bytes  # noqa: E402
from lofop.data import save_dataset  # noqa: E402
from lofop.data.dataset import BoxAnnotation, Category, Dataset, Sample  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.utils import count_flops  # noqa: E402

TINY = {
    "model": {
        "type": "model/LofopDetect",
        "score_threshold": 0.01,
        "backbone": {"type": "backbone/RidgeNet",
                     "widths": [16, 32, 64, 128], "depths": [1, 1, 1, 1]},
        "neck": {"type": "neck/DeltaFusion", "in_channels": [32, 64, 128], "width": 32},
        "head": {"type": "head/ApexHead", "num_classes": 2, "width": 32, "num_convs": 1},
    }
}
SIZE = 64


def tiny_detector(**kwargs):
    return Detector(TINY, image_size=SIZE, device="cpu", **kwargs)


def stub(detector, output):
    detector.model.predict = lambda images: [dict(output)]
    return detector


def scene():
    """A 128x64 image: letterboxes to scale 0.5 with 16 px bands at SIZE 64."""
    return Image.new("RGB", (128, 64), (40, 40, 40))


def dense_output():
    return {
        "boxes": torch.tensor([[8.0, 20.0, 40.0, 44.0]]),
        "scores": torch.tensor([0.9]),
        "labels": torch.tensor([1]),
    }


def pixel(image, x, y):
    return image.convert("RGB").getpixel((x, y))


@pytest.fixture(scope="module")
def coco_on_disk(tmp_path_factory):
    root = tmp_path_factory.mktemp("preview")
    dataset = generate_shapes_dataset(root, num_images=6, image_size=64, seed=7)
    save_dataset(dataset, "coco", root / "ann.json")
    return dataset, root


def task_dataset(tmp_path):
    """One image whose annotation carries a polygon and three keypoints."""
    Image.new("RGB", (80, 40), (30, 30, 30)).save(tmp_path / "wide.png")
    ann = BoxAnnotation(
        bbox=(10.0, 5.0, 50.0, 35.0), category_id=1,
        segmentation=[[10.0, 5.0, 50.0, 5.0, 50.0, 35.0, 10.0, 35.0]],
        keypoints=[(20.0, 10.0, 2), (40.0, 30.0, 1), (7.0, 9.0, 0)],
    )
    dataset = Dataset("wide", [Category(1, "thing")], image_root=tmp_path)
    dataset.add_sample(Sample(image="wide.png", width=80, height=40, annotations=[ann]))
    return dataset


def row(text, label):
    """The table line of the layer called ``label`` (``"backbone (RidgeNetV2)"``)."""
    return next(line for line in text.splitlines() if line.startswith(f"│ {label}")
                or line.startswith(f" {label}"))


class TestSummary:
    @staticmethod
    def test_prints_and_returns_the_same_keras_table(capsys):
        det = tiny_detector()
        text = det.summary(ascii=False)
        assert capsys.readouterr().out.strip() == text.strip()
        assert text.splitlines()[0] == (
            f'Model: "{det.name}" (detect, input: (1, 3, {SIZE}, {SIZE}), device: cpu, '
            "fused: no)")
        header = text.splitlines()[2]
        assert header.startswith("┃ Layer (type)") and "┃ Output Shape" in header
        assert header.endswith("Param # ┃") and "Trainable" not in header

    @staticmethod
    def test_names_tasks_and_fused_state_in_the_title():
        det = Detector("lofop-n", num_classes=3, image_size=SIZE, device="cpu")
        assert det.name == "lofop-n" and det.task == "detect" and not det.fused
        assert det.summary(depth=1).startswith('Model: "lofop-n" (detect,')
        det.fuse()
        assert det.fused and "fused: yes)" in det.summary(depth=1).splitlines()[0]
        assert Detector("n-seg", num_classes=3, device="cpu").task == "segment"
        assert Detector("lofop-pos", num_classes=1, device="cpu").name == "lofop-pos"
        assert Detector("lofop-detect-s", num_classes=3, device="cpu").name == "lofop-s"

    @staticmethod
    def test_checkpoints_keep_their_name(tmp_path):
        path = Detector("lofop-n", num_classes=2, image_size=SIZE, device="cpu").save(
            tmp_path / "best.pt")
        assert Detector(path, device="cpu").name == "lofop-n"

    @staticmethod
    def test_footer_totals_flops_and_sizes():
        det = tiny_detector()
        text = det.summary()
        total = det.num_parameters
        flops = count_flops(det.model, SIZE, forward=det.model.predict)
        footer = text.splitlines()[-4:]
        assert footer[0] == f" Total params: {total:,} ({format_bytes(total * 4)})"
        assert footer[1] == f" Trainable params: {total:,} ({format_bytes(total * 4)})"
        assert footer[2] == " Non-trainable params: 0 (0.00 B)"
        assert footer[3] == (f" Compute: {flops / 1e9:,.2f} GFLOPs | Edge Size: "
                             f"{format_bytes(total * 2)} (FP16) / {format_bytes(total)} (INT8)")

    @staticmethod
    def test_frozen_parameters_are_reported():
        det = tiny_detector()
        for parameter in det.model.backbone.parameters():
            parameter.requires_grad_(False)
        frozen = sum(p.numel() for p in det.model.backbone.parameters())
        text = det.summary(depth=1, show_trainable=True)
        assert f" Non-trainable params: {frozen:,} ({format_bytes(frozen * 4)})" in text
        assert row(text, "backbone").rstrip(" │").endswith("N")
        assert row(text, "head").rstrip(" │").endswith("Y")

    @staticmethod
    def test_ascii_fallback(monkeypatch):
        det = tiny_detector()
        assert "┏" not in det.summary(depth=1, ascii=True)
        monkeypatch.setattr("lofop.core.table.stream_supports_unicode", lambda *a: False)
        auto = det.summary(depth=1)
        assert "┏" not in auto and auto.splitlines()[1].startswith("=")

    @staticmethod
    def test_depth_controls_rows_and_shapes_follow_input_size():
        det = tiny_detector()
        shallow = det.summary(depth=1)
        deep = det.summary(depth=2)
        assert "│   stem (Sequential)" not in shallow
        assert "│   stem (Sequential)" in deep
        # Backbone's stride-8 output at a 96x128 input, batch axis as None.
        wide = det.summary(input_size=(96, 128), depth=1)
        assert "input: (1, 3, 96, 128)" in wide
        assert "(None, 32, 12, 16)" in wide

    @staticmethod
    def test_restores_training_mode_and_rejects_bad_depth():
        det = tiny_detector()
        det.model.train()
        det.summary(depth=1)
        assert det.model.training
        with pytest.raises(LofopError, match="depth"):
            det.summary(depth=0)

    @staticmethod
    @pytest.mark.parametrize(("variant", "label"), [
        ("n-seg", "mask_head (StencilHead)"),
        ("n-pose", "keypoint_head (VertexHead)"),
        ("q-n", "head (SlateHead)"),
    ])
    def test_task_heads_run_in_the_dummy_pass(variant, label):
        det = Detector(f"lofop-{variant}", num_classes=3, image_size=SIZE, device="cpu")
        # Shape column filled in: the head actually executed.
        assert "(None, " in row(det.summary(depth=1), label)


class TestPredictSave:
    @staticmethod
    def test_default_call_is_unchanged(tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        det = stub(tiny_detector(), dense_output())
        [result] = det.predict(scene())
        assert result.save_path is None
        assert not (tmp_path / "runs").exists()
        # The pre-existing keyword still works alone.
        [again] = det.predict(scene(), score_threshold=0.5)
        assert again.boxes == result.boxes

    @staticmethod
    def test_save_writes_rendered_originals(tmp_path):
        det = stub(tiny_detector(class_names=["cat", "dog"]), dense_output())
        source = tmp_path / "street.jpg"
        scene().save(source)
        out = tmp_path / "out" / "nested"
        [result] = det.predict(str(source), save=True, save_dir=out)
        assert result.save_path == out / "street.jpg"
        rendered = Image.open(result.save_path)
        assert rendered.size == (128, 64)
        # Box maps back to (16, 8)-(80, 56); its outline is drawn on the original.
        assert pixel(rendered, 48, 56) != pixel(rendered, 100, 60)
        assert result.boxes == [pytest.approx([16.0, 8.0, 80.0, 56.0])]

    @staticmethod
    def test_existing_files_are_never_overwritten(tmp_path):
        det = stub(tiny_detector(), dense_output())
        source = tmp_path / "frame.png"
        scene().save(source)
        first = det.predict(source, save=True, save_dir=tmp_path / "out")[0].save_path
        stamp = first.read_bytes()
        second = det.predict(source, save=True, save_dir=tmp_path / "out")[0].save_path
        assert second == tmp_path / "out" / "frame_1.png"
        assert first.read_bytes() == stamp

    @staticmethod
    def test_in_memory_inputs_are_numbered(tmp_path):
        det = stub(tiny_detector(), dense_output())
        tensor = torch.full((3, 64, 128), 0.25)
        results = det.predict([scene(), tensor], save=True, save_dir=tmp_path)
        assert [r.save_path.name for r in results] == ["image_0.png", "image_1.png"]
        assert Image.open(results[1].save_path).size == (128, 64)

    @staticmethod
    def test_caption_switches_change_the_picture(tmp_path):
        det = stub(tiny_detector(class_names=["cat", "dog"]), dense_output())
        variants = {}
        for labels in (True, False):
            for conf in (True, False):
                [result] = det.predict(scene(), save=True, save_dir=tmp_path,
                                       show_labels=labels, show_conf=conf)
                variants[(labels, conf)] = Image.open(result.save_path).tobytes()
        assert len(set(variants.values())) == 4

    @staticmethod
    def test_segmentation_masks_are_painted(tmp_path):
        det = Detector("lofop-detect-n-seg", num_classes=3, image_size=SIZE, device="cpu")
        masks = torch.zeros((1, SIZE, SIZE), dtype=torch.bool)
        masks[0, 24:40, 8:24] = True  # content rows 16..48 -> original y 0..64
        stub(det, {**dense_output(), "masks": masks})
        [result] = det.predict(scene(), save=True, save_dir=tmp_path)
        rendered = Image.open(result.save_path)
        # Mask pixel (original x=32, y=32) is tinted; a far pixel is untouched.
        assert pixel(rendered, 32, 32) != (40, 40, 40)
        assert pixel(rendered, 120, 4) == (40, 40, 40)

    @staticmethod
    def test_pose_keypoints_are_dotted(tmp_path):
        det = Detector("lofop-detect-n-pose", num_classes=3, image_size=SIZE, device="cpu",
                       num_keypoints=2)
        keypoints = torch.tensor([[[50.0, 30.0, 0.9], [20.0, 30.0, 0.1]]])
        stub(det, {**dense_output(), "keypoints": keypoints})
        [result] = det.predict(scene(), save=True, save_dir=tmp_path)
        rendered = Image.open(result.save_path)
        # Visible point -> original (100, 28); the low-visibility one is skipped.
        assert pixel(rendered, 100, 28) != (40, 40, 40)
        assert pixel(rendered, 40, 28) == (40, 40, 40)


class TestPreviewBatch:
    @staticmethod
    def test_writes_a_grid_from_disk(coco_on_disk, tmp_path):
        _, root = coco_on_disk
        det = tiny_detector()
        out = det.preview_batch(
            "coco", root / "ann.json", image_root=root, batch_size=4,
            output_path=tmp_path / "deep" / "grid.png",
        )
        assert out == tmp_path / "deep" / "grid.png"
        # 4 tiles -> 2x2 grid of SIZE cells with 4 px gaps.
        assert Image.open(out).size == (2 * SIZE + 3 * 4, 2 * SIZE + 3 * 4)

    @staticmethod
    def test_batch_is_capped_at_dataset_size(coco_on_disk, tmp_path):
        dataset, _ = coco_on_disk
        det = tiny_detector()
        out = det.preview_batch(source=dataset, batch_size=50, strong_augment=False,
                                output_path=tmp_path / "all.png")
        # 6 images -> 3 columns x 2 rows.
        assert Image.open(out).size == (3 * SIZE + 4 * 4, 2 * SIZE + 3 * 4)

    @staticmethod
    def test_dataset_issues_are_logged(coco_on_disk, tmp_path, monkeypatch):
        dataset, root = coco_on_disk
        noisy = Dataset("noisy", dataset.categories, image_root=root)
        for sample in dataset.samples[:2]:
            noisy.add_sample(sample)
        first = dataset.samples[0]
        noisy.add_sample(Sample(image=first.image, width=first.width, height=first.height,
                                annotations=list(first.annotations)))
        warnings = []
        monkeypatch.setattr(sdk.logger, "warning", lambda *args: warnings.append(args))
        tiny_detector().preview_batch(source=noisy, output_path=tmp_path / "p.png")
        assert len(warnings) == 1
        assert "duplicate image entry" in warnings[0][-1]

    @staticmethod
    def test_clean_dataset_logs_no_warning(coco_on_disk, tmp_path, monkeypatch):
        dataset, _ = coco_on_disk
        warnings = []
        monkeypatch.setattr(sdk.logger, "warning", lambda *args: warnings.append(args))
        tiny_detector().preview_batch(source=dataset, output_path=tmp_path / "p.png")
        assert warnings == []

    @staticmethod
    def test_task_targets_are_drawn(tmp_path):
        dataset = task_dataset(tmp_path)
        seg = Detector("lofop-detect-n-seg", num_classes=1, image_size=SIZE, device="cpu")
        out = seg.preview_batch(source=dataset, strong_augment=False,
                                output_path=tmp_path / "seg.png")
        grid = Image.open(out)
        # The polygon fills the box interior; tile origin is the 4 px gap.
        x, y = 4 + 24, 4 + 24  # inside the letterboxed box (8..40, 20..44)
        plain = Image.open(tmp_path / "wide.png").getpixel((0, 0))
        assert pixel(grid, x, y) != plain
        pose = Detector("lofop-detect-n-pose", num_classes=1, image_size=SIZE, device="cpu",
                        num_keypoints=3)
        assert pose.preview_batch(source=dataset, strong_augment=False,
                                  output_path=tmp_path / "pose.png").is_file()

    @staticmethod
    @pytest.mark.parametrize("name", ["lofop-seg", "lofop-pos"])
    def test_strong_recipe_previews_task_targets(tmp_path, name):
        # Mosaic carries masks and keypoints (audit A22), as in train().
        model = Detector(name, num_classes=1, image_size=SIZE, device="cpu")
        out = model.preview_batch(source=task_dataset(tmp_path), output_path=tmp_path / "x.png")
        assert out.is_file()

    @staticmethod
    def test_argument_errors():
        det = tiny_detector()
        with pytest.raises(LofopError, match="source"):
            det.preview_batch()
        with pytest.raises(LofopError, match="batch_size"):
            det.preview_batch(source="ann.json", batch_size=0)
