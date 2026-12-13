"""Tests for mask/keypoint targets in the torch data bridge and SDK training."""

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from lofop.data.dataset import BoxAnnotation, Category, Dataset, Sample  # noqa: E402
from lofop.training.torch_data import DetectionTorchDataset  # noqa: E402


def tiny_dataset(
    tmp_path, *, with_polygons=False, with_keypoints=False, images=2, keypoint_names=None,
):
    root = tmp_path / "images"
    root.mkdir(exist_ok=True)
    category = Category(1, "thing", keypoint_names=keypoint_names)
    dataset = Dataset("tiny", [category], image_root=root)
    for i in range(images):
        Image.new("RGB", (32, 32), (i * 40 % 255, 100, 50)).save(root / f"{i}.png")
        ann = BoxAnnotation(bbox=(4.0, 4.0, 24.0, 24.0), category_id=1)
        if with_polygons:
            ann.segmentation = [[4.0, 4.0, 24.0, 4.0, 24.0, 24.0, 4.0, 24.0]]
        if with_keypoints:
            ann.keypoints = [(8.0, 8.0, 2), (20.0, 20.0, 2), (0.0, 0.0, 0)]
        dataset.add_sample(Sample(image=f"{i}.png", width=32, height=32, annotations=[ann]))
    return dataset


class TestMaskTargets:
    @staticmethod
    def test_polygon_rasterized_at_quarter_resolution(tmp_path):
        ds = DetectionTorchDataset(
            tiny_dataset(tmp_path, with_polygons=True), image_size=64, include_masks=True
        )
        _, target = ds[0]
        masks = target["masks"]
        assert masks.shape == (1, 16, 16)
        # Polygon covers pixels 4..24 of 32 -> mask cells ~2..12 of 16.
        assert masks[0, 8, 8] == 1.0 and masks[0, 0, 0] == 0.0

    @staticmethod
    def test_box_fallback_when_no_polygons(tmp_path):
        ds = DetectionTorchDataset(
            tiny_dataset(tmp_path), image_size=64, include_masks=True
        )
        _, target = ds[0]
        assert target["masks"].shape == (1, 16, 16)
        assert target["masks"].sum() > 0

    @staticmethod
    def test_flip_flips_masks_with_boxes(tmp_path):
        ds = DetectionTorchDataset(
            tiny_dataset(tmp_path, with_polygons=True), image_size=64,
            augment=True, flip_probability=1.0, include_masks=True,
        )
        _, target = ds[0]
        # Square polygon centered symmetrically: flipped box must still match
        # the flipped mask's occupied columns.
        masks = target["masks"]
        occupied = masks[0].sum(dim=0).nonzero().squeeze(1)
        x1, x2 = target["boxes"][0][0] / 4, target["boxes"][0][2] / 4
        assert x1 - 1.5 <= occupied.min() <= x1 + 1.5
        assert x2 - 1.5 <= occupied.max() <= x2 + 1.5


class TestKeypointTargets:
    @staticmethod
    def test_scaled_to_image_size(tmp_path):
        ds = DetectionTorchDataset(
            tiny_dataset(tmp_path, with_keypoints=True), image_size=64,
            include_keypoints=True,
        )
        _, target = ds[0]
        kp = target["keypoints"]
        assert kp.shape == (1, 3, 3)
        assert kp[0, 0].tolist() == [16.0, 16.0, 2.0]  # 8 * (64/32)
        assert kp[0, 2, 2] == 0.0  # unlabeled keypoint preserved

    @staticmethod
    def test_flip_disabled_without_keypoint_names(tmp_path):
        ds = DetectionTorchDataset(
            tiny_dataset(tmp_path, with_keypoints=True), image_size=64,
            augment=True, flip_probability=1.0, include_keypoints=True,
        )
        assert ds.flip_index is None
        _, target = ds[0]
        assert target["boxes"][0][0] == pytest.approx(8.0)  # unflipped

    @staticmethod
    def test_named_keypoints_flip_and_swap_sides(tmp_path):
        dataset = tiny_dataset(
            tmp_path, with_keypoints=True, keypoint_names=("left_hand", "right_hand", "nose"),
        )
        ds = DetectionTorchDataset(
            dataset, image_size=64, augment=True, flip_probability=1.0,
            include_keypoints=True,
        )
        assert ds.flip_index == [1, 0, 2]
        _, target = ds[0]
        kp = target["keypoints"][0]
        # Left hand (16, 16) and right hand (40, 40) mirror to x = 48 and 24 and
        # trade places; the unlabelled nose stays at the origin.
        assert kp.tolist() == [[24.0, 40.0, 2.0], [48.0, 16.0, 2.0], [0.0, 0.0, 0.0]]
        assert target["boxes"][0].tolist() == pytest.approx([16.0, 8.0, 56.0, 48.0])

    @staticmethod
    def test_explicit_flip_index_wins(tmp_path):
        ds = DetectionTorchDataset(
            tiny_dataset(tmp_path, with_keypoints=True), image_size=64,
            include_keypoints=True, flip_index=[0, 1, 2],
        )
        assert ds.flip_index == [0, 1, 2]

    @staticmethod
    @pytest.mark.parametrize("extra", ["include_masks", "include_keypoints"])
    def test_strong_augment_carries_task_targets(tmp_path, extra):
        dataset = tiny_dataset(tmp_path, with_polygons=True, with_keypoints=True, images=4)
        ds = DetectionTorchDataset(
            dataset, image_size=64, strong_augment=True, mosaic_probability=1.0,
            **{extra: True},
        )
        image, target = ds[0]
        assert image.shape == (3, 64, 64)
        assert len(target["boxes"]) == 4  # one object from each mosaic tile
        if extra == "include_masks":
            assert target["masks"].shape == (4, 16, 16)
        else:
            assert target["keypoints"].shape == (4, 3, 3)

    @staticmethod
    def test_default_path_unchanged(tmp_path):
        _, target = DetectionTorchDataset(tiny_dataset(tmp_path), image_size=64)[0]
        assert sorted(target) == ["boxes", "labels"]


class TestSdkTraining:
    @pytest.mark.parametrize("variant,key", [("n-seg", "masks"), ("n-pose", "keypoints")])
    def test_train_and_predict_task_variant(self, tmp_path, variant, key):
        from lofop import Detector

        torch.manual_seed(0)
        data = tiny_dataset(
            tmp_path, with_polygons=True, with_keypoints=True, images=4
        )
        detector = Detector(
            variant, num_classes=1, image_size=64, device="cpu", num_keypoints=3
        )
        detector.train(
            train_data=data, epochs=1, batch_size=2, workers=0,
            checkpoint_dir=tmp_path / "ck",
        )
        [result] = detector.predict(
            data.image_path(data.samples[0]), score_threshold=0.0
        )
        assert getattr(result, key) is not None
