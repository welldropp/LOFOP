"""Tests for the detection augmentation ops and their dataset wiring."""

import random

import pytest

torch = pytest.importorskip("torch")

from lofop.training.augment import (  # noqa: E402
    color_jitter,
    flip_targets,
    horizontal_flip,
    keypoint_flip_index,
    mosaic,
    mosaic_targets,
)


def _item(size=64, num_boxes=2, seed=0):
    generator = torch.Generator().manual_seed(seed)
    image = torch.rand(3, size, size, generator=generator)
    boxes = torch.tensor([[4.0 + i * 10, 6.0, 24.0 + i * 10, 30.0] for i in range(num_boxes)])
    labels = torch.arange(num_boxes, dtype=torch.long)
    return image, boxes, labels


class TestHorizontalFlip:
    @staticmethod
    def test_boxes_mirrored():
        image, boxes, _ = _item()
        flipped_image, flipped = horizontal_flip(image, boxes, width=64)
        assert torch.equal(flipped_image, torch.flip(image, dims=[2]))
        assert flipped[0, 0] == pytest.approx(64 - boxes[0, 2].item())
        assert flipped[0, 2] == pytest.approx(64 - boxes[0, 0].item())
        # widths preserved
        assert torch.allclose(flipped[:, 2] - flipped[:, 0], boxes[:, 2] - boxes[:, 0])

    @staticmethod
    def test_empty_boxes_ok():
        image, _, _ = _item()
        _, out = horizontal_flip(image, torch.zeros((0, 4)), width=64)
        assert out.shape == (0, 4)


class TestColorJitter:
    @staticmethod
    def test_range_and_shape():
        image, _, _ = _item()
        out = color_jitter(image)
        assert out.shape == image.shape
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

    @staticmethod
    def test_changes_pixels():
        random.seed(3)
        image, _, _ = _item()
        out = color_jitter(image)
        assert not torch.equal(out, image)

    @staticmethod
    def test_zero_strength_is_identity():
        image, _, _ = _item()
        out = color_jitter(image, brightness=0.0, contrast=0.0, saturation=0.0)
        assert torch.allclose(out, image, atol=1e-6)


class TestMosaic:
    @staticmethod
    def test_output_geometry():
        items = [_item(seed=s) for s in range(4)]
        image, boxes, labels = mosaic(items, image_size=64)
        assert image.shape == (3, 64, 64)
        assert len(boxes) == len(labels)
        if boxes.numel():
            assert float(boxes.min()) >= 0.0
            assert float(boxes.max()) <= 64.0

    @staticmethod
    def test_boxes_scaled_into_quadrants():
        items = [_item(seed=s, num_boxes=1) for s in range(4)]
        _, boxes, _ = mosaic(items, image_size=64)
        # one box per quadrant survives (source boxes are 20px, half-scale 10px)
        assert len(boxes) == 4
        quadrant_hits = {(bool(b[0] >= 32), bool(b[1] >= 32)) for b in boxes}
        assert len(quadrant_hits) == 4

    @staticmethod
    def test_requires_four():
        with pytest.raises(ValueError):
            mosaic([_item()], image_size=64)


class TestDatasetWiring:
    @staticmethod
    def _dataset(tmp_path, strong):
        from PIL import Image

        from lofop.data.dataset import BoxAnnotation, Category, Dataset, Sample
        from lofop.training import DetectionTorchDataset

        root = tmp_path / "imgs"
        root.mkdir()
        canonical = Dataset("aug", [Category(1, "thing")], image_root=root)
        for i in range(6):
            Image.new("RGB", (80, 60), (i * 30 % 255, 90, 40)).save(root / f"{i}.png")
            canonical.add_sample(Sample(
                image=f"{i}.png", width=80, height=60,
                annotations=[BoxAnnotation(bbox=(10.0, 10.0, 50.0, 40.0), category_id=1)],
            ))
        return DetectionTorchDataset(
            canonical, image_size=64, augment=True, strong_augment=strong,
        )

    @staticmethod
    def test_default_path_unchanged(tmp_path):
        dataset = TestDatasetWiring._dataset(tmp_path, strong=False)
        image, target = dataset[0]
        assert image.shape == (3, 64, 64)
        assert target["boxes"].shape == (1, 4)

    @staticmethod
    def test_strong_augment_yields_valid_items(tmp_path):
        random.seed(0)
        dataset = TestDatasetWiring._dataset(tmp_path, strong=True)
        for index in range(len(dataset)):
            image, target = dataset[index]
            assert image.shape == (3, 64, 64)
            assert float(image.min()) >= 0.0 and float(image.max()) <= 1.0
            boxes = target["boxes"]
            assert len(boxes) == len(target["labels"])
            if boxes.numel():
                assert float(boxes.min()) >= 0.0 and float(boxes.max()) <= 64.0


COCO_KEYPOINTS = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip",
    "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
)


class TestKeypointFlipIndex:
    @staticmethod
    def test_coco_person_pairs():
        assert keypoint_flip_index(COCO_KEYPOINTS) == [
            0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
        ]

    @staticmethod
    def test_case_and_separators():
        names = ("Left Wing", "Right Wing", "LEFT-FOOT", "RIGHT-FOOT", "tail")
        assert keypoint_flip_index(names) == [1, 0, 3, 2, 4]

    @staticmethod
    def test_words_that_merely_contain_a_side_are_kept():
        assert keypoint_flip_index(("leftover", "rightmost")) == [0, 1]

    @staticmethod
    def test_a_missing_counterpart_disables_the_flip():
        assert keypoint_flip_index(("left_eye", "nose")) is None


class TestTaskTargets:
    @staticmethod
    def _items(size=64, mask_size=16):
        items = []
        for i in range(4):
            mask = torch.zeros(1, mask_size, mask_size)
            mask[0, 4:12, 4:12] = 1.0
            items.append((torch.full((3, size, size), i / 4), {
                "boxes": torch.tensor([[16.0, 16.0, 48.0, 48.0]]),
                "labels": torch.tensor([i]),
                "masks": mask,
                "keypoints": torch.tensor([[[32.0, 32.0, 2.0], [0.0, 0.0, 0.0]]]),
            }))
        return items

    def test_mosaic_matches_the_box_only_mosaic(self):
        items = self._items()
        random_boxes = [(image, t["boxes"], t["labels"]) for image, t in items]
        image, boxes, labels = mosaic(random_boxes, 64)
        image2, target = mosaic_targets(items, 64)
        assert torch.equal(image, image2)
        assert torch.equal(boxes, target["boxes"]) and torch.equal(labels, target["labels"])

    def test_masks_and_keypoints_follow_their_tile(self):
        _, target = mosaic_targets(self._items(), 64)
        # Tile 1 is the top-right quadrant: its box centre (32, 32) lands on (48, 16).
        assert target["boxes"][1].tolist() == [40.0, 8.0, 56.0, 24.0]
        assert target["keypoints"][1].tolist() == [[48.0, 16.0, 2.0], [0.0, 0.0, 0.0]]
        mask = target["masks"][1]
        rows, cols = mask.nonzero(as_tuple=True)
        assert (rows.min(), rows.max(), cols.min(), cols.max()) == (2, 5, 10, 13)
        assert mask[:, :8].sum() == 0  # nothing leaks into the left half

    def test_degenerate_objects_drop_from_every_target(self):
        items = self._items()
        items[0][1]["boxes"] = torch.tensor([[10.0, 10.0, 11.0, 30.0]])  # 1 px wide
        _, target = mosaic_targets(items, 64)
        assert len(target["boxes"]) == len(target["masks"]) == len(target["keypoints"]) == 3
        assert target["labels"].tolist() == [1, 2, 3]

    @staticmethod
    def test_flip_targets_mirrors_and_swaps():
        image = torch.zeros(3, 8, 8)
        target = {
            "boxes": torch.tensor([[1.0, 1.0, 3.0, 3.0]]),
            "labels": torch.tensor([0]),
            "masks": torch.eye(4).unsqueeze(0),
            "keypoints": torch.tensor([[[1.0, 2.0, 2.0], [3.0, 4.0, 1.0], [0.0, 0.0, 0.0]]]),
        }
        _, out = flip_targets(image, target, 8, flip_index=[1, 0, 2])
        assert out["boxes"].tolist() == [[5.0, 1.0, 7.0, 3.0]]
        assert torch.equal(out["masks"][0], torch.eye(4).flip(-1))
        assert out["keypoints"].tolist() == [[[5.0, 4.0, 1.0], [7.0, 2.0, 2.0], [0.0, 0.0, 0.0]]]

    @staticmethod
    def test_flipping_keypoints_needs_an_index():
        target = {"boxes": torch.zeros(1, 4), "labels": torch.zeros(1, dtype=torch.long),
                  "keypoints": torch.ones(1, 2, 3)}
        with pytest.raises(ValueError, match="flip_index"):
            flip_targets(torch.zeros(3, 4, 4), target, 4)
