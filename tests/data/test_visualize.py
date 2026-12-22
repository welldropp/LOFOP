"""Tests for dataset visualization (torch-free, Pillow only)."""

import pytest
from PIL import Image

from lofop.data import (
    draw_boxes,
    draw_keypoints,
    draw_masks,
    render_sample,
    tile_images,
    visualize_dataset,
)


class TestDrawBoxes:
    @staticmethod
    def _image():
        return Image.new("RGB", (100, 80), color=(10, 10, 10))

    @staticmethod
    def test_returns_new_image_same_size():
        source = TestDrawBoxes._image()
        out = draw_boxes(source, [(10, 10, 40, 40)])
        assert isinstance(out, Image.Image)
        assert out.size == source.size
        # Source is not mutated (drawing changes pixels; a copy leaves it alone).
        assert source.getpixel((25, 25)) == (10, 10, 10)

    @staticmethod
    def test_box_changes_pixels():
        out = draw_boxes(TestDrawBoxes._image(), [(10, 10, 40, 40)], width=3)
        # Some pixel on the rectangle outline must differ from the background.
        assert any(out.getpixel((x, 10)) != (10, 10, 10) for x in range(10, 41))

    @staticmethod
    def test_caption_with_names_and_scores():
        # Just exercises the label/score/name path end to end without error.
        out = draw_boxes(
            TestDrawBoxes._image(), [(5, 20, 60, 70)], labels=[1], scores=[0.9],
            class_names=["cat", "dog"],
        )
        assert out.size == (100, 80)

    @staticmethod
    def test_handles_no_boxes():
        out = draw_boxes(TestDrawBoxes._image(), [])
        assert out.size == (100, 80)


class TestRenderDataset:
    @staticmethod
    def test_render_sample(canonical_dataset):
        sample = canonical_dataset.samples[0]
        out = render_sample(canonical_dataset, sample)
        assert out.size == (sample.width, sample.height)

    @staticmethod
    def test_visualize_dataset_writes_files(canonical_dataset, tmp_path):
        paths = visualize_dataset(canonical_dataset, tmp_path / "vis")
        assert len(paths) == len(canonical_dataset)
        assert all(p.is_file() and p.suffix == ".png" for p in paths)

    @staticmethod
    def test_limit(canonical_dataset, tmp_path):
        paths = visualize_dataset(canonical_dataset, tmp_path / "vis", limit=1)
        assert len(paths) == 1


class TestCaptionSwitch:
    @staticmethod
    def test_scores_only_caption_differs_from_named_caption():
        base = Image.new("RGB", (120, 80), (10, 10, 10))
        kwargs = {"labels": [1], "scores": [0.9], "class_names": ["cat", "a-long-name"]}
        named = draw_boxes(base, [(5, 30, 60, 70)], **kwargs)
        bare = draw_boxes(base, [(5, 30, 60, 70)], show_labels=False, **kwargs)
        assert named.tobytes() != bare.tobytes()

    @staticmethod
    def test_no_caption_without_labels_or_scores():
        base = Image.new("RGB", (120, 80), (10, 10, 10))
        plain = draw_boxes(base, [(5, 30, 60, 70)], labels=[0], show_labels=False)
        # Only the outline is drawn: the area above the box stays background.
        assert all(plain.getpixel((x, 20)) == (10, 10, 10) for x in range(5, 60))


class TestDrawMasks:
    @staticmethod
    def test_tints_only_mask_pixels():
        base = Image.new("RGB", (20, 10), (0, 0, 0))
        mask = Image.new("L", (20, 10), 0)
        mask.paste(255, (0, 0, 5, 10))
        out = draw_masks(base, [mask], labels=[0], alpha=1.0)
        assert out.getpixel((2, 5)) == (0xE6, 0x19, 0x4B)  # palette color 0
        assert out.getpixel((15, 5)) == (0, 0, 0)
        assert base.getpixel((2, 5)) == (0, 0, 0)

    @staticmethod
    def test_size_mismatch_is_rejected():
        with pytest.raises(ValueError, match="mask 0"):
            draw_masks(Image.new("RGB", (4, 4)), [Image.new("L", (3, 4))])


class TestDrawKeypoints:
    @staticmethod
    def test_visibility_threshold():
        base = Image.new("RGB", (40, 20), (0, 0, 0))
        points = [[(10.0, 10.0, 2.0), (30.0, 10.0, 0.0)]]
        out = draw_keypoints(base, points, labels=[1])
        assert out.getpixel((10, 10)) != (0, 0, 0)
        assert out.getpixel((30, 10)) == (0, 0, 0)
        strict = draw_keypoints(base, [[(10.0, 10.0, 0.4)]], visibility_threshold=0.5)
        assert strict.getpixel((10, 10)) == (0, 0, 0)


class TestTileImages:
    @staticmethod
    def test_square_grid_with_gaps():
        tiles = [Image.new("RGB", (10, 8), (255, 0, 0)) for _ in range(5)]
        sheet = tile_images(tiles, gap=2)
        # 5 images -> 3 columns x 2 rows.
        assert sheet.size == (3 * 10 + 4 * 2, 2 * 8 + 3 * 2)
        assert sheet.getpixel((2, 2)) == (255, 0, 0)
        assert sheet.getpixel((0, 0)) != (255, 0, 0)

    @staticmethod
    def test_explicit_columns_and_mixed_sizes():
        tiles = [Image.new("RGB", (10, 10)), Image.new("RGB", (6, 4))]
        assert tile_images(tiles, columns=1, gap=0).size == (10, 20)

    @staticmethod
    def test_empty_is_rejected():
        with pytest.raises(ValueError):
            tile_images([])
