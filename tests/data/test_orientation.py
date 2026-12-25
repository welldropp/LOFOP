"""EXIF orientation is applied wherever LOFOP opens an image file (audit A12)."""

from __future__ import annotations

import subprocess
import sys

import pytest
from PIL import Image

from lofop.data.orientation import open_image, open_sample_image, oriented_size

# Stored 120 wide x 60 tall, tagged "rotate 90° clockwise": viewers show 60 x 120.
STORED, SHOWN = (120, 60), (60, 120)


@pytest.fixture
def rotated_jpeg(tmp_path):
    image = Image.new("RGB", STORED, (40, 40, 40))
    image.paste((250, 10, 10), (0, 0, 20, 20))  # a red corner, stored top-left
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / "rotated.jpg"
    image.save(path, exif=exif, quality=95)
    return path


def _red_corner(image: Image.Image) -> tuple[int, int]:
    width, height = image.size
    corners = {(0, 0): (2, 2), (1, 0): (width - 3, 2), (0, 1): (2, height - 3),
               (1, 1): (width - 3, height - 3)}
    return max(corners, key=lambda c: image.getpixel(corners[c])[0])


def test_open_image_shows_the_picture_as_viewers_do(rotated_jpeg):
    image = open_image(rotated_jpeg)

    assert image.size == SHOWN and image.mode == "RGB"
    assert _red_corner(image) == (1, 0)  # rotated 90° clockwise: top-left -> top-right


def test_oriented_size_reads_the_tag_without_decoding(rotated_jpeg, tmp_path):
    with Image.open(rotated_jpeg) as handle:
        assert oriented_size(handle) == SHOWN
    plain = tmp_path / "plain.png"
    Image.new("RGB", STORED).save(plain)
    with Image.open(plain) as handle:
        assert oriented_size(handle) == STORED


@pytest.mark.parametrize(("recorded", "expected"), [(SHOWN, SHOWN), (STORED, STORED)])
def test_sample_images_follow_the_annotations_size(rotated_jpeg, recorded, expected):
    # Labelled as shown -> rotate; labelled on the stored pixels -> leave as stored.
    assert open_sample_image(rotated_jpeg, *recorded).size == expected


def test_runtime_and_sdk_predict_on_the_shown_picture(rotated_jpeg):
    from lofop import LOFOP
    from lofop.runtime import Image as RuntimeImage

    assert RuntimeImage.load(rotated_jpeg).size == SHOWN
    result = LOFOP("lofop-n").predict(str(rotated_jpeg))[0]
    assert tuple(result.orig_shape) == (SHOWN[1], SHOWN[0])  # (height, width)


def test_yolo_labels_are_read_against_the_shown_size(rotated_jpeg, tmp_path):
    from lofop.data import load_dataset

    root = tmp_path / "yolo"
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir()
    rotated_jpeg.rename(root / "images" / "a.jpg")
    (root / "labels" / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    (root / "classes.txt").write_text("thing\n")

    sample = load_dataset("yolo", root).samples[0]

    assert (sample.width, sample.height) == SHOWN
    assert sample.annotations[0].bbox == pytest.approx((15.0, 30.0, 45.0, 90.0))


def test_orientation_helpers_stay_torch_free():
    code = (
        "import sys; import lofop.data.orientation, lofop.runtime; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("kind", ["EPS", "PCX", "TGA"])
def test_a_photo_name_does_not_open_other_formats(tmp_path, kind):
    # Pillow goes by content: PostScript named photo.jpg could start Ghostscript.
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (8, 8)).save(path, format=kind)
    with pytest.raises(OSError, match="cannot identify"):
        open_image(path)
    with pytest.raises(OSError, match="cannot identify"):
        open_sample_image(path, 8, 8)


@pytest.mark.parametrize("suffix", [".jpg", ".png", ".bmp", ".gif", ".tif", ".webp", ".ppm"])
def test_every_documented_format_opens(tmp_path, suffix):
    path = tmp_path / f"photo{suffix}"
    Image.new("RGB", (8, 8), (200, 0, 0)).save(path)
    assert open_image(path).size == (8, 8)
