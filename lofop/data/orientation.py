"""EXIF orientation: read image files the way viewers show them.

Cameras and phones often store a photo sideways and record "rotate 90°" in its
EXIF orientation tag. Every viewer applies the tag; Pillow does not. These
helpers apply it wherever LOFOP opens an image file, so predictions, crops and
plots line up with the picture the user sees. Torch-free.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps

from lofop.data.pixels import to_rgb

__all__ = ["has_orientation", "open_file", "open_image", "open_sample_image", "oriented_size"]

_ORIENTATION_TAG = 0x0112
# Orientations 5-8 swap width and height.
_TRANSPOSED = {5, 6, 7, 8}
# The picture formats LOFOP reads. Pillow alone tries about forty and goes by the
# content, not the name: a "photo.jpg" that is really PostScript can start Ghostscript,
# and most of its security fixes are for formats no camera writes. PPM covers PBM,
# PGM and PNM; JPEG covers the multi-picture files of phones.
_FORMATS = ("JPEG", "PNG", "BMP", "GIF", "TIFF", "WEBP", "PPM", "AVIF", "JPEG2000")


def _orientation(image: Image.Image) -> int:
    try:
        return int(image.getexif().get(_ORIENTATION_TAG, 1))
    except (AttributeError, OSError, ValueError, TypeError):
        return 1


def has_orientation(image: Image.Image) -> bool:
    """Whether viewers show ``image`` turned or mirrored, read without decoding pixels."""
    return _orientation(image) in range(2, 9)


def open_file(path: str | Path) -> Image.Image:
    """``Image.open`` for the picture formats LOFOP reads, and no others.

    Raises:
        OSError: If the file cannot be opened or is not one of those formats.
    """
    return Image.open(path, formats=_FORMATS)


def open_image(path: str | Path) -> Image.Image:
    """Decode ``path`` to 8-bit RGB with its EXIF orientation applied.

    Raises:
        OSError: If the file cannot be opened or decoded (as :func:`open_file`).
    """
    with open_file(path) as handle:
        return to_rgb(ImageOps.exif_transpose(handle), handle.format)


def oriented_size(image: Image.Image) -> tuple[int, int]:
    """``(width, height)`` of ``image`` as viewers show it, without decoding pixels."""
    width, height = image.size
    return (height, width) if _orientation(image) in _TRANSPOSED else (width, height)


def open_sample_image(path: str | Path, width: int, height: int) -> Image.Image:
    """Decode a dataset image in the orientation its annotations use.

    Annotation tools differ: some label the picture as shown, others the
    pixels as stored. The recorded ``width`` x ``height`` decides: the
    orientation is applied unless only the stored pixels match that size.
    """
    with open_file(path) as handle:
        handle.load()
        stored = handle.size
        if stored == (width, height) and oriented_size(handle) != (width, height):
            return to_rgb(handle)
        return to_rgb(ImageOps.exif_transpose(handle), handle.format)
