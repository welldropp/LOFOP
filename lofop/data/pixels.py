"""One rule for turning images and arrays into 8-bit RGB, shared by every path.

``LOFOP("model.pt")``, ``LOFOP("model.onnx")`` and training accept the same
inputs and see the same pixels, because all of them convert here. Pillow alone
would cut off values above 255, so a 16-bit X-ray, thermal or depth image
became almost pure white without a word. Torch-free.
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from lofop.core.exceptions import DataError
from lofop.core.logging import get_logger

__all__ = ["array_to_image", "array_to_uint8", "is_deep", "to_rgb"]

logger = get_logger(__name__)

# Pillow modes that hold more than 8 bits per pixel.
_DEEP_MODES = frozenset({"I", "F", "I;16", "I;16L", "I;16B", "I;16N"})
# Formats whose integer pixels are 16-bit when Pillow opens them as 32-bit "I".
_SIXTEEN_BIT_FORMATS = frozenset({"PNG", "PPM"})
# A 16-bit image that stays below this uses less than a sixteenth of its range.
_DARK_LIMIT = 4096
_warned_dark = False


def is_deep(image: Image.Image) -> bool:
    """Whether ``image`` holds more than 8 bits per channel."""
    return image.mode in _DEEP_MODES


def to_rgb(image: Image.Image, source_format: str | None = None) -> Image.Image:
    """``image`` as 8-bit RGB, with 16-bit pixels scaled down instead of cut off.

    Args:
        image: Any Pillow image. Transparency is dropped.
        source_format: The file format ``image`` came from, when it no longer
            says so itself (``image.format`` is lost by most operations).

    Raises:
        DataError: If a 32-bit image holds values with no known scale.
    """
    if not is_deep(image):
        return image.convert("RGB")
    import numpy as np

    array = np.asarray(image)
    if image.mode == "I":
        sixteen_bit = (source_format or image.format) in _SIXTEEN_BIT_FORMATS
        if array.size and array.min() >= 0 and (sixteen_bit or array.max() > 255) \
                and array.max() <= 65535:
            array = array.astype(np.uint16)
    return array_to_image(array)


def array_to_image(array: Any) -> Image.Image:
    """An RGB Pillow image from an array :func:`array_to_uint8` accepts."""
    pixels = array_to_uint8(array)
    return Image.fromarray(pixels[:, :, 0] if pixels.shape[2] == 1 else pixels).convert("RGB")


def array_to_uint8(array: Any) -> Any:
    """``array`` as ``(height, width, 1 or 3)`` uint8 pixels.

    Accepts HWC arrays with 1 (gray), 2 (gray + alpha), 3 (RGB) or 4 (RGBA)
    channels, and HW gray arrays; alpha is dropped. Values are read by dtype:

    * ``uint8``: as they are; ``bool``: 0 and 255;
    * ``uint16``: the full range 0-65535 scaled to 0-255 (the high byte);
    * floats: 0-1, or 0-255 when the largest value is above 2;
    * other integers: 0-255.

    Raises:
        DataError: If the shape or the values fit none of these.
    """
    import numpy as np

    array = np.asarray(array)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3 or array.shape[2] not in (1, 2, 3, 4):
        raise DataError("Image arrays must be height x width x channels with 1 to 4 channels, "
                        "or height x width", context={"shape": list(array.shape)})
    if not array.size:
        raise DataError("Image needs positive dimensions",
                        context={"width": array.shape[1], "height": array.shape[0]})
    if array.shape[2] in (2, 4):  # the last channel is transparency
        array = array[:, :, :-1]
    if array.dtype == np.uint8:
        return array
    if array.dtype == np.bool_:
        return array.astype(np.uint8) * 255
    if array.dtype == np.uint16:
        _warn_if_dark(int(array.max()))
        return (array >> 8).astype(np.uint8)
    kind, low, high = array.dtype.kind, 0.0, 0.0
    if kind in "iuf":
        low, high = float(array.min()), float(array.max())
        if kind == "f" and low >= -0.5 and high <= 2.0:  # 0-1, a little overshoot allowed
            return (np.clip(array, 0, 1) * 255).round().astype(np.uint8)
        if low >= 0 and high <= 255:
            return array.round().astype(np.uint8)
    raise DataError(
        "Cannot tell the brightness scale of this image; convert it to 8 bits (0-255), "
        "to uint16 (0-65535) or to floats from 0 to 1",
        context={"dtype": str(array.dtype), "min": low, "max": high},
    )


def _warn_if_dark(peak: int) -> None:
    global _warned_dark
    if 0 < peak < _DARK_LIMIT and not _warned_dark:
        _warned_dark = True
        logger.warning(
            "A 16-bit image uses only values up to %d of 65535 and is almost black after scaling "
            "to 8 bits. If its real range is smaller (12-bit cameras: 0-4095), scale it first.",
            peak,
        )
