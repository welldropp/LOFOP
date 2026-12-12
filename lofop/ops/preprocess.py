"""Image preprocessing shared by every LOFOP inference path.

Aspect-preserving resize with symmetric padding ("letterboxing") is the
transform a detector's accuracy is calibrated against, so training and serving
must apply it identically. The C++ kernel in ``lofop/csrc/preprocess.cpp`` is
the specification. :func:`letterbox` calls it when the native library is built
and otherwise runs one of two reference implementations that reproduce it
bit for bit: a vectorized NumPy one when NumPy is installed, and a pure Python
one that needs nothing at all.

"Bit for bit" is literal. The references replay the kernel's arithmetic step
by step: the scale is a float32 quotient, sampling positions and bilinear
blends are computed in double, each sample is rounded to float32, and the
final ``/ 255`` is a float32 division. The C++ SDK compiles the same kernel, so
PyTorch training, PyTorch inference, the torch-free runtime and the C++ SDK all
see the same input tensor for the same image -- and ``tests/ops/test_preprocess
.py`` proves it.

Torch-free by design: this runs anywhere the LOFOP core runs, which is what
lets the deployment path drop PyTorch entirely.
"""

from __future__ import annotations

import ctypes
import struct
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from lofop.core.exceptions import DataError
from lofop.ops.native import load_native

__all__ = [
    "DEFAULT_PAD_VALUE", "LetterboxMeta", "letterbox", "letterbox_geometry",
    "nonempty_boxes", "unletterbox_boxes",
]

# Fill for the padded margin: the mid-grey conventionally used by detectors,
# which keeps padding from reading as a dark object edge. Training, PyTorch
# inference, lofop.runtime and the C++ SDK (Options::pad_value) all use it.
DEFAULT_PAD_VALUE = 0.447

_PACK_F32 = struct.Struct("f")


def _f32(value: float) -> float:
    """Round a Python float to the nearest float32, as a C++ ``float`` would."""
    return _PACK_F32.unpack(_PACK_F32.pack(value))[0]


@dataclass(frozen=True)
class LetterboxMeta:
    """Geometry of one letterbox transform, enough to invert it.

    Attributes:
        scale: Factor the original image was multiplied by (a float32 value,
            identical to the C++ kernel's).
        pad_left: Pixels of padding added on the left.
        pad_top: Pixels of padding added on the top.
        width: Original image width.
        height: Original image height.
    """

    scale: float
    pad_left: float
    pad_top: float
    width: int
    height: int


def _round_half_away(value: float) -> int:
    """``std::lround`` for non-negative values: round half away from zero."""
    whole = int(value)
    return whole + 1 if value - whole >= 0.5 else whole


def letterbox_geometry(width: int, height: int, size: int) -> tuple[float, int, int, int, int]:
    """Scale, resized extent and padding for one letterbox.

    Mirrors ``lofop_letterbox`` exactly: the scale is the smaller of the two
    float32 quotients ``size / width`` and ``size / height`` (a correctly
    rounded float32 division, which a double division rounded to float32 is),
    the extent is ``lround(width * scale)`` clamped to ``[1, size]``, and the
    padding splits the remainder with the extra pixel on the right/bottom.

    Returns:
        ``(scale, new_w, new_h, pad_left, pad_top)``.
    """
    scale = min(_f32(size / width), _f32(size / height))
    new_w = max(1, min(_round_half_away(width * scale), size))
    new_h = max(1, min(_round_half_away(height * scale), size))
    return scale, new_w, new_h, (size - new_w) // 2, (size - new_h) // 2


def _sample_bilinear(
    pixels: Sequence[int], width: int, height: int, channels: int,
    channel: int, x: float, y: float,
) -> float:
    """Bilinear sample of one channel, clamped at the edges.

    Mirrors ``sample_bilinear`` in ``csrc/preprocess.cpp`` operation for
    operation (all in double), including its float32 result.
    """
    x = min(max(x, 0.0), float(width - 1))
    y = min(max(y, 0.0), float(height - 1))
    x0 = int(x)
    y0 = int(y)
    x1 = x0 + 1 if x0 + 1 < width else x0
    y1 = y0 + 1 if y0 + 1 < height else y0
    fx = x - x0
    fy = y - y0
    stride = width * channels
    p00 = pixels[y0 * stride + x0 * channels + channel]
    p01 = pixels[y0 * stride + x1 * channels + channel]
    p10 = pixels[y1 * stride + x0 * channels + channel]
    p11 = pixels[y1 * stride + x1 * channels + channel]
    top = p00 + (p01 - p00) * fx
    bottom = p10 + (p11 - p10) * fx
    return _f32(top + (bottom - top) * fy)


def _blank(size: int, pad_value: float) -> array:
    """A ``(3, size, size)`` float32 buffer filled with the padding value."""
    return array("f", [pad_value]) * (3 * size * size)


def _letterbox_python(
    pixels: Sequence[int], width: int, height: int, channels: int,
    size: int, pad_value: float,
) -> tuple[array, LetterboxMeta]:
    """Pure Python reference. Always available; slow on large images."""
    scale, new_w, new_h, pad_left, pad_top = letterbox_geometry(width, height, size)
    plane = size * size
    out = _blank(size, pad_value)
    inv_scale_x = width / new_w
    inv_scale_y = height / new_h
    for y in range(new_h):
        src_y = (y + 0.5) * inv_scale_y - 0.5
        row = (y + pad_top) * size
        for x in range(new_w):
            src_x = (x + 0.5) * inv_scale_x - 0.5
            offset = row + x + pad_left
            for c in range(3):
                source_channel = 0 if channels == 1 else c
                value = _sample_bilinear(
                    pixels, width, height, channels, source_channel, src_x, src_y
                )
                # A float32 division, like the kernel's `value / 255.0f`: the
                # double quotient of two float32 values, rounded once on store.
                out[c * plane + offset] = value / 255.0
    meta = LetterboxMeta(scale, float(pad_left), float(pad_top), width, height)
    return out, meta


def _letterbox_numpy(
    np: Any, pixels: bytes, width: int, height: int, channels: int,
    size: int, pad_value: float,
) -> tuple[array, LetterboxMeta]:
    """Vectorized reference: the kernel's arithmetic, one array op at a time."""
    scale, new_w, new_h, pad_left, pad_top = letterbox_geometry(width, height, size)
    src = np.frombuffer(pixels, dtype=np.uint8, count=width * height * channels)
    src = src.reshape(height, width, channels)

    def axis(extent: int, new_extent: int):
        positions = (np.arange(new_extent, dtype=np.float64) + 0.5) * (extent / new_extent) - 0.5
        positions = np.minimum(np.maximum(positions, 0.0), float(extent - 1))
        low = positions.astype(np.int64)
        high = np.where(low + 1 < extent, low + 1, low)
        return low, high, positions - low

    x0, x1, fx = axis(width, new_w)
    y0, y1, fy = axis(height, new_h)
    fx = fx[None, :, None]
    fy = fy[:, None, None]
    p00 = src[y0[:, None], x0[None, :]].astype(np.float64)
    p01 = src[y0[:, None], x1[None, :]].astype(np.float64)
    p10 = src[y1[:, None], x0[None, :]].astype(np.float64)
    p11 = src[y1[:, None], x1[None, :]].astype(np.float64)
    top = p00 + (p01 - p00) * fx
    bottom = p10 + (p11 - p10) * fx
    values = (top + (bottom - top) * fy).astype(np.float32) / np.float32(255.0)

    out = np.full((3, size, size), np.float32(pad_value), dtype=np.float32)
    out[:, pad_top:pad_top + new_h, pad_left:pad_left + new_w] = values.transpose(2, 0, 1)
    result = array("f")
    result.frombytes(out.tobytes())
    meta = LetterboxMeta(scale, float(pad_left), float(pad_top), width, height)
    return result, meta


def _numpy() -> Any:
    try:
        import numpy
    except ImportError:
        return None
    return numpy


def letterbox(
    pixels: Sequence[int] | bytes | bytearray | memoryview,
    width: int,
    height: int,
    *,
    channels: int = 3,
    size: int = 640,
    pad_value: float = DEFAULT_PAD_VALUE,
) -> tuple[array, LetterboxMeta]:
    """Resize an image into a square model input, preserving aspect ratio.

    Args:
        pixels: Row-major HWC pixel data, 8-bit per channel: a ``bytes``
            buffer, ``bytearray``, ``memoryview``, a uint8 NumPy array, or any
            integer sequence.
        width: Source image width in pixels.
        height: Source image height in pixels.
        channels: Channels in ``pixels`` -- 1 (broadcast to RGB) or 3.
        size: Side length of the square destination.
        pad_value: Fill value for the padded margin, in ``[0, 1]``.

    Returns:
        ``(tensor, meta)``. ``tensor`` is a flat CHW ``array.array("f")`` of
        length ``3 * size * size`` with values in ``[0, 1]`` -- float32 storage
        that supports the buffer protocol, so ``numpy.frombuffer(tensor,
        dtype=numpy.float32)`` and ``torch.frombuffer(tensor,
        dtype=torch.float32)`` view it without a copy. ``meta`` is the
        :class:`LetterboxMeta` needed to map boxes back.

    Raises:
        DataError: On invalid dimensions, channel count, or a pixel buffer
            shorter than ``width * height * channels``.
    """
    if width <= 0 or height <= 0 or size <= 0:
        raise DataError(
            "letterbox needs positive dimensions",
            context={"width": width, "height": height, "size": size},
        )
    if channels not in (1, 3):
        raise DataError("letterbox supports 1 or 3 channels", context={"channels": channels})
    expected = width * height * channels
    try:
        # bytes, bytearray, memoryview, uint8 NumPy arrays of any shape: the
        # buffer protocol gives the raw bytes in C order in one copy.
        buffer = memoryview(pixels).tobytes()
    except TypeError:  # a plain integer sequence
        buffer = bytes(bytearray(pixels))
    if len(buffer) < expected:
        raise DataError(
            "pixel buffer is smaller than the declared image",
            context={"expected": expected, "got": len(buffer)},
        )
    buffer = buffer[:expected]

    lib = load_native()
    if lib is not None and hasattr(lib, "lofop_letterbox"):
        src = (ctypes.c_uint8 * expected).from_buffer_copy(buffer)
        out = _blank(size, 0.0)
        dst = (ctypes.c_float * len(out)).from_buffer(out)
        meta_out = (ctypes.c_float * 3)()
        status = lib.lofop_letterbox(
            src, ctypes.c_int32(width), ctypes.c_int32(height), ctypes.c_int32(channels),
            ctypes.c_int32(size), ctypes.c_float(pad_value), dst, meta_out,
        )
        del dst  # release the export so `out` stays resizable for callers
        if status == 0:
            meta = LetterboxMeta(
                float(meta_out[0]), float(meta_out[1]), float(meta_out[2]), width, height
            )
            return out, meta
        # A negative status means the kernel rejected the arguments; fall
        # through to a reference so behaviour never depends on the tier.

    np = _numpy()
    if np is not None:
        return _letterbox_numpy(np, buffer, width, height, channels, size, pad_value)
    return _letterbox_python(buffer, width, height, channels, size, pad_value)


def unletterbox_boxes(
    boxes: Sequence[Sequence[float]], meta: LetterboxMeta
) -> list[list[float]]:
    """Map boxes from letterboxed coordinates back to original image pixels.

    The exact inverse of :func:`letterbox`'s geometry: padding is removed,
    the scale undone, and boxes are clamped to the image bounds. Computed in
    float32 on every tier, like the C++ kernel, so all paths return the same
    numbers. Boxes that lie entirely outside the image come back with zero
    width or height; callers that report detections drop them.

    Args:
        boxes: ``(N, 4)`` xyxy boxes in letterboxed pixel coordinates.
        meta: Geometry returned by :func:`letterbox`.

    Returns:
        ``(N, 4)`` xyxy boxes in the original image's pixel coordinates.
    """
    if len(boxes) == 0:
        return []
    if not meta.scale > 0:
        raise DataError("letterbox meta has a non-positive scale",
                        context={"scale": meta.scale})

    lib = load_native()
    if lib is not None and hasattr(lib, "lofop_unletterbox_boxes"):
        count = len(boxes)
        flat = (ctypes.c_float * (count * 4))()
        for i, box in enumerate(boxes):
            flat[i * 4] = float(box[0])
            flat[i * 4 + 1] = float(box[1])
            flat[i * 4 + 2] = float(box[2])
            flat[i * 4 + 3] = float(box[3])
        meta_in = (ctypes.c_float * 3)(meta.scale, meta.pad_left, meta.pad_top)
        out = (ctypes.c_float * (count * 4))()
        status = lib.lofop_unletterbox_boxes(
            flat, ctypes.c_int32(count), meta_in,
            ctypes.c_int32(meta.width), ctypes.c_int32(meta.height), out,
        )
        if status == 0:
            return [list(out[i * 4:i * 4 + 4]) for i in range(count)]

    # float32 replay of the kernel: every operation rounded as C++ rounds it.
    scale = _f32(meta.scale)
    pad_left = _f32(meta.pad_left)
    pad_top = _f32(meta.pad_top)
    max_x = _f32(float(meta.width))
    max_y = _f32(float(meta.height))

    def coord(value: float, pad: float, limit: float) -> float:
        mapped = _f32(_f32(_f32(float(value)) - pad) / scale)
        return min(max(mapped, 0.0), limit)

    return [
        [
            coord(box[0], pad_left, max_x), coord(box[1], pad_top, max_y),
            coord(box[2], pad_left, max_x), coord(box[3], pad_top, max_y),
        ]
        for box in boxes
    ]


def nonempty_boxes(boxes: Sequence[Sequence[float]]) -> list[int]:
    """Indices of boxes with positive width and height.

    After :func:`unletterbox_boxes` clamps to the image, a prediction that lay
    entirely in the padding (or outside the frame) collapses to zero area.
    Every inference path drops those with this rule.
    """
    return [i for i, box in enumerate(boxes) if box[2] > box[0] and box[3] > box[1]]
