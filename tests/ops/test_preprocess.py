"""Tests for the shared letterbox preprocessing.

The point of these tests is parity. ``letterbox`` has a pure Python reference
and a C++ kernel, and the C++ SDK compiles that same kernel, so a divergence
between them would silently change detection accuracy between the training and
serving paths with nothing to trace it to. The parity tests below are the
guard that makes "Python trains, C++ serves" safe.
"""

from __future__ import annotations

import random
import struct
from array import array

import pytest

from lofop.core.exceptions import DataError
from lofop.ops.native import load_native
from lofop.ops.preprocess import (
    DEFAULT_PAD_VALUE,
    LetterboxMeta,
    _letterbox_numpy,
    _letterbox_python,
    letterbox,
    letterbox_geometry,
    nonempty_boxes,
    unletterbox_boxes,
)

# The C++ kernel is the specification and both references (NumPy and pure
# Python) replay its arithmetic, so every comparison below is exact: same bytes,
# not "close". A tolerance here would hide the drift these tests exist to catch.


def native_letterbox_available() -> bool:
    """True when a compiled library exposing the letterbox kernel is loaded."""
    lib = load_native()
    return lib is not None and hasattr(lib, "lofop_letterbox")


def random_pixels(width: int, height: int, channels: int, seed: int) -> bytes:
    rng = random.Random(seed)
    return bytes(rng.randrange(256) for _ in range(width * height * channels))


class TestGeometry:
    @staticmethod
    def test_preserves_aspect_ratio_with_symmetric_padding():
        # 128x96 is 4:3; at 64px the image occupies 64x48 with 8px bands.
        _, meta = letterbox(bytes(128 * 96 * 3), 128, 96, size=64)
        assert meta.scale == pytest.approx(0.5)
        assert (meta.pad_left, meta.pad_top) == (0.0, 8.0)

    @staticmethod
    def test_pads_the_other_axis_for_tall_images():
        _, meta = letterbox(bytes(48 * 96 * 3), 48, 96, size=64)
        assert meta.scale == pytest.approx(64 / 96)
        assert meta.pad_top == 0.0
        assert meta.pad_left > 0.0

    @staticmethod
    def test_square_image_needs_no_padding():
        _, meta = letterbox(bytes(40 * 40 * 3), 40, 40, size=20)
        assert (meta.pad_left, meta.pad_top) == (0.0, 0.0)
        assert meta.scale == pytest.approx(0.5)

    @staticmethod
    def test_output_is_chw_float_in_unit_range():
        tensor, _ = letterbox(random_pixels(20, 12, 3, seed=1), 20, 12, size=16)
        assert len(tensor) == 3 * 16 * 16
        assert all(0.0 <= value <= 1.0 for value in tensor)

    @staticmethod
    def test_padding_uses_the_requested_fill():
        # A 32x8 source at size 16 leaves padded rows top and bottom.
        tensor, meta = letterbox(bytes(32 * 8 * 3), 32, 8, size=16, pad_value=0.25)
        assert meta.pad_top > 0
        assert tensor[0] == pytest.approx(0.25)  # first row is padding

    @staticmethod
    def test_grayscale_is_broadcast_to_three_channels():
        pixels = random_pixels(8, 8, 1, seed=2)
        tensor, _ = letterbox(pixels, 8, 8, channels=1, size=8)
        plane = 8 * 8
        assert tensor[:plane] == tensor[plane:2 * plane] == tensor[2 * plane:]

    @staticmethod
    def test_uniform_image_survives_the_round_trip():
        # Every pixel 128 -> every non-padded output value 128/255.
        tensor, meta = letterbox(bytes([128]) * (16 * 16 * 3), 16, 16, size=8)
        assert all(value == pytest.approx(128 / 255, abs=1e-6) for value in tensor)
        assert (meta.pad_left, meta.pad_top) == (0.0, 0.0)


class TestValidation:
    @pytest.mark.parametrize(
        "width,height,size",
        [(0, 10, 8), (10, 0, 8), (10, 10, 0), (-4, 10, 8)],
    )
    @staticmethod
    def test_rejects_non_positive_dimensions(width, height, size):
        with pytest.raises(DataError):
            letterbox(bytes(max(width, 1) * max(height, 1) * 3), width, height, size=size)

    @staticmethod
    def test_rejects_unsupported_channel_counts():
        with pytest.raises(DataError):
            letterbox(bytes(4 * 4 * 4), 4, 4, channels=4, size=4)

    @staticmethod
    def test_rejects_a_short_pixel_buffer():
        with pytest.raises(DataError):
            letterbox(bytes(10), 8, 8, size=8)

    @staticmethod
    def test_rejects_a_degenerate_meta_on_inverse():
        with pytest.raises(DataError):
            unletterbox_boxes([[0, 0, 1, 1]], LetterboxMeta(0.0, 0.0, 0.0, 10, 10))


class TestInverseMapping:
    @staticmethod
    def test_maps_the_full_frame_back_to_the_original():
        _, meta = letterbox(bytes(128 * 96 * 3), 128, 96, size=64)
        boxed = [[
            meta.pad_left, meta.pad_top,
            meta.pad_left + 128 * meta.scale, meta.pad_top + 96 * meta.scale,
        ]]
        assert unletterbox_boxes(boxed, meta)[0] == pytest.approx([0, 0, 128, 96], abs=1e-3)

    @staticmethod
    def test_clamps_boxes_to_the_image_bounds():
        meta = LetterboxMeta(scale=0.5, pad_left=0.0, pad_top=8.0, width=128, height=96)
        # A box running off every edge must come back inside the image.
        result = unletterbox_boxes([[-50.0, -50.0, 500.0, 500.0]], meta)[0]
        assert result == pytest.approx([0.0, 0.0, 128.0, 96.0])

    @staticmethod
    def test_empty_input_returns_empty():
        meta = LetterboxMeta(0.5, 0.0, 0.0, 10, 10)
        assert unletterbox_boxes([], meta) == []

    @staticmethod
    def test_round_trips_an_interior_box():
        _, meta = letterbox(bytes(200 * 100 * 3), 200, 100, size=64)
        original = [[20.0, 30.0, 90.0, 80.0]]
        boxed = [[
            original[0][0] * meta.scale + meta.pad_left,
            original[0][1] * meta.scale + meta.pad_top,
            original[0][2] * meta.scale + meta.pad_left,
            original[0][3] * meta.scale + meta.pad_top,
        ]]
        assert unletterbox_boxes(boxed, meta)[0] == pytest.approx(original[0], abs=1e-3)


@pytest.mark.skipif(
    not native_letterbox_available(),
    reason="native ops library not built; build_native() enables the parity check",
)
class TestNativeParity:
    """The C++ kernel and the Python reference must agree.

    The C++ SDK compiles the very same kernel, so these assertions cover the
    C++ runtime too: if Python and the kernel agree, all three paths agree.
    """

    CASES = [
        (64, 48, 32, 3),     # ordinary downscale, pads vertically
        (17, 40, 16, 3),     # tall, pads horizontally
        (40, 40, 20, 3),     # square, no padding
        (9, 3, 8, 1),        # grayscale, extreme aspect ratio
        (31, 17, 13, 3),     # odd sizes, non-integer scale
        (5, 5, 5, 3),        # identity scale
        (1, 1, 4, 3),        # upscale from a single pixel
        (100, 37, 24, 3),    # heavy downscale, where float error concentrates
        (200, 13, 16, 3),    # extreme aspect ratio
    ]

    @pytest.mark.parametrize("width,height,size,channels", CASES)
    @staticmethod
    def test_pixels_match_the_reference(width, height, size, channels):
        pixels = random_pixels(width, height, channels, seed=width * 31 + height)
        native, _ = letterbox(pixels, width, height, channels=channels, size=size)
        reference, _ = _letterbox_python(pixels, width, height, channels, size, 0.447)
        assert native.tobytes() == reference.tobytes()

    @pytest.mark.parametrize("width,height,size,channels", CASES)
    @staticmethod
    def test_geometry_matches_the_reference(width, height, size, channels):
        pixels = random_pixels(width, height, channels, seed=7)
        _, native_meta = letterbox(pixels, width, height, channels=channels, size=size)
        _, reference_meta = _letterbox_python(pixels, width, height, channels, size, 0.447)
        assert native_meta == reference_meta

    @staticmethod
    def test_inverse_mapping_matches_the_reference():
        meta = LetterboxMeta(scale=0.375, pad_left=3.0, pad_top=11.0, width=90, height=70)
        boxes = [[4.0, 12.0, 40.0, 44.0], [-5.0, 0.0, 900.0, 900.0], [0.0, 0.0, 0.0, 0.0]]
        native = unletterbox_boxes(boxes, meta)
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr("lofop.ops.preprocess.load_native", lambda: None)
        try:
            fallback = unletterbox_boxes(boxes, meta)
        finally:
            monkeypatch.undo()
        assert native == fallback  # float32 replay: exact, not approximate

    @staticmethod
    def test_awkward_scale_inverse_matches():
        # 1/3-style scales are where float32 and float64 division part ways.
        meta = LetterboxMeta(scale=float(struct.unpack("f", struct.pack("f", 416 / 1250))[0]),
                             pad_left=0.0, pad_top=37.0, width=1250, height=999)
        rng = random.Random(3)
        boxes = [[rng.uniform(-20, 430) for _ in range(4)] for _ in range(200)]
        native = unletterbox_boxes(boxes, meta)
        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr("lofop.ops.preprocess.load_native", lambda: None)
        try:
            assert unletterbox_boxes(boxes, meta) == native
        finally:
            monkeypatch.undo()


class TestReferencesAgree:
    """NumPy and pure Python references must produce identical bytes.

    Runs with or without the native library, so the guarantee holds on
    machines without a compiler (where the NumPy path is what trains models).
    """

    CASES = TestNativeParity.CASES + [(448, 7, 416, 3), (333, 211, 97, 3), (64, 64, 64, 1)]

    @pytest.mark.parametrize("width,height,size,channels", CASES)
    @staticmethod
    def test_numpy_matches_python(width, height, size, channels):
        np = pytest.importorskip("numpy")
        pixels = random_pixels(width, height, channels, seed=width + 7 * height)
        fast, fast_meta = _letterbox_numpy(np, pixels, width, height, channels, size, 0.447)
        slow, slow_meta = _letterbox_python(pixels, width, height, channels, size, 0.447)
        assert fast.tobytes() == slow.tobytes()
        assert fast_meta == slow_meta

    @staticmethod
    def test_auto_selection_without_native_uses_an_exact_reference(monkeypatch):
        pixels = random_pixels(31, 17, 3, seed=5)
        expected, _ = _letterbox_python(pixels, 31, 17, 3, 13, 0.447)
        monkeypatch.setattr("lofop.ops.preprocess.load_native", lambda: None)
        got, _ = letterbox(pixels, 31, 17, size=13)
        assert got.tobytes() == expected.tobytes()


class TestFloat32Geometry:
    @staticmethod
    def test_scale_is_a_float32_quotient():
        scale, *_ = letterbox_geometry(1250, 999, 416)
        assert scale == struct.unpack("f", struct.pack("f", 416 / 1250))[0]

    @staticmethod
    def test_regression_extent_follows_the_kernel():
        # Finding A7: the old float64 geometry gave a 7-pixel-tall content
        # strip here; the C++ kernel's float32 scale gives 6. All paths now
        # agree with the kernel.
        scale, new_w, new_h, pad_left, pad_top = letterbox_geometry(448, 7, 416)
        assert (new_w, new_h) == (416, 6)
        assert (pad_left, pad_top) == (0, 205)

    @pytest.mark.skipif(not native_letterbox_available(), reason="native library not built")
    @staticmethod
    def test_regression_matches_native_meta():
        _, meta = letterbox(bytes(448 * 7 * 3), 448, 7, size=416)
        assert meta == LetterboxMeta(*letterbox_geometry(448, 7, 416)[:1],
                                     0.0, 205.0, 448, 7)


class TestGoldenValues:
    """Pinned outputs for the C++ test image (cpp/tests/test_lofop.cpp).

    The C++ suite asserts these same numbers on its own build of the kernel,
    so Python (every tier) and the C++ SDK are held to one set of values.
    """

    PIXELS = bytes(i % 251 for i in range(128 * 96 * 3))
    SAMPLES = {
        0: 0x3EE4DD2F,       # padding (0.447f)
        512: 0x3E888889,     # first content row, x = 0, channel 0
        517: 0x3EC4C4C5,
        5409: 0x3E8D8D8E,    # channel 1
        11775: 0x3F159596,   # channel 2, last content row
        12287: 0x3EE4DD2F,   # bottom padding
    }
    SUM = 5887.3046384602785

    def check(self, tensor):
        for index, bits in self.SAMPLES.items():
            assert struct.unpack("<I", struct.pack("<f", tensor[index]))[0] == bits, index
        total = 0.0
        for value in tensor:
            total += value
        assert total == self.SUM

    def test_auto_selected_tier(self):
        tensor, meta = letterbox(self.PIXELS, 128, 96, size=64)
        assert meta == LetterboxMeta(0.5, 0.0, 8.0, 128, 96)
        self.check(tensor)

    def test_python_reference(self):
        self.check(_letterbox_python(self.PIXELS, 128, 96, 3, 64, DEFAULT_PAD_VALUE)[0])


class TestOutputBuffer:
    @staticmethod
    def test_is_float32_array():
        tensor, _ = letterbox(random_pixels(10, 6, 3, seed=9), 10, 6, size=8)
        assert isinstance(tensor, array) and tensor.typecode == "f"
        assert tensor.itemsize == 4 and len(tensor) == 3 * 8 * 8

    @staticmethod
    def test_numpy_views_it_without_copying():
        np = pytest.importorskip("numpy")
        tensor, _ = letterbox(random_pixels(10, 6, 3, seed=9), 10, 6, size=8)
        view = np.frombuffer(tensor, dtype=np.float32)
        tensor[0] = 0.125
        assert view[0] == np.float32(0.125)

    @staticmethod
    def test_accepts_numpy_and_memoryview_pixels():
        np = pytest.importorskip("numpy")
        pixels = random_pixels(12, 9, 3, seed=4)
        expected, _ = letterbox(pixels, 12, 9, size=8)
        as_array = np.frombuffer(pixels, dtype=np.uint8).reshape(9, 12, 3)
        assert letterbox(as_array, 12, 9, size=8)[0].tobytes() == expected.tobytes()
        assert letterbox(memoryview(pixels), 12, 9, size=8)[0].tobytes() == expected.tobytes()


class TestNonemptyBoxes:
    @staticmethod
    def test_drops_zero_area_boxes():
        boxes = [[0, 0, 10, 10], [5, 0, 5, 10], [0, 3, 10, 3], [1, 1, 2, 2], [4, 4, 3, 9]]
        assert nonempty_boxes(boxes) == [0, 3]

    @staticmethod
    def test_box_entirely_in_the_padding_is_dropped_after_mapping():
        meta = LetterboxMeta(scale=0.5, pad_left=0.0, pad_top=8.0, width=128, height=96)
        mapped = unletterbox_boxes([[10, 0, 20, 6], [10, 10, 20, 20]], meta)
        assert nonempty_boxes(mapped) == [1]
