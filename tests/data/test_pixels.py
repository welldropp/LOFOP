"""One image conversion for every path: 16-bit files, odd channel counts, dtypes."""

import numpy as np
import pytest
from PIL import Image

from lofop.core.exceptions import DataError
from lofop.data import pixels
from lofop.data.orientation import open_image, open_sample_image
from lofop.data.pixels import array_to_image, array_to_uint8, to_rgb
from lofop.deploy.postprocess import as_pil_image
from lofop.runtime import Image as RuntimeImage
from lofop.runtime.detector import to_runtime_image

RAMP = np.linspace(0, 65535, 64 * 48).reshape(48, 64).astype(np.uint16)


@pytest.mark.parametrize("name", ["ramp.png", "ramp.tif", "ramp.pgm"])
def test_sixteen_bit_files_are_scaled_not_cut_off(tmp_path, name):
    """Audit A38: 99.6 % of this picture used to become 255."""
    path = tmp_path / name
    Image.fromarray(RAMP).save(path)
    expected = np.repeat((RAMP >> 8).astype(np.uint8)[:, :, None], 3, axis=2)
    for image in (open_image(path), open_sample_image(path, 64, 48), as_pil_image(path)):
        assert np.array_equal(np.asarray(image), expected)
    loaded = RuntimeImage.load(path)
    assert loaded.pixels == expected.tobytes()
    with Image.open(path) as handle:
        assert np.array_equal(np.asarray(to_rgb(handle)), expected)


def test_dark_sixteen_bit_png_opened_as_32_bit_keeps_its_scale():
    # Pillow 10 opens a 16-bit PNG in mode "I"; the format says it is 16-bit.
    dark = Image.fromarray(np.full((4, 4), 200, np.int32))
    assert np.asarray(to_rgb(dark)).max() == 200
    assert np.asarray(to_rgb(dark, "PNG")).max() == 0
    assert np.asarray(to_rgb(Image.fromarray(np.full((4, 4), 51200, np.int32)))).max() == 200


GRAY = np.array([[0, 64], [128, 255]], np.uint8)
RGB = np.stack([GRAY, GRAY // 2, GRAY // 3], axis=2)
ALPHA = np.full((2, 2, 1), 9, np.uint8)


@pytest.mark.parametrize("array, expected", [
    (GRAY, GRAY[:, :, None]),
    (GRAY[:, :, None], GRAY[:, :, None]),
    (np.concatenate([GRAY[:, :, None], ALPHA], axis=2), GRAY[:, :, None]),
    (RGB, RGB),
    (np.concatenate([RGB, ALPHA], axis=2), RGB),
    (RGB.astype(np.float32) / 255, RGB),
    (RGB.astype(np.float64), RGB),
    (RGB.astype(np.int64), RGB),
    (RGB.astype(np.uint16) * 256, RGB),
    (GRAY > 100, ((GRAY > 100) * 255).astype(np.uint8)[:, :, None]),
], ids=["gray", "gray-1", "gray-alpha", "rgb", "rgba", "float01", "float255", "int64", "uint16",
        "bool"])
def test_arrays_read_the_same_in_every_path(array, expected):
    assert np.array_equal(array_to_uint8(array), expected)
    picture = np.asarray(Image.fromarray(expected.squeeze()).convert("RGB"))
    assert np.array_equal(np.asarray(array_to_image(array)), picture)
    assert np.array_equal(np.asarray(as_pil_image(array)), picture)
    runtime = to_runtime_image(array)
    assert (runtime.height, runtime.width, runtime.channels) == expected.shape
    assert runtime.pixels == expected.tobytes()


def test_a_little_overshoot_stays_in_the_float_range():
    assert array_to_uint8(np.array([[-0.02, 1.03]], np.float32))[:, :, 0].tolist() == [[0, 255]]


@pytest.mark.parametrize("array", [
    np.zeros((3, 4, 5), np.uint8), np.zeros((2, 2, 2, 3), np.uint8), np.zeros((0, 5, 3), np.uint8),
    np.full((2, 2), 70000, np.int64), np.full((2, 2), -400, np.int16),
    np.full((2, 2), 1000.0), np.full((2, 2), -2.0), np.array([["a", "b"]]),
], ids=["chw", "4d", "empty", "int-large", "int-negative", "float-large", "normalized", "text"])
def test_anything_else_is_refused_with_a_reason(array):
    with pytest.raises(DataError):
        array_to_uint8(array)


def test_a_12_bit_picture_warns_once(monkeypatch):
    lines = []
    monkeypatch.setattr(pixels, "_warned_dark", False)
    monkeypatch.setattr(pixels.logger, "warning", lambda text, *args: lines.append(text % args))
    for _ in range(2):
        array_to_uint8(np.full((2, 2), 4000, np.uint16))
    assert len(lines) == 1 and "up to 4000 of 65535" in lines[0]


INPUTS = {
    "gray": lambda a: a[:, :, 0], "gray-1": lambda a: a[:, :, :1],
    "gray-alpha": lambda a: a[:, :, :2],
    "rgb": lambda a: a, "rgba": lambda a: np.concatenate([a, a[:, :, :1]], axis=2),
    "float": lambda a: a.astype(np.float32) / 255, "uint16": lambda a: a.astype(np.uint16) * 257,
}


@pytest.fixture(scope="module")
def both(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from lofop import LOFOP

    model = LOFOP("lofop-n", num_classes=3, image_size=64, device="cpu")
    path = tmp_path_factory.mktemp("pixels") / "model.onnx"
    model.export(path)
    return model, LOFOP(path)


@pytest.mark.parametrize("kind", INPUTS)
def test_checkpoint_and_export_accept_the_same_arrays(both, kind):
    """Audit A41: RGBA worked only for .pt files, float and uint16 only for .onnx files."""
    image = np.random.default_rng(0).integers(0, 256, (40, 56, 3), dtype=np.uint8)
    torch_result, onnx_result = (m.predict(INPUTS[kind](image), conf=0.0)[0] for m in both)
    assert len(torch_result.boxes) == len(onnx_result.boxes) > 0
    assert np.allclose(sorted(torch_result.scores), sorted(onnx_result.scores), atol=1e-5)


def test_a_broken_file_gives_the_same_error_everywhere(both, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_text("no picture")
    for model in both:
        with pytest.raises(DataError, match="Cannot load image"):
            model.predict(bad)
    for path in (bad, tmp_path / "missing.jpg"):  # RT-DETR, D-FINE and the OCR models
        with pytest.raises(DataError, match="Cannot load image"):
            as_pil_image(path)
