"""Mosaics are built from 8-bit tiles; the picture and targets are those of float tiles."""

import random

import pytest

torch = pytest.importorskip("torch")

from lofop.data.dataset import BoxAnnotation, Category, Dataset, Sample  # noqa: E402
from lofop.training import DetectionTorchDataset, torch_data  # noqa: E402
from lofop.training.augment import color_jitter, full_scale_mosaic, mosaic_targets  # noqa: E402
from lofop.training.torch_data import letterbox_bytes, letterbox_image  # noqa: E402

SIZE = 96
LEVEL = 1 / 255


def picture(width, height, seed):
    noise = torch.rand((3, 7, 9), generator=torch.Generator().manual_seed(seed))
    smooth = torch.nn.functional.interpolate(noise[None], size=(height, width), mode="bicubic")
    return torch_data.tensor_to_image(smooth[0].clamp(0, 1))


SHAPES = [(96, 60), (150, 210), (40, 33), (96, 96)]


@pytest.mark.parametrize("shape", SHAPES)
def test_letterbox_bytes_is_the_exact_letterbox_in_whole_levels(shape):
    image = picture(*shape, seed=1)
    exact, meta = letterbox_image(image, SIZE)
    fast, fast_meta = letterbox_bytes(image, SIZE)
    assert fast.dtype == torch.uint8 and fast_meta == meta
    limit = 0.51 if max(shape) == SIZE else 1.01  # not resized: the same pixels
    assert (fast.float() - exact * 255).abs().max() <= limit


@pytest.mark.parametrize("compose", [
    mosaic_targets, lambda items, size: full_scale_mosaic(items, size, translate=0.1),
], ids=["half-scale", "full-scale"])
@pytest.mark.parametrize("seed", range(6))
def test_byte_tiles_give_the_float_mosaic(compose, seed):
    target = {"boxes": torch.tensor([[10.0, 20.0, 60.0, 70.0], [0.0, 0.0, 95.0, 95.0]]),
              "labels": torch.tensor([0, 1])}
    images = [picture(*shape, seed=i) for i, shape in enumerate(SHAPES)]
    results = []
    for load in (letterbox_image, letterbox_bytes):
        random.seed(seed)
        results.append(compose([(load(image, SIZE)[0], dict(target)) for image in images], SIZE))
    (exact, exact_target), (fast, fast_target) = results
    assert fast.dtype == torch.float32 and fast.shape == (3, SIZE, SIZE)
    assert (fast - exact).abs().max() <= 2.1 * LEVEL
    assert all(torch.equal(fast_target[key], exact_target[key]) for key in exact_target)


def test_the_dataset_loads_mosaic_tiles_as_bytes(tmp_path, monkeypatch):
    dataset = Dataset(name="x", categories=[Category(1, "a")], image_root=tmp_path)
    for i, (width, height) in enumerate(SHAPES):
        picture(width, height, i).save(tmp_path / f"{i}.png")
        dataset.add_sample(Sample(image=f"{i}.png", width=width, height=height, annotations=[
            BoxAnnotation(bbox=(2.0, 3.0, width - 5.0, height - 4.0), category_id=1)]))
    for options in ({}, {"affine_scale": (0.5, 1.5), "affine_translate": 0.1},
                    {"include_masks": True}):
        items = {}
        for name, loader in (("bytes", letterbox_bytes), ("float", letterbox_image)):
            monkeypatch.setattr(torch_data, "letterbox_bytes", loader)
            data = DetectionTorchDataset(dataset, SIZE, strong_augment=True,
                                         mosaic_probability=0.7, **options)
            random.seed(5)
            items[name] = [data[i % 4] for i in range(12)]
        for (fast, fast_target), (exact, exact_target) in zip(items["bytes"], items["float"]):
            assert (fast - exact).abs().max() < 6 * LEVEL  # colour jitter widens the rounding
            assert fast.is_contiguous()
            assert all(torch.equal(fast_target[key], exact_target[key]) for key in exact_target)


def test_color_jitter_is_brightness_then_contrast_then_saturation():
    image = torch.rand((3, 20, 30), generator=torch.Generator().manual_seed(0))
    before = image.clone()
    random.seed(3)
    result = color_jitter(image)
    random.seed(3)
    bright, contrast, saturation = (1 + random.uniform(-s, s) for s in (0.3, 0.3, 0.4))
    expected = image * bright
    mean = expected.mean()
    expected = mean + (expected - mean) * contrast
    gray = expected.mean(dim=0, keepdim=True)
    expected = (gray + (expected - gray) * saturation).clamp(0, 1)
    assert torch.allclose(result, expected, atol=1e-6)
    assert torch.equal(image, before)  # the input is not changed
