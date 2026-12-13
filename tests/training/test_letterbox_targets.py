"""The training data bridge letterboxes exactly like the deployment runtimes.

Finding A6 of the audit: training used a square stretch while lofop.runtime
and the C++ SDK letterbox, so a model saw different pixels in training and in
serving. These tests pin the training input to the shared kernel's output and
check every target type moves through the same geometry.
"""

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from lofop.core.exceptions import DataError  # noqa: E402
from lofop.data.dataset import BoxAnnotation, Category, Dataset, Sample  # noqa: E402
from lofop.ops.preprocess import DEFAULT_PAD_VALUE, letterbox  # noqa: E402
from lofop.training import torch_data  # noqa: E402
from lofop.training.torch_data import (  # noqa: E402
    DetectionTorchDataset,
    letterbox_image,
    letterbox_tensor,
)

WIDTH, HEIGHT, SIZE = 80, 40, 64  # 2:1 -> scale 0.8, 32 px content, 16 px bands


def wide_dataset(tmp_path):
    root = tmp_path / "images"
    root.mkdir(exist_ok=True)
    image = Image.new("RGB", (WIDTH, HEIGHT))
    image.putdata([((x * 3) % 256, (y * 5) % 256, (x + y) % 256)
                   for y in range(HEIGHT) for x in range(WIDTH)])
    image.save(root / "wide.png")
    ann = BoxAnnotation(
        bbox=(10.0, 5.0, 50.0, 35.0), category_id=1,
        segmentation=[[10.0, 5.0, 50.0, 5.0, 50.0, 35.0, 10.0, 35.0]],
        keypoints=[(20.0, 10.0, 2), (40.0, 30.0, 1), (7.0, 9.0, 0)],
    )
    dataset = Dataset("wide", [Category(1, "thing")], image_root=root)
    dataset.add_sample(Sample(image="wide.png", width=WIDTH, height=HEIGHT, annotations=[ann]))
    return dataset, root / "wide.png"


class TestTrainingInput:
    @staticmethod
    def test_image_is_the_shared_letterbox_kernel_output(tmp_path):
        dataset, path = wide_dataset(tmp_path)
        image, _ = DetectionTorchDataset(dataset, image_size=SIZE)[0]
        with Image.open(path) as handle:
            rgb = handle.convert("RGB")
            expected, meta = letterbox(rgb.tobytes(), WIDTH, HEIGHT, size=SIZE)
        assert (meta.scale, meta.pad_left, meta.pad_top) == (0.800000011920929, 0.0, 16.0)
        assert torch.equal(image.flatten(), torch.tensor(expected.tolist()))

    @staticmethod
    def test_padding_bands_hold_the_pad_value(tmp_path):
        dataset, _ = wide_dataset(tmp_path)
        image, _ = DetectionTorchDataset(dataset, image_size=SIZE)[0]
        pad = torch.tensor(DEFAULT_PAD_VALUE, dtype=torch.float32)
        assert torch.all(image[:, :16, :] == pad)
        assert torch.all(image[:, 48:, :] == pad)

    @staticmethod
    def test_boxes_move_through_the_letterbox(tmp_path):
        dataset, _ = wide_dataset(tmp_path)
        _, target = DetectionTorchDataset(dataset, image_size=SIZE)[0]
        # x * 0.8, y * 0.8 + 16
        assert target["boxes"][0].tolist() == pytest.approx([8.0, 20.0, 40.0, 44.0], abs=1e-5)

    @staticmethod
    def test_keypoints_move_and_unlabelled_stay_at_origin(tmp_path):
        dataset, _ = wide_dataset(tmp_path)
        _, target = DetectionTorchDataset(dataset, image_size=SIZE, include_keypoints=True)[0]
        expected = torch.tensor([[16.0, 24.0, 2.0], [32.0, 40.0, 1.0], [0.0, 0.0, 0.0]])
        assert torch.allclose(target["keypoints"][0], expected, atol=1e-5)

    @staticmethod
    def test_masks_land_inside_the_content_band(tmp_path):
        dataset, _ = wide_dataset(tmp_path)
        _, target = DetectionTorchDataset(dataset, image_size=SIZE, include_masks=True)[0]
        mask = target["masks"][0]  # 16 x 16, quarter resolution
        rows = mask.sum(dim=1).nonzero().squeeze(1)
        cols = mask.sum(dim=0).nonzero().squeeze(1)
        # Box (8, 20)-(40, 44) in input pixels -> (2, 5)-(10, 11) at stride 4.
        assert 4 <= int(rows.min()) <= 6 and 10 <= int(rows.max()) <= 11
        assert 1 <= int(cols.min()) <= 3 and 9 <= int(cols.max()) <= 10
        assert mask[:4].sum() == 0 and mask[12:].sum() == 0  # padding is empty


class TestTensorLetterbox:
    @staticmethod
    def test_matches_the_kernel_to_float32_rounding(tmp_path):
        _, path = wide_dataset(tmp_path)
        with Image.open(path) as handle:
            exact, exact_meta = letterbox_image(handle, SIZE)
            as_tensor = torch_data.image_to_tensor(handle)
        approx, approx_meta = letterbox_tensor(as_tensor, SIZE)
        assert approx_meta == exact_meta
        assert torch.allclose(approx, exact, atol=1e-5)

    @staticmethod
    def test_square_input_at_model_size_is_untouched():
        tensor = torch.rand(3, SIZE, SIZE)
        out, meta = letterbox_tensor(tensor, SIZE)
        assert (meta.scale, meta.pad_left, meta.pad_top) == (1.0, 0.0, 0.0)
        assert torch.equal(out, tensor)

    @staticmethod
    def test_grayscale_tensor_is_broadcast():
        out, _ = letterbox_tensor(torch.rand(1, 32, 32), 32)
        assert out.shape == (3, 32, 32)
        assert torch.equal(out[0], out[1]) and torch.equal(out[1], out[2])

    @staticmethod
    def test_without_an_exact_kernel_falls_back_to_torch(tmp_path, monkeypatch):
        _, path = wide_dataset(tmp_path)
        monkeypatch.setattr(torch_data, "_exact_kernel_available", lambda: False)
        with Image.open(path) as handle:
            out, meta = letterbox_image(handle, SIZE)
        assert out.shape == (3, SIZE, SIZE) and meta.pad_top == 16.0


class TestTensorToImage:
    @staticmethod
    def test_round_trips_an_rgb_image():
        image = Image.new("RGB", (7, 5))
        image.putdata([(x * 30, y * 50, (x + y) * 10) for y in range(5) for x in range(7)])
        back = torch_data.tensor_to_image(torch_data.image_to_tensor(image))
        assert back.mode == "RGB" and back.tobytes() == image.tobytes()

    @staticmethod
    def test_masks_and_single_channel():
        mask = torch.zeros((3, 4), dtype=torch.bool)
        mask[1, 2] = True
        image = torch_data.tensor_to_image(mask)
        assert image.mode == "L" and image.size == (4, 3)
        assert image.getpixel((2, 1)) == 255 and image.getpixel((0, 0)) == 0
        gray = torch_data.tensor_to_image(torch.full((1, 1, 2, 2), 2.0))
        assert gray.mode == "L" and gray.getpixel((0, 0)) == 255

    @staticmethod
    def test_rejects_other_shapes():
        with pytest.raises(DataError):
            torch_data.tensor_to_image(torch.zeros((2, 4, 4)))
