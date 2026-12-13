"""lofop.Detector.predict maps results back through the letterbox.

The network is stubbed with fixed outputs in letterboxed pixels, so these
tests check the SDK's geometry alone: inverse box mapping, the zero-area
filter, mask cropping and keypoint mapping.
"""

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from lofop import Detector  # noqa: E402

SIZE = 64
# A 128x64 image letterboxes to scale 0.5 with 16 px bands top and bottom.
IMAGE = Image.new("RGB", (128, 64), (90, 120, 150))


def stub(detector, output):
    detector.model.predict = lambda images: [dict(output)]
    return detector


def boxes_output():
    return {
        "boxes": torch.tensor([
            [8.0, 20.0, 40.0, 44.0],     # inside the content band
            [10.0, 2.0, 30.0, 12.0],     # entirely in the top padding -> dropped
            [0.0, 10.0, 64.0, 54.0],     # spills into both bands -> clamped
        ]),
        "scores": torch.tensor([0.9, 0.8, 0.7]),
        "labels": torch.tensor([1, 0, 2]),
    }


class TestBoxes:
    @staticmethod
    def test_boxes_map_back_and_padding_boxes_are_dropped():
        det = stub(Detector("lofop-detect-n", num_classes=3, image_size=SIZE, device="cpu"),
                   boxes_output())
        result = det.predict(IMAGE)[0]
        assert result.labels == [1, 2]
        assert result.scores == pytest.approx([0.9, 0.7])
        assert result.boxes[0] == pytest.approx([16.0, 8.0, 80.0, 56.0])
        assert result.boxes[1] == pytest.approx([0.0, 0.0, 128.0, 64.0])

    @staticmethod
    def test_path_pil_and_tensor_inputs_agree(tmp_path):
        path = tmp_path / "wide.png"
        IMAGE.save(path)
        det = stub(Detector("lofop-detect-n", num_classes=3, image_size=SIZE, device="cpu"),
                   boxes_output())
        from_path = det.predict(str(path))[0]
        from_tensor = det.predict(torch.full((3, 64, 128), 0.5))[0]
        assert from_path.boxes == from_tensor.boxes


class TestTaskOutputs:
    @staticmethod
    def test_masks_are_cropped_to_content_then_resized():
        masks = torch.zeros((1, SIZE, SIZE), dtype=torch.bool)
        masks[0, 16:32, 0:32] = True  # top-left quarter of the content band
        det = stub(
            Detector("lofop-detect-n-seg", num_classes=3, image_size=SIZE, device="cpu"),
            {"boxes": torch.tensor([[0.0, 16.0, 32.0, 32.0]]), "scores": torch.tensor([0.9]),
             "labels": torch.tensor([0]), "masks": masks},
        )
        result = det.predict(IMAGE)[0]
        assert result.masks.shape == (1, 64, 128)
        assert bool(result.masks[0, :32, :64].all())
        assert not bool(result.masks[0, 32:, :].any()) and not bool(result.masks[0, :, 64:].any())

    @staticmethod
    def test_keypoints_undo_padding_and_scale():
        det = stub(
            Detector("lofop-detect-n-pose", num_classes=1, image_size=SIZE, device="cpu",
                     num_keypoints=2),
            {"boxes": torch.tensor([[8.0, 20.0, 40.0, 44.0]]), "scores": torch.tensor([0.9]),
             "labels": torch.tensor([0]),
             "keypoints": torch.tensor([[[10.0, 20.0, 0.9], [40.0, 48.0, 0.2]]])},
        )
        result = det.predict(IMAGE)[0]
        assert result.keypoints[0][0] == pytest.approx([20.0, 8.0, 0.9])
        assert result.keypoints[0][1] == pytest.approx([80.0, 64.0, 0.2])

    @staticmethod
    def test_dropped_detections_drop_their_masks_and_keypoints():
        det = stub(
            Detector("lofop-detect-n-seg", num_classes=3, image_size=SIZE, device="cpu"),
            {**boxes_output(), "masks": torch.ones((3, SIZE, SIZE), dtype=torch.bool)},
        )
        result = det.predict(IMAGE)[0]
        assert len(result) == 2 and result.masks.shape[0] == 2
