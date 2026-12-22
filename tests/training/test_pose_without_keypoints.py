"""Pose training on images, or whole datasets, that label no keypoints."""

import pytest

torch = pytest.importorskip("torch")

from lofop import Detector  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.training import DetectionTorchDataset  # noqa: E402


def dataset(root, labelled):
    """Four images; the objects of the first ``labelled`` have three keypoints."""
    data = generate_shapes_dataset(root, num_images=4, image_size=64)
    for sample in data.samples[:labelled]:
        for box in sample.annotations:
            box.keypoints = [(box.bbox[0] + step, box.bbox[1] + step, 2) for step in range(3)]
    return data


def train(data, root):
    model = Detector("lofop-pos", num_classes=2, image_size=64, num_keypoints=3, device="cpu")
    return model.train(train_data=data, val_data=data, epochs=1, batch_size=2, workers=0,
                       checkpoint_dir=root / "run")


@pytest.mark.parametrize("strong", [False, True])
def test_every_image_has_targets_of_the_same_size(tmp_path, strong):
    data = dataset(tmp_path, labelled=2)
    targets = DetectionTorchDataset(data, image_size=64, include_keypoints=True, augment=strong,
                                    strong_augment=strong)
    for index in range(4):
        keypoints = targets[index][1]["keypoints"]
        assert keypoints.shape[1:] == (3, 3)  # augmentation is random: any number of objects
    if not strong:
        assert targets[0][1]["keypoints"].any() and not targets[3][1]["keypoints"].any()


def test_a_run_survives_images_without_keypoints(tmp_path):
    assert train(dataset(tmp_path, labelled=1), tmp_path) is not None


def test_a_dataset_that_does_not_fit_is_refused(tmp_path):
    with pytest.raises(LofopError, match=r"needs keypoints.*LOFOP\('lofop-n'\)"):
        train(dataset(tmp_path, labelled=0), tmp_path)
    data = dataset(tmp_path, labelled=4)
    for sample in data.samples:
        for box in sample.annotations:
            box.keypoints = box.keypoints[:2]
    with pytest.raises(LofopError, match=r"num_keypoints=2"):
        train(data, tmp_path)
