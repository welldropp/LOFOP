"""COCO crowd regions: never a training target, and ignored in evaluation like pycocotools."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from lofop import Detector  # noqa: E402
from lofop.data import load_dataset  # noqa: E402
from lofop.models.adapter_training import (  # noqa: E402
    _image_boxes,
    _RTDETRData,
    evaluate_adapter,
    write_rfdetr_dataset,
)
from lofop.training import (  # noqa: E402
    DetectionTorchDataset,
    detection_collate,
    evaluate_detections,
)

SIZE = 128
NAMES = ["cat", "dog", "car"]


def coco_file(root, annotations, images=1):
    for index in range(images):
        Image.new("RGB", (SIZE, SIZE), (90, 90, 90)).save(root / f"{index}.png")
    path = root / "ann.json"
    path.write_text(json.dumps({
        "images": [{"id": i, "file_name": f"{i}.png", "width": SIZE, "height": SIZE}
                   for i in range(images)],
        "annotations": [
            {"id": n, "area": a["bbox"][2] * a["bbox"][3], "iscrowd": 0, "image_id": 0, **a}
            for n, a in enumerate(annotations, 1)],
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(NAMES)],
    }))
    return path


def with_crowd(root):
    """One cat with a mask and keypoints, and a crowd of dogs with a run-length mask."""
    path = coco_file(root, [
        {"category_id": 1, "bbox": [8, 8, 32, 32],
         "segmentation": [[8, 8, 40, 8, 40, 40, 8, 40]],
         "keypoints": [10, 10, 2, 30, 30, 2], "num_keypoints": 2},
        {"category_id": 2, "bbox": [48, 48, 64, 64], "iscrowd": 1,
         "segmentation": {"counts": [0, SIZE * SIZE], "size": [SIZE, SIZE]}},
    ])
    return load_dataset("coco", path, image_root=root)


# -- training targets ----------------------------------------------------------------


@pytest.mark.parametrize("extra", [{}, {"include_masks": True}, {"include_keypoints": True}])
@pytest.mark.parametrize("augment", [{}, {"augment": True},
                                     {"strong_augment": True, "mosaic_probability": 1.0},
                                     {"strong_augment": True, "mosaic_probability": 1.0,
                                      "affine_scale": (1.0, 1.0)}])
def test_native_targets_hold_no_crowd(tmp_path, extra, augment):
    random.seed(0)
    data = DetectionTorchDataset(with_crowd(tmp_path), image_size=SIZE, **extra, **augment)
    _, target = data[0]
    objects = {k: v for k, v in target.items() if not k.startswith("crowd_")}
    assert set(target["labels"].tolist()) == {0}
    assert {len(value) for value in objects.values()} == {len(target["labels"])}
    # Evaluation needs the region (as an ignore region); augmented training never sees it.
    assert ("crowd_boxes" in target) == (not augment)
    if not augment:
        assert target["crowd_boxes"].tolist() == [[48.0, 48.0, 112.0, 112.0]]
        assert target["crowd_labels"].tolist() == [1]
    if "masks" in target and not augment:
        assert target["masks"][:, 12:28, 12:28].sum() == 0  # no rectangle for the crowd


def test_training_on_an_unaugmented_dataset_ignores_the_crowd(tmp_path):
    data = DetectionTorchDataset(with_crowd(tmp_path), image_size=SIZE)
    images, [target] = detection_collate([data[0]])
    model = Detector("lofop-n", class_names=NAMES, image_size=SIZE, device="cpu").model.eval()
    plain = {"boxes": target["boxes"], "labels": target["labels"]}
    with torch.no_grad():
        assert torch.equal(model.compute_losses(images, [target])["total"],
                           model.compute_losses(images, [plain])["total"])


def test_rtdetr_targets_hold_no_crowd(tmp_path):
    dataset = with_crowd(tmp_path)
    _, labels = _RTDETRData(dataset, SIZE, None, None, augment=False)[0]
    assert labels["class_labels"].tolist() == [0] and labels["boxes"].shape == (1, 4)
    assert _image_boxes(dataset, dataset.samples[0]) == ([[8.0, 8.0, 40.0, 40.0]], [0])


@pytest.mark.parametrize("segment", [False, True])
def test_rfdetr_still_gets_the_crowd_flag(tmp_path, segment):
    dataset = with_crowd(tmp_path)
    root = write_rfdetr_dataset(dataset, dataset, tmp_path / "rf", segment=segment)
    written = json.loads((root / "train" / "_annotations.coco.json").read_text())["annotations"]
    assert [a["iscrowd"] for a in written] == [0, 1]
    if segment:  # its run-length mask is not loaded: the box outline stands in
        assert written[1]["segmentation"] == [[48, 48, 112, 48, 112, 112, 48, 112]]


# -- evaluation ----------------------------------------------------------------------


def result(boxes, scores, labels):
    return {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "scores": torch.tensor(scores, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long)}


def crowd_target(objects=((0, 0, 20, 20),), crowd=(40, 40, 120, 120)):
    return {"boxes": torch.tensor(objects, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.zeros(len(objects), dtype=torch.long),
            "crowd_boxes": torch.tensor([crowd], dtype=torch.float32),
            "crowd_labels": torch.tensor([0])}


class TestIgnoreRegions:
    def test_detections_inside_a_crowd_count_neither_way(self):
        # Two small boxes inside the crowd: their IoU with it is only 0.06,
        # but all of their own area lies inside, which is COCO's crowd IoU.
        found = result([[50, 50, 70, 70], [80, 80, 100, 100], [0, 0, 20, 20]],
                       [0.99, 0.98, 0.5], [0, 0, 0])
        metrics = evaluate_detections([found], [crowd_target()])
        assert metrics.map50 == metrics.map50_95 == pytest.approx(1.0)
        assert metrics.precision == metrics.recall == 1.0
        assert metrics.confusion_matrix == [[1, 0], [0, 0]]

    def test_only_the_share_inside_and_the_same_class_excuse_a_detection(self):
        outside = result([[30, 50, 50, 70]], [0.9], [0])          # half inside: 0.5
        assert evaluate_detections([outside], [crowd_target()]).confusion_matrix == [
            [0, 1], [0, 0]]                                       # ignored at IoU 0.5
        further = result([[29, 50, 49, 70]], [0.9], [0])          # 0.45 inside
        assert evaluate_detections([further], [crowd_target()]).confusion_matrix[1][0] == 1
        other = result([[50, 50, 70, 70]], [0.9], [1])            # another class
        metrics = evaluate_detections([other], [crowd_target()])
        assert metrics.confusion_matrix[-1][metrics.confusion_classes.index(1)] == 1

    def test_an_object_wins_over_the_crowd_around_it(self):
        target = crowd_target(objects=((50, 50, 70, 70),))
        found = result([[50, 50, 70, 70], [51, 51, 71, 71]], [0.9, 0.8], [0, 0])
        metrics = evaluate_detections([found], [target])
        assert (metrics.precision, metrics.recall, metrics.map50) == (1.0, 1.0,
                                                                      pytest.approx(1.0))

    def test_a_class_with_only_crowds_is_not_scored(self):
        target = crowd_target()
        target["crowd_labels"] = torch.tensor([2])
        metrics = evaluate_detections([result([[0, 0, 20, 20]], [0.9], [0])], [target])
        assert set(metrics.per_class_ap50) == {0} and metrics.map50 == pytest.approx(1.0)


# -- OCR -----------------------------------------------------------------------------


def ocr_dataset(root):
    path = coco_file(root, [
        {"category_id": 1, "bbox": [8, 8, 40, 16], "text": "ab"},
        {"category_id": 1, "bbox": [8, 60, 100, 60], "text": "zz", "iscrowd": 1},
    ])
    return load_dataset("coco", path, image_root=root)


def test_ocr_ignores_crowds_in_training_and_evaluation(tmp_path):
    pytest.importorskip("cv2")
    from lofop.models.ocr import _OCRTrainData
    from lofop.training.ocr_metrics import evaluate_ocr, ocr_samples

    dataset = ocr_dataset(tmp_path)
    [(_, boxes, _, texts)] = ocr_samples(dataset)
    assert (boxes, texts) == ([[8.0, 8.0, 48.0, 24.0]], ["ab"])
    network = SimpleNamespace(image_size=SIZE, line_height=32, max_line_width=320,
                              charset=["a", "b", "z"])
    assert _OCRTrainData(dataset, network, augment=False)[0]["labels"] == [[1, 2]]

    class Reader:
        name = "fake"

        @staticmethod
        def read(image, score):
            return {"boxes": [[8, 8, 48, 24], [20, 70, 60, 90]], "scores": [0.9, 0.95],
                    "texts": ["ab", "zz"]}

        @staticmethod
        def read_crops(crops):
            return ["ab"] * len(crops), [1.0] * len(crops)

    metrics = evaluate_ocr(Reader(), dataset, verbose=False)
    assert metrics.map50 == pytest.approx(1.0) and metrics.precision == 1.0
    assert (metrics.lines, metrics.e2e_precision, metrics.e2e_recall) == (1, 1.0, 1.0)


# -- agreement with pycocotools ------------------------------------------------------


def random_case(root, seed):
    """Twelve images with objects, crowds, noisy and spurious detections."""
    rng = random.Random(seed)
    annotations, detections = [], []
    for image in range(12):
        for _ in range(rng.randint(0, 6)):
            box = [rng.uniform(0, 80), rng.uniform(0, 80), rng.uniform(8, 44), rng.uniform(8, 44)]
            category = rng.randint(1, 3)
            annotations.append({"image_id": image, "category_id": category, "bbox": box})
            if rng.random() < 0.8:
                moved = [box[0] + rng.uniform(-4, 4), box[1] + rng.uniform(-4, 4), *box[2:]]
                detections.append({"image_id": image, "category_id": category, "bbox": moved,
                                   "score": rng.random()})
        if rng.random() < 0.7:
            x, y, category = rng.uniform(0, 50), rng.uniform(0, 50), rng.randint(1, 3)
            annotations.append({
                "image_id": image, "category_id": category, "bbox": [x, y, 70, 70], "iscrowd": 1,
                "segmentation": {"counts": [0, SIZE * SIZE], "size": [SIZE, SIZE]}})
            for _ in range(4):  # inside, across and beside the region
                detections.append({
                    "image_id": image, "category_id": rng.choice([category, 1]),
                    "bbox": [x + rng.uniform(-20, 60), y + rng.uniform(-20, 60), 22, 22],
                    "score": rng.random()})
    return coco_file(root, annotations, images=12), detections


def pycocotools_map(path, detections):
    coco = pytest.importorskip("pycocotools.coco")
    from pycocotools.cocoeval import COCOeval

    truth = coco.COCO(str(path))
    scorer = COCOeval(truth, truth.loadRes(detections), "bbox")
    scorer.evaluate()
    scorer.accumulate()
    scorer.summarize()
    return {"map50_95": scorer.stats[0], "map50": scorer.stats[1]}


def found_in(detections, image):
    """An image's detections as xyxy boxes, scores and class indices."""
    rows = [d for d in detections if d["image_id"] == image]
    boxes = [[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2],
              d["bbox"][1] + d["bbox"][3]] for d in rows]
    return boxes, [d["score"] for d in rows], [d["category_id"] - 1 for d in rows]


@pytest.mark.parametrize("seed", range(6))
def test_native_evaluation_matches_pycocotools(tmp_path, monkeypatch, seed):
    path, detections = random_case(tmp_path, seed)
    expected = pycocotools_map(path, detections)
    detector = Detector("lofop-n", class_names=NAMES, image_size=SIZE, device="cpu")
    shown = iter(range(12))
    monkeypatch.setattr(detector.model, "predict", lambda images: [
        result(*found_in(detections, next(shown))) for _ in images])
    metrics = detector.evaluate(load_dataset("coco", path, image_root=tmp_path), verbose=False)
    assert metrics.map50 == pytest.approx(expected["map50"], abs=1e-6)
    assert metrics.map50_95 == pytest.approx(expected["map50_95"], abs=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_adapter_evaluation_matches_pycocotools(tmp_path, seed):
    path, detections = random_case(tmp_path, seed)
    expected = pycocotools_map(path, detections)

    class Adapter:
        name, class_names = "fake", NAMES

        @staticmethod
        def predict(image, conf):
            boxes, scores, labels = found_in(detections, int(Path(image).stem))
            return [SimpleNamespace(boxes=boxes, scores=scores, labels=labels)]

    metrics = evaluate_adapter(Adapter(), load_dataset("coco", path, image_root=tmp_path),
                               verbose=False)
    assert metrics.map50 == pytest.approx(expected["map50"], abs=1e-6)
    assert metrics.map50_95 == pytest.approx(expected["map50_95"], abs=1e-6)


def test_the_grids_are_pycocotools_own():
    np = pytest.importorskip("numpy")
    from lofop.training import evaluator

    assert evaluator._IOU_THRESHOLDS == np.linspace(0.5, 0.95, 10).tolist()
    assert evaluator._RECALL_POINTS == np.linspace(0.0, 1.0, 101).tolist()
