"""Mask AP of segmentation models: the numbers of pycocotools, in every evaluation."""

import json
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from PIL import Image, ImageDraw  # noqa: E402

from lofop import LOFOP, Detector  # noqa: E402
from lofop.data import BoxAnnotation, Category, Dataset, Sample, load_dataset  # noqa: E402
from lofop.data.masks import decode_rle, encode_masks, outline_rle  # noqa: E402
from lofop.mlops import load_run, track  # noqa: E402
from lofop.training import (  # noqa: E402
    DetectionTorchDataset,
    coco,
    evaluate_coco,
    evaluate_detections,
    with_mask_iou,
)

WIDTH, HEIGHT, NAMES = 200, 150, ["car", "dog"]
SIX = ("map50_95", "map50", "map75", "map_small", "map_medium", "map_large")


def ellipse(box):
    """The mask and the outline polygon of an ellipse in ``box`` (xyxy)."""
    x1, y1, x2, y2 = box
    angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    points = np.stack([(x1 + x2) / 2 + (x2 - x1) / 2 * np.cos(angle),
                       (y1 + y2) / 2 + (y2 - y1) / 2 * np.sin(angle)], axis=1)
    return [round(float(v), 2) for v in points.ravel()]


def draw(polygon):
    canvas = Image.new("L", (WIDTH, HEIGHT))
    ImageDraw.Draw(canvas).polygon(polygon, fill=1)
    return np.asarray(canvas).astype(bool)


def make_case(root, seed, *, polygons=True, images=6):
    """A COCO file with outlines of all sizes and crowds, and found masks near them."""
    rng = random.Random(seed)
    annotations, predictions = [], []
    for image in range(1, images + 1):
        Image.new("RGB", (WIDTH, HEIGHT), (90, 90, 90)).save(root / f"{image}.png")
        found = []
        for _ in range(rng.randint(2, 6)):
            side = rng.choice([14, 26, 50, 80, 120])
            w, h = side * rng.uniform(0.8, 1.2), side * rng.uniform(0.8, 1.2)
            x, y = rng.uniform(0, WIDTH - w), rng.uniform(0, HEIGHT - h)
            outline, crowd = ellipse([x, y, x + w, y + h]), rng.random() < 0.2
            mask, label = draw(outline), rng.randrange(2)
            if not mask.any():
                continue
            [rle] = encode_masks(mask[None])
            runs = {"size": rle["size"], "counts": rle["counts"].tolist()}
            annotations.append({
                "id": len(annotations) + 1, "image_id": image, "category_id": label + 1,
                "bbox": [x, y, w, h], "area": int(mask.sum()), "iscrowd": int(crowd),
                "segmentation": [outline] if polygons and not crowd else runs})
            for _ in range(rng.randint(0, 3)):
                moved = [v + rng.gauss(0, 0.06) * side for v in (x, y, x + w, y + h)]
                found.append((moved, draw(ellipse(moved)), round(rng.random(), 1), label))
        for _ in range(rng.randint(0, 5)):
            x, y = rng.uniform(0, WIDTH - 40), rng.uniform(0, HEIGHT - 40)
            box = [x, y, x + rng.uniform(5, 40), y + rng.uniform(5, 40)]
            found.append((box, draw(ellipse(box)), round(rng.random(), 2), rng.randrange(2)))
        found.sort(key=lambda row: -row[2])
        predictions.append({
            "boxes": np.array([row[0] for row in found]).reshape(-1, 4),
            "masks": np.array([row[1] for row in found]).reshape(-1, HEIGHT, WIDTH),
            "scores": np.array([row[2] for row in found]),
            "labels": np.array([row[3] for row in found], dtype=int)})
    path = root / "instances.json"
    path.write_text(json.dumps({
        "images": [{"id": i, "file_name": f"{i}.png", "width": WIDTH, "height": HEIGHT}
                   for i in range(1, images + 1)],
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(NAMES)],
        "annotations": annotations}))
    return path, predictions


def official(path, predictions):
    """The six mask numbers of the official toolkit, run on the annotation file itself."""
    toolkit = pytest.importorskip("pycocotools.coco")
    from pycocotools import mask as coco_mask
    from pycocotools.cocoeval import COCOeval

    truth = toolkit.COCO(str(path))
    results = [
        {"image_id": image, "category_id": int(label) + 1, "score": float(score),
         "segmentation": coco_mask.encode(np.asfortranarray(mask.astype(np.uint8)))}
        for image, item in enumerate(predictions, 1)
        for mask, score, label in zip(item["masks"], item["scores"], item["labels"])]
    run = COCOeval(truth, truth.loadRes(results), "segm")
    run.evaluate()
    run.accumulate()
    run.summarize()
    return [None if value < 0 else float(value) for value in run.stats[:6]]


def scores(metrics, prefix="mask_"):
    return [getattr(metrics, prefix + key) for key in SIX]


@pytest.mark.parametrize("seed", range(4))
def test_the_coco_protocol_gives_the_official_mask_numbers(tmp_path, seed):
    path, predictions = make_case(tmp_path, seed)
    metrics = evaluate_coco(predictions, load_dataset("coco", path), evaluator="pycocotools")
    assert scores(metrics) == pytest.approx(official(path, predictions), abs=1e-12)
    assert 0.1 < metrics.mask_map50_95 < 0.95
    assert metrics.mask_map50_95 != metrics.map50_95


@pytest.mark.parametrize("seed", range(4))
def test_both_evaluators_agree_on_run_length_masks(tmp_path, seed):
    path, predictions = make_case(tmp_path, seed, polygons=False)
    dataset = load_dataset("coco", path)
    mine = evaluate_coco(predictions, dataset, evaluator="lofop")
    assert scores(mine) == pytest.approx(official(path, predictions), abs=1e-12)
    theirs = evaluate_coco(predictions, dataset, evaluator="pycocotools")
    assert mine.per_class_mask_ap50 == pytest.approx(theirs.per_class_mask_ap50, abs=1e-12)


def test_polygons_score_almost_alike_without_pycocotools(tmp_path):
    path, predictions = make_case(tmp_path, 1, images=20)
    metrics = evaluate_coco(predictions, load_dataset("coco", path), evaluator="lofop")
    assert scores(metrics)[:2] == pytest.approx(official(path, predictions)[:2], abs=0.02)


def outlines(name="shapes", root=None, images=3, side=128, box_only=False, runs=False):
    """Images of 128 x 96 with one ellipse each, two of them of class 0."""
    dataset = Dataset(name, [Category(0, "disc"), Category(1, "egg")], image_root=root)
    for number in range(images):
        box = (10.0 + 8 * number, 12.0, 70.0 + 8 * number, 60.0)
        image = Image.new("RGB", (side, 96), (90, 90, 90))
        ImageDraw.Draw(image).ellipse(box, fill=(200, 40, 40))
        image.save(root / f"{number}.png")
        annotation = BoxAnnotation(box, number % 2,
                                   segmentation=None if box_only else [ellipse(box)])
        if runs:
            annotation = BoxAnnotation(box, number % 2, mask_rle=outline_rle(annotation, 96, side))
        dataset.add_sample(Sample(f"{number}.png", side, 96, [annotation]))
    return dataset


def answers(model, dataset, monkeypatch, shape="outline"):
    """Make the native ``model`` answer with the right boxes and the given masks."""
    truth = DetectionTorchDataset(dataset, image_size=model.image_size, evaluation_masks=True)
    queue = [truth[i][1] for i in range(len(truth))]

    def predict(images):
        results = []
        for _ in images:
            target = queue.pop(0)
            size = model.image_size
            masks = torch.zeros((len(target["boxes"]), size, size), dtype=torch.bool)
            for mask, box, rle in zip(masks, target["boxes"], target.get("masks", [None] * 9)):
                x1, y1, x2, y2 = box.round().int().tolist()
                if shape == "outline":
                    mask |= torch.from_numpy(decode_rle(rle).copy())
                elif shape == "strip":
                    mask[y1:y2, x1:x1 + (x2 - x1) // 4] = True
            results.append({"boxes": target["boxes"], "labels": target["labels"],
                            "scores": torch.full((len(masks),), 0.9), "masks": masks})
        return results

    monkeypatch.setattr(model.model, "predict", predict)


@pytest.mark.parametrize("protocol", ["lofop", "coco"])
@pytest.mark.parametrize("name", ["lofop-seg", "lf-detr-seg"])
def test_native_models_are_scored_on_their_masks(tmp_path, monkeypatch, name, protocol):
    dataset = outlines(root=tmp_path)
    model = Detector(name, num_classes=2, image_size=128, device="cpu")
    answers(model, dataset, monkeypatch)
    right = model.evaluate(dataset, protocol=protocol)
    assert right.map50_95 == pytest.approx(1.0)
    assert right.mask_map50 == pytest.approx(1.0) and right.mask_map50_95 > 0.95
    assert "mask mAP50-95" in right.summary()
    # Right boxes with wrong masks: the box score cannot tell, the mask score does.
    answers(model, dataset, monkeypatch, shape="strip")
    wrong = model.evaluate(dataset, protocol=protocol)
    assert wrong.map50_95 == pytest.approx(1.0) and wrong.mask_map50 == 0.0


def test_no_mask_score_without_masks_to_compare(tmp_path):
    boxes = outlines(root=tmp_path, box_only=True)
    model = Detector("lofop-seg", num_classes=2, image_size=128, device="cpu")
    for protocol in ("lofop", "coco"):
        metrics = model.evaluate(boxes, protocol=protocol)
        assert metrics.mask_map50 is None and metrics.mask_map50_95 is None
        assert "mask" not in metrics.summary()
    plain = Detector("lofop-n", num_classes=2, image_size=128, device="cpu")
    assert plain.evaluate(outlines(root=tmp_path)).mask_map50 is None


class FakeRF:
    """Stand-in with rfdetr's ``predict()``: a right car mask and an empty person mask."""

    def __init__(self, segment):
        self.model_config = SimpleNamespace(license="Apache-2.0", resolution=64, num_select=7)
        self.class_names = ["person", "car"]
        self.segment = segment

    def predict(self, image, threshold=0.5, include_source_image=True):
        masks = np.zeros((2, image.height, image.width), dtype=bool)
        masks[1, 10:50, 10:60] = True
        return SimpleNamespace(
            xyxy=np.array([[1.0, 2, 30, 40], [10, 10, 60, 50]]), class_id=np.array([0, 1]),
            confidence=np.array([0.3, 0.9]), mask=masks if self.segment else None)


def test_rfdetr_segmentation_is_scored_on_its_masks(tmp_path):
    dataset = Dataset("one", [Category(0, "person"), Category(1, "car")], image_root=tmp_path)
    Image.new("RGB", (80, 64)).save(tmp_path / "a.png")
    dataset.add_sample(Sample("a.png", 80, 64, [
        BoxAnnotation((10.0, 10.0, 60.0, 50.0), 1,
                      segmentation=[[10.0, 10.0, 60.0, 10.0, 60.0, 50.0, 10.0, 50.0]]),
        BoxAnnotation((1.0, 2.0, 30.0, 40.0), 0,
                      segmentation=[[1.0, 2.0, 30.0, 2.0, 30.0, 40.0, 1.0, 40.0]])]))
    model = LOFOP("rfdetr-seg-nano", rf_model=FakeRF(segment=True), device="cpu")
    for protocol in ("lofop", "coco"):
        metrics = model.evaluate(dataset, protocol=protocol)
        assert metrics.map50 == pytest.approx(1.0)
        # Its car mask is right, its person mask empty.
        assert metrics.per_class_mask_ap50 == pytest.approx({0: 0.0, 1: 1.0})
        assert metrics.mask_map50_95 == pytest.approx(0.5)
    box_model = LOFOP("rfdetr-nano", rf_model=FakeRF(segment=False), device="cpu")
    assert box_model.evaluate(dataset).mask_map50 is None


def test_training_records_the_mask_score_of_every_epoch(tmp_path):
    dataset = outlines(root=tmp_path, images=4)
    model = Detector("lofop-seg", num_classes=2, image_size=64, device="cpu")
    with track(tmp_path / "runs", events=model.events) as run:
        metrics = model.train(train_data=dataset, val_data=dataset, epochs=1, batch_size=2,
                              device="cpu", checkpoint_dir=tmp_path / "out")
    assert metrics.mask_map50_95 is not None
    record, [epoch] = load_run(tmp_path / "runs", run.record.run_id)
    assert epoch["mask_map50"] == metrics.mask_map50
    assert record["final_metrics"]["mask_map50_95"] == metrics.mask_map50_95


def test_scoring_does_not_keep_the_masks_of_the_dataset(tmp_path):
    data = DetectionTorchDataset(outlines(root=tmp_path), image_size=128, evaluation_masks=True)
    _, target = data[0]
    masks = torch.from_numpy(decode_rle(target["masks"][0]).copy())[None]
    prediction = {"boxes": target["boxes"], "labels": target["labels"],
                  "scores": torch.ones(1), "masks": masks}
    kept = with_mask_iou(prediction, target)
    assert "masks" not in kept and kept["mask_iou"].tolist() == [[1.0]]
    assert evaluate_detections([kept], [target]).mask_map50_95 == pytest.approx(1.0)
    # A target with training masks (a quarter of the size) has nothing to score them on.
    quarter = DetectionTorchDataset(outlines(root=tmp_path), image_size=128, include_masks=True)
    assert "mask_iou" not in with_mask_iou(prediction, quarter[0][1])


def test_run_length_objects_train_on_their_mask(tmp_path):
    drawn, runs = (DetectionTorchDataset(outlines(root=tmp_path, runs=runs), image_size=128,
                                         include_masks=True)[0][1]["masks"][0]
                   for runs in (False, True))
    box = 15 * 12  # the object's box at a quarter of the size
    assert runs.shape == drawn.shape == (32, 32)
    assert runs.sum() == pytest.approx(box * np.pi / 4, rel=0.05)  # an ellipse, not the box
    assert (runs.bool() & ~drawn.bool()).sum() == 0


def test_published_numbers_include_the_masks(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pycocotools")
    monkeypatch.syspath_prepend("benchmarks")
    import coco_eval

    path, predictions = make_case(tmp_path, 0)
    metrics = evaluate_coco(predictions, load_dataset("coco", path))

    class Model:
        def evaluate(self, dataset, protocol):
            assert protocol == "coco"
            return metrics

    monkeypatch.setattr(coco_eval, "LOFOP", lambda name, **_: Model())
    result = coco_eval.main(["seg", "--annotations", str(path), "--images", str(tmp_path)])
    assert result["models"][0]["masks"]["AP"] == round(metrics.mask_map50_95, 4)
    assert "| seg (masks) |" in capsys.readouterr().out
    assert coco.COCO_MAX_DETECTIONS == 100
