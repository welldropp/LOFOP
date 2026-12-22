"""``evaluate(protocol="coco")`` gives the numbers of pycocotools."""

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from PIL import Image  # noqa: E402

from lofop import Detector  # noqa: E402
from lofop.core.exceptions import DependencyError, LofopError  # noqa: E402
from lofop.data import load_dataset, save_dataset  # noqa: E402
from lofop.models.adapter_training import evaluate_adapter  # noqa: E402
from lofop.training import coco as protocol  # noqa: E402
from lofop.training import evaluate_coco  # noqa: E402

NAMES = ["car", "dog", "person"]
KEYS = ("map50_95", "map50", "map75", "map_small", "map_medium", "map_large")
WIDTH, HEIGHT, IMAGES = 320, 240, 6


def make_case(root, seed, *, images=IMAGES, crowded=140):
    """A COCO file with objects of all sizes and crowds, and found boxes.

    The first image has more than 100 detections; scores repeat and reach far
    below 0.05, some below 0.001.
    """
    rng = random.Random(seed)
    annotations, found = [], []
    for image in range(1, images + 1):
        Image.new("RGB", (WIDTH, HEIGHT), (90, 90, 90)).save(root / f"{image}.png")
        for _ in range(rng.randint(2, 7)):
            side = rng.choice([12, 28, 60, 90, 150, 200])
            w, h = side * rng.uniform(0.8, 1.2), side * rng.uniform(0.8, 1.1)
            box = [rng.uniform(0, WIDTH - w), rng.uniform(0, HEIGHT - h), w, h]
            category = rng.choice([1, 2, 7])
            crowd = rng.random() < 0.2
            annotations.append({
                "id": len(annotations) + 1, "image_id": image, "category_id": category,
                "bbox": box, "area": w * h * rng.uniform(0.4, 1.0), "iscrowd": int(crowd)})
            for _ in range(rng.randint(0, 4)):
                moved = [v + rng.gauss(0, 0.07) * side for v in box]
                found.append((image, category, moved, round(rng.random(), 1)))
        for _ in range(crowded if image == 1 else 15):
            w, h = rng.uniform(5, 150), rng.uniform(5, 150)
            found.append((image, rng.choice([1, 2, 7]),
                          [rng.uniform(0, WIDTH - w), rng.uniform(0, HEIGHT - h), w, h],
                          rng.choice([0.0004, 0.002, 0.03, round(rng.random() / 2, 2)])))
    path = root / "instances.json"
    path.write_text(json.dumps({
        "images": [{"id": i, "file_name": f"{i}.png", "width": WIDTH, "height": HEIGHT}
                   for i in range(1, images + 1)],
        "categories": [{"id": c, "name": n} for c, n in zip((1, 2, 7), NAMES)],
        "annotations": annotations}))
    return path, found


def in_order(found, image):
    """An image's detections by falling score, as a model returns them."""
    rows = [(c, b, s) for i, c, b, s in found if i == image]
    return sorted(rows, key=lambda row: -row[2])


def official(path, found):
    """The six numbers of the official toolkit, run on the annotation file itself."""
    toolkit = pytest.importorskip("pycocotools.coco")
    from pycocotools.cocoeval import COCOeval

    truth = toolkit.COCO(str(path))
    results = [{"image_id": image, "category_id": c, "bbox": b, "score": s}
               for image in truth.getImgIds()
               for c, b, s in [row for row in in_order(found, image) if row[2] >= 0.001][:100]]
    run = COCOeval(truth, truth.loadRes(results), "bbox")
    run.evaluate()
    run.accumulate()
    run.summarize()
    return dict(zip(KEYS, run.stats))


def predictions(found, images=IMAGES):
    index = {1: 0, 2: 1, 7: 2}
    result = []
    for image in range(1, images + 1):
        rows = [row for row in in_order(found, image) if row[2] >= 0.001]
        result.append({"boxes": [[x, y, x + w, y + h] for _, (x, y, w, h), _ in rows],
                       "scores": [s for _, _, s in rows], "labels": [index[c] for c, _, _ in rows]})
    return result


def close(metrics, expected, tolerance=1e-9):
    for key, value in expected.items():
        assert getattr(metrics, key) == pytest.approx(value, abs=tolerance), key


@pytest.mark.parametrize("evaluator", ["lofop", "pycocotools"])
@pytest.mark.parametrize("seed", range(8))
def test_the_same_numbers_as_the_official_toolkit(tmp_path, seed, evaluator):
    path, found = make_case(tmp_path, seed)
    expected = official(path, found)
    assert min(expected.values()) >= 0  # -1 would mean a size without objects
    assert expected["map50_95"] > 0
    metrics = evaluate_coco(predictions(found), load_dataset("coco", path), evaluator=evaluator)
    close(metrics, expected)
    assert metrics.protocol == "coco" and metrics.evaluator.split()[0] == evaluator


def test_both_evaluators_agree_on_every_class(tmp_path):
    pytest.importorskip("pycocotools")
    path, found = make_case(tmp_path, 1)
    dataset = load_dataset("coco", path)
    ours, theirs = (evaluate_coco(predictions(found), dataset, evaluator=name)
                    for name in ("lofop", "pycocotools"))
    assert ours.per_class_ap50 == pytest.approx(theirs.per_class_ap50, abs=1e-9)
    assert (ours.precision, ours.recall, ours.confusion_matrix) == (
        theirs.precision, theirs.recall, theirs.confusion_matrix)


@pytest.mark.parametrize("seed", range(3))
def test_adapters_are_scored_by_the_protocol(tmp_path, seed):
    path, found = make_case(tmp_path, seed)
    expected, asked = official(path, found), []

    class Adapter:
        name, class_names = "fake", ["person", "truck", "car", "dog"]  # another order

        @staticmethod
        def predict(image, conf):
            asked.append(conf)
            rows = [row for row in in_order(found, int(Path(image).stem)) if row[2] >= conf]
            order = {1: 2, 2: 3, 7: 0}
            return [SimpleNamespace(
                boxes=[[x, y, x + w, y + h] for _, (x, y, w, h), _ in rows],
                scores=[s for _, _, s in rows], labels=[order[c] for c, _, _ in rows])]

    metrics = evaluate_adapter(Adapter(), load_dataset("coco", path, image_root=tmp_path),
                               verbose=False, protocol="coco")
    close(metrics, expected, 1e-6)  # the boxes pass through float32
    assert set(asked) == {0.001}


@pytest.mark.parametrize("mode", ["greedy", "one_to_one"])
def test_native_models_are_scored_on_what_predict_returns(tmp_path, mode):
    """The boxes of ``predict()``, in original pixels, scored by the toolkit."""
    path, _ = make_case(tmp_path, 3)
    torch.manual_seed(0)
    detector = Detector("lofop-n", class_names=NAMES, image_size=128, device="cpu", nms_mode=mode)
    detector.model.score_threshold = 0.4
    detector.model.nms_iou = 0.98  # untrained boxes overlap: keep more than the cap of 100
    found = []
    for image in range(1, IMAGES + 1):
        [result] = detector.predict(str(tmp_path / f"{image}.png"), conf=0.001)
        found += [(image, (1, 2, 7)[c], [x1, y1, x2 - x1, y2 - y1], s)
                  for (x1, y1, x2, y2), s, c in zip(result.boxes, result.scores, result.labels)]
    assert len(in_order(found, 1)) > 100
    # Objects where the untrained model finds something, so that AP is not 0.
    record = json.loads(path.read_text())
    for number, item in enumerate(record["annotations"]):
        category, box, _ = in_order(found, item["image_id"])[3 * number % 60]
        item.update(category_id=category, bbox=[v + 0.5 for v in box], area=box[2] * box[3])
    path.write_text(json.dumps(record))
    expected = official(path, found)
    assert expected["map50_95"] > 0
    metrics = detector.evaluate(load_dataset("coco", path, image_root=tmp_path),
                                protocol="coco", verbose=False)
    got = {key: -1.0 if getattr(metrics, key) is None else getattr(metrics, key) for key in KEYS}
    assert got == pytest.approx(expected, abs=1e-9)
    assert detector.model.score_threshold == 0.4


def test_the_usual_evaluation_is_unchanged(tmp_path):
    path, _ = make_case(tmp_path, 3)
    dataset = load_dataset("coco", path, image_root=tmp_path)
    detector = Detector("lofop-n", class_names=NAMES, image_size=64, device="cpu")
    seen = []
    detector.model.register_forward_hook(
        lambda *_: seen.append(detector.model.score_threshold))
    metrics = detector.evaluate(dataset, verbose=False)
    assert set(seen) == {0.05} and metrics.protocol == metrics.evaluator == "lofop"
    assert metrics.map_small is None
    detector.evaluate(dataset, verbose=False, protocol="coco")
    assert seen[-1] == 0.001


def test_an_unknown_protocol_is_refused(tmp_path):
    path, _ = make_case(tmp_path, 0, images=1)
    detector = Detector("lofop-n", class_names=NAMES, image_size=64, device="cpu")
    with pytest.raises(LofopError, match="protocol"):
        detector.evaluate(load_dataset("coco", path, image_root=tmp_path), protocol="voc")


def test_without_pycocotools(tmp_path, monkeypatch):
    path, found = make_case(tmp_path, 2)
    dataset = load_dataset("coco", path)
    monkeypatch.setitem(sys.modules, "pycocotools.cocoeval", None)
    monkeypatch.setitem(sys.modules, "pycocotools", None)
    assert protocol.pycocotools_version() is None
    assert evaluate_coco(predictions(found), dataset).evaluator == "lofop"
    with pytest.raises(DependencyError, match=r"lofop\[coco\]"):
        evaluate_coco(predictions(found), dataset, evaluator="pycocotools")
    with pytest.raises(LofopError, match="evaluator"):
        evaluate_coco(predictions(found), dataset, evaluator="other")


@pytest.mark.parametrize("evaluator", ["lofop", "pycocotools"])
def test_nothing_found_and_nothing_to_find(tmp_path, evaluator):
    pytest.importorskip("pycocotools")
    path, _ = make_case(tmp_path, 0, images=2)
    dataset = load_dataset("coco", path)
    empty = [{"boxes": [], "scores": [], "labels": []}] * 2
    assert evaluate_coco(empty, dataset, evaluator=evaluator).map50_95 == 0.0
    for sample in dataset.samples:
        sample.annotations = []
    found = [{"boxes": [[0, 0, 9, 9]], "scores": [0.9], "labels": [0]}] * 2
    metrics = evaluate_coco(found, dataset, evaluator=evaluator)
    assert (metrics.map50_95, metrics.map75, metrics.map_small) == (0.0, None, None)
    with pytest.raises(ValueError, match="one entry per sample"):
        evaluate_coco(empty[:1], dataset, evaluator=evaluator)


def test_the_object_area_is_kept(tmp_path):
    path, _ = make_case(tmp_path, 4)
    dataset = load_dataset("coco", path)
    areas = [a["area"] for a in json.loads(path.read_text())["annotations"]]
    save_dataset(dataset, "coco", tmp_path / "again.json")
    written = json.loads((tmp_path / "again.json").read_text())["annotations"]
    assert sorted(a["area"] for a in written) == sorted(areas)
    dataset.samples[0].annotations[0].mask_area = None
    first = dataset.samples[0].annotations[0]
    assert first.object_area == first.area == first.width * first.height


def test_command_line(tmp_path, capsys):
    from lofop.cli import main

    path, _ = make_case(tmp_path, 0, images=2)
    arguments = ["evaluate", "--config", "lofop-n", "--num-classes", "3", "--size", "64",
                 "--format", "coco", "--source", str(path), "--image-root", str(tmp_path),
                 "--protocol", "coco"]
    assert main(arguments) == 0
    assert "mAP small" in capsys.readouterr().out
    assert main([*arguments, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["protocol"] == "coco" and "map_large" in result


def test_the_publishing_script(tmp_path, monkeypatch, capsys):
    pytest.importorskip("pycocotools")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    import coco_eval

    path, _ = make_case(tmp_path, 0, images=3)
    checkpoint = tmp_path / "model.pt"
    Detector("lofop-n", class_names=NAMES, image_size=64, device="cpu").save(checkpoint)
    arguments = [str(checkpoint), "--annotations", str(path), "--images", str(tmp_path),
                 "--limit", "2", "--device", "cpu", "-o", str(tmp_path / "out.json")]
    result = coco_eval.main(arguments)
    assert result == json.loads((tmp_path / "out.json").read_text())
    assert result["images"] == 2 and "pycocotools" in result["models"][0]["evaluator"]
    assert "| Model | AP | AP50 | AP75 | APs | APm | APl |" in capsys.readouterr().out
    monkeypatch.setattr(coco_eval, "pycocotools_version", lambda: None)
    with pytest.raises(SystemExit):
        coco_eval.main(arguments)
