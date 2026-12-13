"""OCR data: the synthetic text dataset and transcriptions in COCO files."""

import json

from lofop.data import Dataset
from lofop.data.manager import load_dataset, save_dataset
from lofop.data.synthetic import generate_text_dataset


def test_text_dataset_carries_transcriptions_and_polygons(tmp_path):
    dataset = generate_text_dataset(tmp_path / "text", num_images=4, image_size=160,
                                    max_words=3, words=("alpha", "beta", "gamma"))
    assert isinstance(dataset, Dataset) and len(dataset.samples) == 4
    assert [c.name for c in dataset.categories] == ["text"]
    boxes = [box for sample in dataset.samples for box in sample.annotations]
    assert boxes and all(box.attributes["text"] in {"alpha", "beta", "gamma"} for box in boxes)
    for sample in dataset.samples:
        assert dataset.image_path(sample).exists()
        for box in sample.annotations:
            assert box.segmentation  # the word's rectangle as a polygon
        rects = [box.bbox for box in sample.annotations]  # xyxy
        for i, (ax1, ay1, ax2, ay2) in enumerate(rects):  # words never overlap
            for bx1, by1, bx2, by2 in rects[i + 1:]:
                assert ax2 <= bx1 or bx2 <= ax1 or ay2 <= by1 or by2 <= ay1


def test_text_dataset_is_reproducible(tmp_path):
    first = generate_text_dataset(tmp_path / "a", num_images=2, image_size=96, seed=3)
    second = generate_text_dataset(tmp_path / "b", num_images=2, image_size=96, seed=3)
    words = [[b.attributes["text"] for b in s.annotations] for s in first.samples]
    assert words == [[b.attributes["text"] for b in s.annotations] for s in second.samples]


def test_coco_round_trips_the_text(tmp_path):
    dataset = generate_text_dataset(tmp_path / "text", num_images=2, image_size=128)
    save_dataset(dataset, "coco", tmp_path / "text.json")
    payload = json.loads((tmp_path / "text.json").read_text(encoding="utf-8"))
    assert all("text" in record for record in payload["annotations"])
    loaded = load_dataset("coco", tmp_path / "text.json", image_root=tmp_path / "text")
    assert [b.attributes["text"] for s in loaded.samples for b in s.annotations] == [
        b.attributes["text"] for s in dataset.samples for b in s.annotations]


def test_coco_text_utf8_string_field_loads_as_text(tmp_path):
    payload = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 50}],
        "categories": [{"id": 1, "name": "text"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 2, 30, 10],
             "utf8_string": "Straße"},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [40, 2, 30, 10]},
        ],
    }
    (tmp_path / "coco_text.json").write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_dataset("coco", tmp_path / "coco_text.json")
    first, second = loaded.samples[0].annotations
    assert first.attributes["text"] == "Straße"
    assert "text" not in second.attributes
