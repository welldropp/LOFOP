"""Tests for the COCO, YOLO, and VOC format adapters and cross-conversion."""

import json
import logging

import pytest
from PIL import Image

from lofop.core.exceptions import DataError
from lofop.data import convert_dataset, load_dataset, save_dataset
from lofop.data.dataset import Category, Dataset, Sample


class TestCoco:
    @staticmethod
    def test_load(coco_file):
        ds = load_dataset("coco", coco_file)
        assert len(ds) == 2
        assert ds.num_annotations == 3
        assert {c.name for c in ds.categories} == {"cat", "dog"}
        box = ds.samples[0].annotations[0]
        assert box.bbox == (10.0, 10.0, 50.0, 40.0)   # xywh -> xyxy
        assert ds.samples[0].annotations[1].attributes["iscrowd"] == 1

    @staticmethod
    def test_roundtrip_preserves_ids_and_boxes(coco_file, tmp_path):
        ds = load_dataset("coco", coco_file)
        out = tmp_path / "out.json"
        save_dataset(ds, "coco", out)
        back = load_dataset("coco", out)
        assert [c.id for c in back.categories] == [1, 3]
        assert [s.id for s in back.samples] == [s.id for s in ds.samples]
        for orig, round_ in zip(ds.samples, back.samples):
            assert [a.bbox for a in orig.annotations] == [a.bbox for a in round_.annotations]

    @staticmethod
    def test_missing_file_and_bad_json(tmp_path):
        with pytest.raises(DataError, match="Cannot read"):
            load_dataset("coco", tmp_path / "nope.json")
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        with pytest.raises(DataError, match="Invalid COCO JSON"):
            load_dataset("coco", bad)

    @staticmethod
    def test_missing_arrays_rejected(tmp_path):
        partial = tmp_path / "partial.json"
        partial.write_text('{"images": []}')
        with pytest.raises(DataError, match="annotations"):
            load_dataset("coco", partial)

    @staticmethod
    def test_unknown_category_rejected(tmp_path):
        payload = (
            '{"images": [{"id": 0, "file_name": "a.png", "width": 10, "height": 10}],'
            ' "annotations": [{"id": 1, "image_id": 0, "category_id": 99, "bbox": [0,0,5,5]}],'
            ' "categories": [{"id": 1, "name": "cat"}]}'
        )
        path = tmp_path / "bad_cat.json"
        path.write_text(payload)
        with pytest.raises(DataError, match="unknown category"):
            load_dataset("coco", path)


class TestYolo:
    @staticmethod
    def test_load_reads_sizes_and_denormalizes(yolo_root):
        ds = load_dataset("yolo", yolo_root)
        assert len(ds) == 2
        assert [c.name for c in ds.categories] == ["cat", "dog"]
        a = next(s for s in ds.samples if s.image == "a.png")
        assert (a.width, a.height) == (100, 80)
        box = a.annotations[0]
        assert box.bbox == pytest.approx((10.0, 10.0, 50.0, 40.0))

    @staticmethod
    def test_save_writes_normalized_labels_and_copies_images(canonical_dataset, tmp_path):
        out = tmp_path / "yolo_out"
        save_dataset(canonical_dataset, "yolo", out)
        assert (out / "classes.txt").read_text() == "cat\ndog\n"
        rows = (out / "labels" / "a.txt").read_text().splitlines()
        assert rows[0].split()[0] == "0"                      # cat -> index 0
        assert rows[0].split()[1:] == ["0.300000", "0.312500", "0.400000", "0.375000"]
        assert (out / "images" / "a.png").is_file()

    @staticmethod
    def test_roundtrip_boxes_survive(canonical_dataset, tmp_path):
        canonical_dataset.samples[0].annotations[1].attributes.clear()  # one object, no crowd
        out = tmp_path / "yolo_rt"
        save_dataset(canonical_dataset, "yolo", out)
        back = load_dataset("yolo", out)
        orig = {s.image: s for s in canonical_dataset.samples}
        for sample in back.samples:
            expected = [a.bbox for a in orig[sample.image].annotations]
            got = [a.bbox for a in sample.annotations]
            assert len(got) == len(expected)
            for got_box, expected_box in zip(got, expected):
                assert got_box == pytest.approx(expected_box, abs=1e-3)

    @staticmethod
    def test_malformed_labels_rejected(yolo_root):
        (yolo_root / "labels" / "a.txt").write_text("0 0.5 0.5\n")
        with pytest.raises(DataError, match="5 fields"):
            load_dataset("yolo", yolo_root)

    @staticmethod
    def test_class_index_out_of_range(yolo_root):
        (yolo_root / "labels" / "a.txt").write_text("7 0.5 0.5 0.2 0.2\n")
        with pytest.raises(DataError, match="out of range"):
            load_dataset("yolo", yolo_root)

    @staticmethod
    def test_missing_layout_pieces(tmp_path):
        with pytest.raises(DataError, match="classes.txt"):
            load_dataset("yolo", tmp_path)


class TestVoc:
    @staticmethod
    def test_roundtrip(canonical_dataset, tmp_path):
        canonical_dataset.samples[0].annotations[1].attributes.clear()  # one object, no crowd
        out = tmp_path / "voc_out"
        save_dataset(canonical_dataset, "voc", out)
        assert (out / "Annotations" / "a.xml").is_file()
        assert (out / "JPEGImages" / "a.png").is_file()
        back = load_dataset("voc", out)
        assert {c.name for c in back.categories} == {"cat", "dog"}
        a = next(s for s in back.samples if s.image == "a.png")
        assert (a.width, a.height) == (100, 80)
        assert a.annotations[0].bbox == pytest.approx((10.0, 10.0, 50.0, 40.0))

    @staticmethod
    def test_missing_annotations_dir(tmp_path):
        with pytest.raises(DataError, match="Annotations"):
            load_dataset("voc", tmp_path)


class TestConvert:
    @pytest.mark.parametrize("target_format", ["yolo", "voc"])
    @staticmethod
    def test_coco_to_other_formats(coco_file, tmp_path, target_format):
        # The fixture's only "dog" is a crowd region; make it a single object.
        payload = json.loads(coco_file.read_text())
        payload["annotations"][1]["iscrowd"] = 0
        coco_file.write_text(json.dumps(payload))
        out = tmp_path / f"as_{target_format}"
        ds = convert_dataset("coco", coco_file, target_format, out,
                             image_root=tmp_path / "imgs")
        assert len(ds) == 2
        back = load_dataset(target_format, out)
        assert back.num_annotations == 3
        assert {c.name for c in back.categories} == {"cat", "dog"}

    @pytest.mark.parametrize("target_format", ["yolo", "voc"])
    @staticmethod
    def test_crowd_regions_do_not_become_objects(coco_file, tmp_path, target_format, monkeypatch):
        """Audit A46: a crowd region used to be written as an ordinary object to train on."""
        from lofop.data.formats import base

        warnings = []
        monkeypatch.setattr(base.logger, "warning", lambda text, *a: warnings.append(text % a))
        source = load_dataset("coco", coco_file)
        assert [a.is_crowd for s in source.samples for a in s.annotations] == [False, True, False]
        out = tmp_path / "out"
        convert_dataset("coco", coco_file, target_format, out,
                        image_root=tmp_path / "imgs")
        assert load_dataset(target_format, out).num_annotations == 2
        assert len(warnings) == 1 and "Left out 1 crowd region(s)" in warnings[0]
        # The source keeps it, and COCO to COCO keeps it too.
        convert_dataset("coco", coco_file, "coco", tmp_path / "again.json")
        again = load_dataset("coco", tmp_path / "again.json")
        assert sum(a.is_crowd for s in again.samples for a in s.annotations) == 1

    @staticmethod
    def test_yolo_to_coco(yolo_root, tmp_path):
        out = tmp_path / "as_coco.json"
        convert_dataset("yolo", yolo_root, "coco", out)
        back = load_dataset("coco", out)
        assert len(back) == 2
        assert back.num_annotations == 3

    @staticmethod
    def test_unknown_format_lists_known_ones(coco_file, tmp_path):
        from lofop.core.exceptions import RegistryError

        with pytest.raises(RegistryError, match="coco"):
            convert_dataset("cocoz", coco_file, "yolo", tmp_path / "x")


@pytest.mark.parametrize("fmt", ["yolo", "voc"])
def test_conversion_copies_images_only(tmp_path, fmt, caplog):
    # An annotation file from elsewhere can name any file of this computer.
    caplog.set_level(logging.WARNING, logger="lofop.data")
    (tmp_path / "images").mkdir()
    (tmp_path / "id_rsa").write_text("PRIVATE KEY")
    Image.new("RGB", (8, 8)).save(tmp_path / "images" / "a.png")
    (tmp_path / "a.json").write_text(json.dumps({
        "images": [{"id": 1, "file_name": "a.png", "width": 8, "height": 8},
                   {"id": 2, "file_name": "../id_rsa", "width": 8, "height": 8}],
        "annotations": [], "categories": [{"id": 0, "name": "a"}],
    }))
    dataset = load_dataset("coco", tmp_path / "a.json", image_root=tmp_path / "images")
    save_dataset(dataset, fmt, tmp_path / "out")
    written = [p for p in (tmp_path / "out").rglob("*") if p.is_file()]
    assert "a.png" in [p.name for p in written]
    assert not any(b"PRIVATE KEY" in p.read_bytes() for p in written)
    assert "is not an image" in caplog.text


def test_dataset_rejects_duplicate_categories():
    with pytest.raises(DataError):
        Dataset("d", [Category(1, "cat"), Category(1, "dog")])
    with pytest.raises(DataError):
        Dataset("d", [Category(1, "cat"), Category(2, "cat")])


def test_sample_ids_assigned_sequentially():
    ds = Dataset("d", [Category(1, "cat")])
    first = ds.add_sample(Sample(image="a.png", width=1, height=1))
    second = ds.add_sample(Sample(image="b.png", width=1, height=1))
    assert (first.id, second.id) == (0, 1)
