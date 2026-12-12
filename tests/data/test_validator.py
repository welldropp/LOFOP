"""Tests for the dataset validator."""

from lofop.data.dataset import BoxAnnotation, Category, Dataset, Sample
from lofop.data.validator import Severity, validate_dataset


def make_dataset(annotations, width=100, height=100, image="a.png"):
    ds = Dataset("t", [Category(1, "cat")])
    ds.add_sample(Sample(image=image, width=width, height=height, annotations=annotations))
    return ds


class TestValidator:
    @staticmethod
    def test_clean_dataset_passes(canonical_dataset):
        report = validate_dataset(canonical_dataset)
        assert report.ok
        assert report.issues == []

    @staticmethod
    def test_degenerate_box():
        ds = make_dataset([BoxAnnotation(bbox=(50.0, 50.0, 50.0, 60.0), category_id=1)])
        report = validate_dataset(ds, check_images=False)
        assert not report.ok
        assert "degenerate" in str(report.errors[0])

    @staticmethod
    def test_out_of_bounds_box():
        ds = make_dataset([BoxAnnotation(bbox=(0.0, 0.0, 150.0, 50.0), category_id=1)])
        report = validate_dataset(ds, check_images=False)
        assert any("outside image bounds" in str(e) for e in report.errors)

    @staticmethod
    def test_bounds_tolerance_allows_slight_overflow():
        ds = make_dataset([BoxAnnotation(bbox=(0.0, 0.0, 101.5, 50.0), category_id=1)])
        assert validate_dataset(ds, check_images=False).ok

    @staticmethod
    def test_non_finite_coordinates():
        ds = make_dataset([BoxAnnotation(bbox=(0.0, 0.0, float("nan"), 10.0), category_id=1)])
        report = validate_dataset(ds, check_images=False)
        assert any("non-finite" in str(e) for e in report.errors)

    @staticmethod
    def test_unknown_category():
        ds = make_dataset([BoxAnnotation(bbox=(0.0, 0.0, 10.0, 10.0), category_id=9)])
        report = validate_dataset(ds, check_images=False)
        assert any("unknown category" in str(e) for e in report.errors)

    @staticmethod
    def test_missing_image_is_warning():
        ds = make_dataset([BoxAnnotation(bbox=(0.0, 0.0, 10.0, 10.0), category_id=1)])
        report = validate_dataset(ds, check_images=True)
        assert report.ok  # warnings only
        assert any("not found" in str(w) for w in report.warnings)

    @staticmethod
    def test_duplicate_image_entries():
        ds = Dataset("t", [Category(1, "cat")])
        ds.add_sample(Sample(image="a.png", width=10, height=10))
        ds.add_sample(Sample(image="a.png", width=10, height=10))
        report = validate_dataset(ds, check_images=False)
        assert any("duplicate image" in str(w) for w in report.warnings)

    @staticmethod
    def test_empty_dataset():
        ds = Dataset("t", [])
        report = validate_dataset(ds, check_images=False)
        assert not report.ok
        messages = [i.message for i in report.errors]
        assert any("no categories" in m for m in messages)
        assert any("no samples" in m for m in messages)

    @staticmethod
    def test_no_annotations_warning():
        ds = Dataset("t", [Category(1, "cat")])
        ds.add_sample(Sample(image="a.png", width=10, height=10))
        report = validate_dataset(ds, check_images=False)
        assert any("no annotations" in str(w) for w in report.warnings)

    @staticmethod
    def test_severity_and_summary():
        ds = make_dataset([BoxAnnotation(bbox=(5.0, 5.0, 5.0, 5.0), category_id=1)])
        report = validate_dataset(ds, check_images=False)
        assert report.errors[0].severity is Severity.ERROR
        assert "FAILED" in report.summary()
