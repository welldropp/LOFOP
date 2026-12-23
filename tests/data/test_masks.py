"""Run-length masks: the overlaps of pycocotools, and COCO files that hold them."""

import json

import pytest

np = pytest.importorskip("numpy")

from lofop.core.exceptions import DataError  # noqa: E402
from lofop.data import BoxAnnotation, load_dataset, save_dataset  # noqa: E402
from lofop.data.masks import (  # noqa: E402
    decode_rle,
    encode_masks,
    outline_rle,
    polygons_to_rle,
    rle_area,
    rle_iou,
    valid_rle,
)

HEIGHT, WIDTH = 37, 53


def blobs(seed, count=8):
    """Masks with holes, touching the borders, plus an empty and a full one."""
    rng = np.random.default_rng(seed)
    rows, columns = np.mgrid[:HEIGHT, :WIDTH]
    masks = np.zeros((count, HEIGHT, WIDTH), dtype=bool)
    for mask in masks[2:]:
        for sign in (True, True, False):
            y, x, r = rng.uniform(0, HEIGHT), rng.uniform(0, WIDTH), rng.uniform(3, 16)
            mask[(rows - y) ** 2 + (columns - x) ** 2 < r * r] = sign
    masks[1] = True
    return masks


def test_masks_survive_the_round_trip():
    masks = blobs(0)
    rles = encode_masks(masks)
    assert [rle["size"] for rle in rles] == [[HEIGHT, WIDTH]] * len(masks)
    assert all((decode_rle(rle) == mask).all() for rle, mask in zip(rles, masks))
    assert [rle_area(rle) for rle in rles] == masks.sum(axis=(1, 2)).tolist()
    assert encode_masks(masks[:0]) == []


def test_a_tensor_encodes_like_an_array():
    torch = pytest.importorskip("torch")
    masks = blobs(1)
    for one, other in zip(encode_masks(torch.from_numpy(masks)), encode_masks(masks)):
        assert one["counts"].tolist() == other["counts"].tolist()


def test_overlaps_are_exact():
    found, objects = blobs(2), blobs(3)
    crowd = np.arange(len(objects)) % 2 == 1
    table = rle_iou(encode_masks(found), encode_masks(objects), crowd)
    for i, mask in enumerate(found):
        for j, other in enumerate(objects):
            union = mask.sum() if crowd[j] else (mask | other).sum()
            assert table[i, j] == ((mask & other).sum() / union if union else 0.0)
    assert rle_iou([], encode_masks(objects)).shape == (0, len(objects))


def test_overlaps_and_encoding_equal_pycocotools():
    toolkit = pytest.importorskip("pycocotools.mask")
    found, objects = encode_masks(blobs(4)), encode_masks(blobs(5))
    crowd = [j % 2 for j in range(len(objects))]

    def packed(rles):
        return [toolkit.frPyObjects(rle, HEIGHT, WIDTH) for rle in rles]

    assert (rle_iou(found, objects, crowd)
            == toolkit.iou(packed(found), packed(objects), crowd)).all()
    # COCO's packed strings are read too.
    for rle, string in zip(found, packed(found)):
        assert (decode_rle(string) == decode_rle(rle)).all()
        text = {"size": string["size"], "counts": string["counts"].decode()}
        assert rle_area(text) == rle_area(rle)


def test_a_polygon_covers_the_pixels_whose_centres_it_holds():
    square = decode_rle(polygons_to_rle([[2, 3, 7, 3, 7, 9, 2, 9]], 12, 10))
    expected = np.zeros((12, 10), dtype=bool)
    expected[3:9, 2:7] = True
    assert (square == expected).all()
    # Parts are joined, overlapping ones not cancelled; what lies outside is cut.
    parts = decode_rle(polygons_to_rle(
        [[2, 3, 7, 3, 7, 9, 2, 9], [5, 5, 40, 5, 40, 30, 5, 30], [1, 1]], 12, 10))
    expected[5:, 5:] = True
    assert (parts == expected).all()
    assert rle_area(polygons_to_rle([], 12, 10)) == 0
    assert decode_rle(polygons_to_rle([[-5, -5, 90, -5, 90, 90, -5, 90]], 12, 10)).all()


def test_polygons_are_close_to_what_pycocotools_draws():
    toolkit = pytest.importorskip("pycocotools.mask")
    rng = np.random.default_rng(6)
    angles = np.sort(rng.uniform(0, 2 * np.pi, (40, 11)), axis=1)
    radius = rng.uniform(25, 60, (40, 11))
    for angle, r in zip(angles, radius):
        points = np.stack([80 + r * np.cos(angle), 70 + r * np.sin(angle)], axis=1).ravel()
        mine = polygons_to_rle([points.tolist()], 140, 160)
        theirs = toolkit.merge(toolkit.frPyObjects([points.tolist()], 140, 160))
        assert rle_iou([mine], [theirs])[0, 0] > 0.97


def test_an_annotation_without_an_outline_is_its_box():
    box = BoxAnnotation(bbox=(2.0, 3.0, 7.0, 9.0), category_id=0)
    assert rle_area(outline_rle(box, 12, 10)) == 30


def test_coco_files_keep_run_length_masks(tmp_path):
    mask = blobs(7)[4]
    [rle] = encode_masks(mask[None])
    counts = rle["counts"].tolist()
    (tmp_path / "in.json").write_text(json.dumps({
        "images": [{"id": 1, "file_name": "a.png", "width": WIDTH, "height": HEIGHT}],
        "categories": [{"id": 1, "name": "crowd"}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [1, 2, 30, 20],
                         "area": rle_area(rle), "iscrowd": 1,
                         "segmentation": {"size": [HEIGHT, WIDTH], "counts": counts}}]}))
    dataset = load_dataset("coco", tmp_path / "in.json")
    save_dataset(dataset, "coco", tmp_path / "out.json")
    for path in ("in.json", "out.json"):
        [annotation] = load_dataset("coco", tmp_path / path).samples[0].annotations
        assert annotation.segmentation is None and annotation.is_crowd
        assert (decode_rle(outline_rle(annotation, HEIGHT, WIDTH)) == mask).all()
    annotation.mask_rle = rle  # as LOFOP makes them: numbers in an array
    save_dataset(dataset, "coco", tmp_path / "again.json")
    assert (tmp_path / "again.json").read_text() == (tmp_path / "out.json").read_text()
    with pytest.raises(DataError, match="size of its image"):
        outline_rle(annotation, HEIGHT + 1, WIDTH)


@pytest.mark.parametrize("damaged", [
    {"size": [HEIGHT, WIDTH], "counts": [10, 20]}, {"size": [WIDTH, HEIGHT], "counts": [1961]},
    {"size": [HEIGHT, WIDTH], "counts": [2000, -39]}, {"size": [HEIGHT, WIDTH], "counts": "?!"},
    {"size": [HEIGHT, WIDTH], "counts": None}, {"size": [HEIGHT, WIDTH], "counts": ""},
    {"counts": [1961]},
])
def test_a_damaged_run_length_mask_is_dropped(damaged):
    assert valid_rle({"size": [HEIGHT, WIDTH], "counts": [1961]}, HEIGHT, WIDTH) is not None
    assert valid_rle(damaged, HEIGHT, WIDTH) is None
