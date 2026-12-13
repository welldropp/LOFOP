"""Results.texts: OCR strings travel with their boxes through every Results helper."""

import json

import pytest

from lofop.deploy.postprocess import Results


def ocr_result(**kwargs):
    defaults = dict(
        boxes=[[10.0, 50.0, 90.0, 70.0], [10.0, 10.0, 60.0, 30.0], [70.0, 12.0, 120.0, 28.0]],
        scores=[0.9, 0.8, 0.7], labels=[0, 0, 0], class_names=["text"],
        texts=["world", "hello", "LOFOP"], orig_shape=(100, 140),
    )
    defaults.update(kwargs)
    return Results(**defaults)


def test_texts_default_to_none_for_detection_results():
    result = Results(boxes=[[0, 0, 1, 1]], scores=[0.5], labels=[0])
    assert result.texts is None
    assert result.text == ""
    assert "text" not in result.to_dict()
    assert "text" not in result.to_dict()["detections"][0]


def test_text_joins_lines_in_reading_order():
    # top line ("hello", "LOFOP" left to right), then the lower line ("world")
    assert ocr_result().text == "hello LOFOP\nworld"


def test_to_dict_and_to_json_carry_the_strings():
    result = ocr_result(texts=["wörld", "héllo", "日本"])
    payload = result.to_dict()
    assert [row["text"] for row in payload["detections"]] == ["wörld", "héllo", "日本"]
    assert payload["text"] == result.text
    encoded = result.to_json()
    assert "héllo" in encoded and "日本" in encoded  # UTF-8 kept, not \\u-escaped
    assert json.loads(encoded)["detections"][2]["text"] == "日本"


def test_plain_results_still_escape_like_before():
    result = Results(boxes=[[0, 0, 1, 1]], scores=[0.5], labels=[0], class_names=["é"])
    assert result.to_json() == json.dumps(result.to_dict())


def test_select_keeps_texts_aligned():
    picked = ocr_result().select([2, 0])
    assert picked.texts == ["LOFOP", "world"]
    assert picked.boxes[0] == [70.0, 12.0, 120.0, 28.0]


def test_plot_writes_the_text_as_the_caption():
    pil = pytest.importorskip("PIL.Image")
    image = pil.new("RGB", (140, 100), "white")
    plain = ocr_result(texts=None).plot(image.copy())
    captioned = ocr_result().plot(image.copy())
    assert captioned.size == (140, 100)
    assert plain.tobytes() != captioned.tobytes()  # different labels drawn


def test_a_short_texts_list_reads_as_empty_strings():
    result = ocr_result(texts=["only one"])
    assert [row["text"] for row in result.to_dict()["detections"]] == ["only one", "", ""]
    assert result.select([1]).texts == [""]
    assert result.text == "only one"
