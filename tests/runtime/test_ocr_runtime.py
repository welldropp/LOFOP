"""The torch-free OCR runtime and the PP-OCR (RapidOCR) models behind LOFOP(...).

The geometry and decoding helpers run on hand-made arrays. The PP-OCR tests
use the PP-OCRv3 ONNX models that ship inside ``rapidocr-onnxruntime`` (no
download) and skip when that package is not installed.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from lofop import LOFOP, list_models  # noqa: E402
from lofop.core.exceptions import LofopError, ModelError  # noqa: E402
from lofop.ocr import OCR_MODELS, is_ocr_name, ocr_spec  # noqa: E402
from lofop.runtime.ocr import (  # noqa: E402
    DetectionSettings,
    RecognitionSettings,
    crop_quad,
    ctc_greedy,
    db_boxes,
    detection_input,
    order_quad,
    quad_box,
    recognition_batch,
)


def text_image(lines=("Hello LOFOP 2026", "open source OCR"), size=(480, 200)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=34)
    for row, line in enumerate(lines):
        draw.text((20, 25 + 80 * row), line, fill="black", font=font)
    return image


# -- names ------------------------------------------------------------------------


@pytest.mark.parametrize("name, expected", [
    ("rapidocr", "rapidocr"), ("PP-OCRv4", "ppocr-v4"), ("ppocr_v3", "ppocr-v3"),
    ("lofop-ocr", "lofop-ocr-n"), ("ocr-s", "lofop-ocr-s"), ("doctr-mobile", "doctr-mobile"),
    ("TrOCR-small", "trocr-small"),
])
def test_ocr_names_and_aliases(name, expected):
    assert is_ocr_name(name)
    assert ocr_spec(name).name == expected


def test_ocr_models_are_permissively_licensed_and_listed():
    assert {spec.license for spec in OCR_MODELS.values()} <= {"Apache-2.0", "MIT"}
    assert list_models()["ocr"] == list(OCR_MODELS)
    assert not is_ocr_name("lofop-n") and not is_ocr_name("text.onnx")


def test_unknown_ocr_name_lists_the_known_ones():
    with pytest.raises(ModelError, match="Unknown OCR model") as caught:
        LOFOP("doctr-tiny")
    assert "doctr-mobile" in str(caught.value)


# -- geometry and decoding --------------------------------------------------------


def test_ctc_greedy_collapses_repeats_and_drops_blanks():
    charset = ["<blank>", "a", "b"]
    steps = [1, 1, 0, 1, 2, 2, 0]  # a a _ a b b _  ->  "aab"
    probabilities = np.full((len(steps), 3), 0.05, np.float32)
    for row, index in enumerate(steps):
        probabilities[row, index] = 0.9
    text, score = ctc_greedy(probabilities, charset, blank=0)
    assert text == "aab"
    assert score == pytest.approx(0.9)
    assert ctc_greedy(np.eye(3)[[0, 0]], charset) == ("", 0.0)


def test_order_quad_starts_top_left_clockwise():
    quad = order_quad([[10, 20], [0, 0], [10, 0], [0, 20]])
    assert quad.tolist() == [[0, 0], [10, 0], [10, 20], [0, 20]]
    assert quad_box(quad) == [0.0, 0.0, 10.0, 20.0]


def test_db_boxes_finds_a_region_and_grows_it_back():
    probability = np.zeros((64, 128), np.float32)
    probability[24:40, 20:100] = 0.95
    settings = DetectionSettings(thresh=0.3, box_thresh=0.5, unclip_ratio=1.5)
    [(quad, score)] = db_boxes(probability, settings, image_shape=(128, 256))
    x1, y1, x2, y2 = quad_box(quad)
    assert score == pytest.approx(0.95, abs=1e-3)
    # grown past the shrunk region, then scaled x2 to the image
    assert x1 < 40 and x2 > 198 and y1 < 48 and y2 > 78
    assert db_boxes(np.zeros((32, 32), np.float32), settings) == []


def test_detection_input_sizes():
    image = np.zeros((300, 500, 3), np.uint8)
    tensor, (height, width) = detection_input(image, DetectionSettings(limit_side_len=320))
    assert tensor.shape == (1, 3, height, width) and tensor.dtype == np.float32
    assert max(height, width) <= 320 and height % 32 == 0 and width % 32 == 0
    tensor, shape = detection_input(image, DetectionSettings(limit_side_len=256,
                                                             limit_type="fixed"))
    assert tensor.shape == (1, 3, 256, 256) and shape == (256, 256)
    _, (height, width) = detection_input(image, DetectionSettings(limit_side_len=736,
                                                                  limit_type="min"))
    assert min(height, width) >= 704


def test_recognition_batch_pads_to_the_widest_line():
    settings = RecognitionSettings(charset=["<blank>", "a"], height=32, min_width=64,
                                   max_width=200)
    crops = [np.full((16, 32, 3), 255, np.uint8), np.full((16, 160, 3), 255, np.uint8)]
    batch = recognition_batch(crops, settings)
    assert batch.shape == (2, 3, 32, 200)  # 160 px wide at height 16 -> 320, capped at 200
    assert np.all(batch[0, :, :, 64:] == 0)  # padding after the 64-px line


def test_crop_quad_turns_tall_text_upright():
    image = np.zeros((100, 100, 3), np.uint8)
    tall = order_quad([[10, 10], [20, 10], [20, 80], [10, 80]])
    assert crop_quad(image, tall).shape[:2] == (10, 70)


def test_settings_round_trip_through_dicts():
    detection = DetectionSettings(limit_side_len=640, channel_order="bgr", thresh=0.25)
    assert DetectionSettings.from_dict(detection.__dict__) == detection
    recognition = RecognitionSettings(charset=["<blank>", "x"], height=48, blank=0)
    assert RecognitionSettings.from_dict(recognition.__dict__) == recognition


# -- PP-OCR through RapidOCR's bundled models ------------------------------------


@pytest.fixture(scope="module")
def rapidocr_model():
    pytest.importorskip("rapidocr_onnxruntime")
    pytest.importorskip("onnxruntime")
    return LOFOP("rapidocr", device="cpu")


def test_rapidocr_reads_rendered_text(rapidocr_model):
    [result] = rapidocr_model.predict(text_image())
    assert result.class_names == ["text"] and len(result) == 2
    assert [t.lower() for t in result.texts] == ["hello lofop 2026", "open source ocr"]
    assert result.text.lower() == "hello lofop 2026\nopen source ocr"
    assert all(score >= 0.5 for score in result.scores)


def test_rapidocr_export_round_trips_torch_free(rapidocr_model, tmp_path):
    path = rapidocr_model.export(tmp_path / "pp.onnx")
    assert path.exists() and (tmp_path / "pp.rec.onnx").exists()
    script = (
        "import sys\n"
        "from lofop import LOFOP\n"
        f"model = LOFOP({str(path)!r})\n"
        f"[r] = model.predict({str(tmp_path / 'page.png')!r})\n"
        "print('|'.join(r.texts))\n"
        "assert 'torch' not in sys.modules, 'torch was imported'\n"
    )
    text_image().save(tmp_path / "page.png")
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr
    [expected] = rapidocr_model.predict(str(tmp_path / "page.png"))
    assert done.stdout.strip() == "|".join(expected.texts)


def test_rapidocr_runs_without_torch():
    pytest.importorskip("rapidocr_onnxruntime")
    script = (
        "import sys\n"
        "from PIL import Image, ImageDraw\n"
        "from lofop import LOFOP\n"
        "image = Image.new('RGB', (200, 60), 'white')\n"
        "ImageDraw.Draw(image).text((10, 10), 'abc', fill='black')\n"
        "LOFOP('rapidocr').predict(image)\n"
        "heavy = [m for m in ('torch', 'transformers') if m in sys.modules]\n"
        "assert not heavy, heavy\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr


def test_rapidocr_evaluate_scores_boxes_and_text(rapidocr_model, tmp_path):
    from lofop.data.synthetic import generate_text_dataset

    dataset = generate_text_dataset(tmp_path / "text", num_images=3, image_size=256,
                                    font_size=(26, 30), words=("LOFOP", "camera", "orbit"))
    metrics = rapidocr_model.evaluate(dataset, batch_size=2, verbose=False)
    assert 0.0 <= metrics.map50_95 <= metrics.map50 <= 1.0
    assert metrics.lines > 0 and 0.0 <= metrics.word_accuracy <= 1.0
    assert metrics.map50 > 0.5 and metrics.e2e_f1 > 0.5


def test_ppocr_v4_needs_its_files_and_accepts_a_folder(rapidocr_model, tmp_path):
    with pytest.raises(ModelError, match="PP-OCRv4 detector and recognizer"):
        LOFOP("ppocr-v4")
    folder = tmp_path / "v4"
    folder.mkdir()
    with pytest.raises(ModelError, match="det"):
        LOFOP("ppocr-v4", weights=folder)
    # stand-ins for the published v4 files: the bundled v3 graphs, renamed
    shutil.copy(rapidocr_model.det_model, folder / "ch_PP-OCRv4_det_infer.onnx")
    shutil.copy(rapidocr_model.rec_model, folder / "ch_PP-OCRv4_rec_infer.onnx")
    model = LOFOP("ppocr-v4", weights=folder, device="cpu")
    assert model.name == "ppocr-v4"
    assert model.predict(text_image(("LOFOP",)))[0].texts == ["LOFOP"]


def test_rapidocr_does_not_train(rapidocr_model):
    with pytest.raises(LofopError, match="PaddlePaddle"):
        rapidocr_model.train(data="anything.yaml")


def test_rapidocr_missing_dependency_names_the_extra(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "rapidocr_onnxruntime":
            raise ModuleNotFoundError("No module named 'rapidocr_onnxruntime'",
                                      name="rapidocr_onnxruntime")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(LofopError, match=r"lofop\[ocr\]"):
        LOFOP("rapidocr")


def test_export_of_an_export_is_refused(rapidocr_model, tmp_path):
    exported = LOFOP(str(rapidocr_model.export(tmp_path / "pp.onnx")))
    with pytest.raises(LofopError, match="already exported"):
        exported.export(tmp_path / "again.onnx")
    assert Path(exported.model_path).name == "pp.onnx"


@pytest.mark.parametrize("name", ["../other.onnx", "/etc/passwd", "sub/rec.onnx",
                                  "..\\other.onnx", "C:rec.onnx", ".."])
def test_the_recognizer_must_lie_next_to_the_detector(tmp_path, name):
    from lofop.runtime.ocr import OCRPipeline

    detector = tmp_path / "ocr.onnx"
    detector.write_bytes(b"")
    with pytest.raises(LofopError, match="outside its own folder"):
        OCRPipeline(detector, metadata={"ocr": {"recognition": {"file": name}}})
