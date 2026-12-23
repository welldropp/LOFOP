"""The native OCR models (lofop-ocr-n / lofop-ocr-s): network, losses, training, export.

Everything runs on the CPU at small sizes on the synthetic text dataset;
nothing is downloaded.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from lofop import LOFOP  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.data.synthetic import generate_text_dataset  # noqa: E402
from lofop.models import LofopOCR  # noqa: E402
from lofop.models.ocr import LofopOCRModel  # noqa: E402
from lofop.models.ocr_net import db_targets  # noqa: E402
from lofop.ocr import OCROnnxModel, is_ocr_checkpoint  # noqa: E402
from lofop.registries import MODELS  # noqa: E402
from lofop.training.ocr_metrics import OCRMetrics, edit_distance  # noqa: E402

WORDS = ("LOFOP", "text", "ocr", "line")


@pytest.fixture(scope="module")
def text_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("ocr")
    train = generate_text_dataset(root / "train", num_images=6, image_size=128,
                                  max_words=2, font_size=(20, 24), words=WORDS)
    val = generate_text_dataset(root / "val", num_images=2, image_size=128, max_words=2,
                                font_size=(20, 24), words=WORDS, seed=1)
    return train, val


@pytest.fixture(scope="module")
def trained(text_data, tmp_path_factory):
    """lofop-ocr-n after one CPU epoch, with its run folder."""
    train, val = text_data
    run = tmp_path_factory.mktemp("run")
    model = LOFOP("lofop-ocr-n", device="cpu", image_size=128)
    metrics = model.train(train_data=train, val_data=val, epochs=1, batch=3, workers=0,
                          device="cpu", output_dir=run)
    return model, metrics, run


# -- the network --------------------------------------------------------------------


def test_lofop_ocr_is_registered_and_sized():
    assert "LofopOCR" in MODELS
    sizes = {name: sum(p.numel() for p in LOFOP(name, device="cpu").network.parameters())
             for name in ("lofop-ocr-n", "lofop-ocr-s")}
    assert 1.0e6 < sizes["lofop-ocr-n"] < 1.4e6
    assert 3.2e6 < sizes["lofop-ocr-s"] < 3.8e6


def test_detector_and_recognizer_shapes():
    network = LOFOP("lofop-ocr-n", device="cpu").network
    assert isinstance(network, LofopOCR)
    network.train()
    maps = network.detect(torch.rand(2, 3, 96, 128))
    assert set(maps) == {"probability_logits", "probability", "threshold", "binary_logits"}
    assert all(m.shape == (2, 1, 96, 128) for m in maps.values())
    network.eval()
    with torch.no_grad():
        probability = network(torch.rand(1, 3, 64, 96))
    assert probability.shape == (1, 1, 64, 96) and 0 <= float(probability.min())
    logits = network.recognize(torch.rand(3, 3, network.line_height, 120))
    assert logits.shape == (3, 30, len(network.charset) + 1)  # width / 4 steps, + blank


def test_db_targets_shrink_and_threshold_band():
    maps = db_targets([np.array([[10, 10], [90, 10], [90, 40], [10, 40]])], [False], 64, 100)
    shrink, shrink_mask, threshold, threshold_mask = maps
    assert maps.shape == (4, 64, 100) and maps.dtype == np.float32
    assert shrink[25, 50] == 1 and shrink[12, 12] == 0  # the border is shrunk away
    assert threshold_mask[10, 50] == 1 and 0.3 <= threshold[10, 50] <= 0.7
    ignored = db_targets([np.array([[10, 10], [90, 10], [90, 40], [10, 40]])], [True], 64, 100)
    assert ignored[0].sum() == 0 and ignored[1][25, 50] == 0


def test_losses_are_finite_and_reach_every_branch():
    network = LOFOP("lofop-ocr-n", device="cpu").network.train()
    polygon = np.array([[16, 16], [100, 16], [100, 48], [16, 48]])
    maps = torch.from_numpy(db_targets([polygon], [False], 64, 128)).unsqueeze(0)
    detection = network.detection_loss(torch.rand(1, 3, 64, 128), maps)
    assert set(detection) == {"total", "probability", "binary", "threshold"}
    labels = torch.tensor(network.encode("ocr") + network.encode("LOFOP"))
    recognition = network.recognition_loss(torch.rand(2, 3, network.line_height, 96), labels,
                                           torch.tensor([3, 5]))
    (detection["total"] + recognition).backward()
    assert torch.isfinite(detection["total"]) and torch.isfinite(recognition)
    for part in (network.backbone, network.det_head.probability, network.det_head.threshold,
                 network.recognizer):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in part.parameters())


def test_extend_charset_keeps_trained_rows():
    network = LOFOP("lofop-ocr-n", device="cpu").network
    before = network.recognizer.classifier.weight.detach().clone()
    assert network.extend_charset(["é", "a", "ß"]) == 2  # "a" is already known
    after = network.recognizer.classifier.weight
    assert after.shape[0] == before.shape[0] + 2
    assert torch.equal(after[: before.shape[0]], before)
    assert network.charset[-2:] == ["é", "ß"] and network.encode("éa")[0] == len(
        network.charset) - 1


def test_unique_charset_is_required():
    with pytest.raises(LofopError, match="unique"):
        LOFOP("lofop-ocr-n", device="cpu", charset="aab")


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3 and edit_distance("", "ab") == 2


# -- training -----------------------------------------------------------------------


def test_training_writes_checkpoints_that_reopen(trained):
    model, metrics, run = trained
    assert isinstance(metrics, OCRMetrics)
    assert 0.0 <= metrics.map50_95 <= 1.0 and 0.0 <= metrics.word_accuracy <= 1.0
    assert metrics.char_error_rate >= 0.0 and metrics.lines > 0
    for name in ("best.pt", "last.pt"):
        assert (run / name).exists() and is_ocr_checkpoint(run / name)
    reopened = LOFOP(str(run / "best.pt"), device="cpu")
    assert isinstance(reopened, LofopOCRModel)
    assert reopened.charset == model.charset and reopened.network.image_size == 128


def test_checkpoint_detection_needs_no_torch(trained):
    _, _, run = trained
    script = (
        "import sys\n"
        "from lofop.ocr import is_ocr_checkpoint\n"
        f"assert is_ocr_checkpoint({str(run / 'best.pt')!r})\n"
        "assert 'torch' not in sys.modules\n"
    )
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          check=False)
    assert done.returncode == 0, done.stderr


def test_training_needs_cuda_unless_cpu_is_explicit(text_data, monkeypatch):
    train, _ = text_data
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = LOFOP("lofop-ocr-n", device="cpu")
    with pytest.raises(LofopError, match="CUDA"):
        model.train(train_data=train, epochs=1)


def test_training_rejects_bad_sizes(text_data):
    train, _ = text_data
    model = LOFOP("lofop-ocr-n", device="cpu")
    with pytest.raises(LofopError, match="multiple of 32"):
        model.train(train_data=train, epochs=1, imgsz=100, device="cpu")
    with pytest.raises(LofopError, match="at least 1"):
        model.train(train_data=train, epochs=0, device="cpu")


def test_predict_and_evaluate_use_the_shared_lifecycle(trained, text_data):
    model, _, _ = trained
    _, val = text_data
    [result] = model.predict(str(val.image_path(val.samples[0])), conf=0.0)
    assert result.texts is not None and len(result.texts) == len(result.boxes)
    metrics = model.evaluate(data=val, batch_size=2, verbose=False)
    assert isinstance(metrics, OCRMetrics)
    with pytest.raises(LofopError):
        model.track(["frame.jpg"])


# -- export -------------------------------------------------------------------------


def test_onnx_export_reads_like_pytorch_without_torch(trained, text_data, tmp_path):
    pytest.importorskip("onnxruntime")
    model, _, _ = trained
    _, val = text_data
    path = model.export(tmp_path / "ocr.onnx")
    assert path.exists() and (tmp_path / "ocr.rec.onnx").exists()
    exported = LOFOP(str(path))
    assert isinstance(exported, OCROnnxModel)
    image = str(val.image_path(val.samples[0]))
    [torch_result] = model.predict(image, conf=0.0)
    [onnx_result] = exported.predict(image, conf=0.0)
    assert onnx_result.texts == torch_result.texts
    assert np.allclose(onnx_result.boxes, torch_result.boxes, atol=1.0)
    crops = [np.full((32, 80, 3), 255, np.uint8), np.zeros((20, 140, 3), np.uint8)]
    assert exported.read_crops(crops)[0] == model.read_crops(crops)[0]


def test_lofop_ocr_s_exports(tmp_path):
    pytest.importorskip("onnxruntime")
    model = LOFOP("lofop-ocr-s", device="cpu", image_size=128)
    path = model.export(tmp_path / "s.onnx")
    assert isinstance(LOFOP(str(path)), OCROnnxModel)


@pytest.mark.torchscript
def test_torchscript_export_writes_the_pair_and_contract(trained, tmp_path):
    model, _, _ = trained
    path = model.export(tmp_path / "ocr.torchscript", format="torchscript")
    assert path.exists() and (tmp_path / "ocr.rec.torchscript").exists()
    contract = json.loads((tmp_path / "ocr.lofop.json").read_text())
    assert contract["task"] == "ocr"
    assert contract["ocr"]["recognition"]["charset"][1:] == model.charset
    detector = torch.jit.load(str(path))
    assert detector(torch.rand(1, 3, 128, 128)).shape[-2:] == (128, 128)


def test_unknown_export_format_is_refused(trained, tmp_path):
    model, _, _ = trained
    with pytest.raises(LofopError):
        model.export(tmp_path / "ocr.xyz", format="coreml")


class _RunsCodeWhenUnpickled:
    """Pickles to a call of Path.touch: loading it unsafely creates a file."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return (Path.touch, (self.marker,))


def test_crafted_ocr_checkpoint_is_refused_without_running_code(tmp_path):
    marker = tmp_path / "code-ran"
    path = tmp_path / "crafted.pt"
    torch.save({"format": "lofop-ocr-checkpoint", "payload": _RunsCodeWhenUnpickled(marker)},
               str(path))
    assert is_ocr_checkpoint(path)  # routed to the OCR loader by its marker
    with pytest.raises(LofopError, match="Refused to load the OCR checkpoint"):
        LOFOP(str(path))
    assert not marker.exists()
