"""docTR and TrOCR behind LOFOP(...), without downloading any weights.

docTR runs a stand-in predictor with docTR's document interface, and, when
``python-doctr`` is installed, its real architectures with random weights.
TrOCR runs a tiny randomly initialised ``transformers`` model with a
character tokenizer built offline.
"""

import string
import types

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from lofop import LOFOP  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.data.synthetic import generate_text_dataset  # noqa: E402
from lofop.models.ocr import DocTRModel, TrOCRModel  # noqa: E402

# -- docTR -----------------------------------------------------------------------------


def word(value, confidence, geometry):
    return types.SimpleNamespace(value=value, confidence=confidence, geometry=geometry)


class FakeDocTR:
    """docTR's ocr_predictor interface: a callable returning pages of words."""

    def __init__(self):
        self.reco_predictor = lambda crops: [("line", 0.9) for _ in crops]
        self.det_predictor = None

    def __call__(self, pages):
        words = [word("Hello", 0.95, ((0.1, 0.2), (0.4, 0.3))),
                 word("faint", 0.2, ((0.5, 0.2), (0.7, 0.3))),
                 word("LOFOP", 0.9, ((0.45, 0.2), (0.8, 0.3)))]
        line = types.SimpleNamespace(words=words)
        page = types.SimpleNamespace(blocks=[types.SimpleNamespace(lines=[line])])
        return types.SimpleNamespace(pages=[page])


def test_doctr_words_become_results_with_texts():
    model = LOFOP("doctr-mobile", predictor=FakeDocTR(), device="cpu")
    assert isinstance(model, DocTRModel)
    [result] = model.predict(np.zeros((100, 200, 3), np.uint8))
    assert result.texts == ["Hello", "LOFOP"]  # the 0.2-confidence word is dropped
    assert result.boxes[0] == pytest.approx([20.0, 20.0, 80.0, 30.0])
    assert result.text == "Hello LOFOP"
    assert model.read_crops([np.zeros((8, 8, 3), np.uint8)]) == (["line"], [0.9])


def test_doctr_does_not_train_in_lofop():
    model = LOFOP("doctr-resnet50", predictor=FakeDocTR(), device="cpu")
    with pytest.raises(LofopError, match="reference scripts"):
        model.train(data="text.yaml", epochs=1)


def test_doctr_missing_dependency_names_the_extra(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name.startswith("doctr"):
            raise ModuleNotFoundError(f"No module named {name!r}", name="doctr")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(LofopError, match=r"lofop\[ocr\]"):
        LOFOP("doctr-mobile", device="cpu")


@pytest.fixture(scope="module")
def doctr_model():
    pytest.importorskip("doctr")
    torch.manual_seed(0)
    return LOFOP("doctr-mobile", pretrained=False, device="cpu")


def test_doctr_export_matches_pytorch(doctr_model, tmp_path):
    pytest.importorskip("onnxruntime")
    path = doctr_model.export(tmp_path / "doctr.onnx", image_size=256)
    assert path.exists() and (tmp_path / "doctr.rec.onnx").exists()
    exported = LOFOP(str(path))
    rng = np.random.default_rng(0)
    crops = [rng.integers(0, 255, (32, width, 3), dtype=np.uint8) for width in (64, 128, 200)]
    torch_texts, _ = doctr_model.read_crops(crops)
    onnx_texts, _ = exported.read_crops(crops)
    assert onnx_texts == torch_texts
    [result] = exported.predict(np.full((256, 256, 3), 255, np.uint8))
    assert result.texts is not None


def test_doctr_export_formats(doctr_model, tmp_path):
    with pytest.raises(LofopError, match="onnx or openvino"):
        doctr_model.export(tmp_path / "d.torchscript", format="torchscript")


# -- TrOCR -----------------------------------------------------------------------------


def tiny_trocr():
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    for symbol in string.printable[:95]:
        vocab.setdefault(symbol, len(vocab))
    core = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    core.pre_tokenizer = tokenizers.pre_tokenizers.Split("", behavior="isolated")
    core.decoder = tokenizers.decoders.Fuse()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=core, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
        unk_token="<unk>", cls_token="<s>")
    processor = transformers.TrOCRProcessor(
        image_processor=transformers.ViTImageProcessor(size={"height": 32, "width": 128}),
        tokenizer=tokenizer)
    encoder = transformers.ViTConfig(image_size=(32, 128), patch_size=16, hidden_size=32,
                                     num_hidden_layers=1, num_attention_heads=2,
                                     intermediate_size=64)
    decoder = transformers.TrOCRConfig(vocab_size=len(vocab), d_model=32, decoder_layers=1,
                                       decoder_attention_heads=2, decoder_ffn_dim=64,
                                       max_position_embeddings=64, pad_token_id=0,
                                       bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
    config = transformers.VisionEncoderDecoderConfig.from_encoder_decoder_configs(encoder,
                                                                                   decoder)
    config.decoder_start_token_id, config.pad_token_id, config.eos_token_id = 1, 0, 2
    torch.manual_seed(0)
    model = transformers.VisionEncoderDecoderModel(config=config)
    generation = model.generation_config
    generation.decoder_start_token_id, generation.pad_token_id, generation.eos_token_id = 1, 0, 2
    return model, processor


@pytest.fixture()
def trocr():
    hf_model, processor = tiny_trocr()
    return LOFOP("trocr-small", hf_model=hf_model, processor=processor, device="cpu",
                 max_new_tokens=6)


def test_trocr_reads_lines(trocr):
    assert isinstance(trocr, TrOCRModel)
    texts, scores = trocr.read_crops([np.full((32, 100, 3), 255, np.uint8)] * 2)
    assert len(texts) == 2 and all(isinstance(t, str) for t in texts)
    assert all(0.0 <= s <= 1.0 for s in scores)
    [result] = trocr.predict(np.full((40, 160, 3), 200, np.uint8), conf=0.0)
    # without a detector the whole image is one line
    assert result.boxes in ([], [[0.0, 0.0, 160.0, 40.0]])


def test_trocr_reads_the_lines_a_detector_finds(trocr):
    class Detector:
        def read(self, image, text_score):
            return {"boxes": [[0, 0, 50, 20], [60, 0, 120, 20]]}

    trocr.detector = Detector()
    [result] = trocr.predict(np.full((40, 160, 3), 200, np.uint8), conf=0.0)
    assert len(result.boxes) == len(result.texts) <= 2


def test_trocr_fine_tunes_and_reloads(trocr, tmp_path):
    data = generate_text_dataset(tmp_path / "text", num_images=3, image_size=128, max_words=2,
                                 font_size=(20, 24), words=("ab", "cd"))
    metrics = trocr.train(data, epochs=1, batch=4, device="cpu", output_dir=tmp_path / "run")
    assert metrics is not None and 0.0 <= metrics.word_accuracy <= 1.0
    for folder in ("best", "last"):
        assert (tmp_path / "run" / folder / "config.json").exists()
    reloaded = LOFOP("trocr-small", weights=tmp_path / "run" / "best", device="cpu",
                     max_new_tokens=4)
    assert isinstance(reloaded, TrOCRModel)
    assert len(reloaded.read_crops([np.full((32, 64, 3), 255, np.uint8)])[0]) == 1


def test_trocr_training_needs_cuda_unless_cpu_is_explicit(trocr, tmp_path, monkeypatch):
    data = generate_text_dataset(tmp_path / "text", num_images=1, image_size=96)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(LofopError, match="CUDA"):
        trocr.train(data, epochs=1)


def test_trocr_export_explains_why_not(trocr, tmp_path):
    with pytest.raises(LofopError, match="autoregressive"):
        trocr.export(tmp_path / "trocr.onnx")
