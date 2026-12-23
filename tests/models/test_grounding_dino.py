"""Grounding DINO: open-vocabulary, text-prompted detection.

Runs offline on a tiny randomly initialized Grounding DINO with a small
word-level vocabulary, saved the way the published checkpoints are, so the
adapter loads it through the same ``from_pretrained`` path.
"""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from PIL import Image  # noqa: E402

from lofop import LOFOP, list_models  # noqa: E402
from lofop.cli import main  # noqa: E402
from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.data.synthetic import generate_shapes_dataset  # noqa: E402
from lofop.models.adapters import GroundingDINOModel, _prompt_phrases  # noqa: E402
from lofop.zoo import ADAPTER_MODELS, adapter_spec, is_adapter_name  # noqa: E402

WORDS = ["helmet", "safety", "vest", "person", "box", "disc", "car"]
MAX_TEXT = 16


def write_tiny_grounding_dino(root):
    """Save a tiny random model and its processor under ``root``; returns the folder."""
    vocab = root / "vocab.txt"
    vocab.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", *WORDS]))
    tokenizer = transformers.BertTokenizer(str(vocab))
    config = transformers.GroundingDinoConfig(
        backbone_config=transformers.SwinConfig(
            embed_dim=16, depths=[1, 1, 1, 1], num_heads=[1, 1, 2, 2], window_size=4,
            out_features=["stage2", "stage3", "stage4"]),
        text_config=transformers.BertConfig(
            vocab_size=len(tokenizer), hidden_size=32, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=64),
        d_model=32, encoder_layers=1, decoder_layers=2, encoder_ffn_dim=64,
        decoder_ffn_dim=64, encoder_attention_heads=2, decoder_attention_heads=2,
        num_queries=20, max_text_len=MAX_TEXT,
    )
    torch.manual_seed(0)
    transformers.GroundingDinoForObjectDetection(config).save_pretrained(root / "model")
    processor = transformers.GroundingDinoProcessor(
        image_processor=transformers.GroundingDinoImageProcessor(
            size={"shortest_edge": 128, "longest_edge": 160}),
        tokenizer=tokenizer,
    )
    processor.save_pretrained(root / "model")
    return root / "model"


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    return write_tiny_grounding_dino(tmp_path_factory.mktemp("grounding-dino"))


@pytest.fixture
def model(weights):
    return LOFOP("grounding-dino-tiny", weights=weights, device="cpu")


def scene(width=140, height=100):
    return Image.new("RGB", (width, height), (90, 140, 200))


# -- names ---------------------------------------------------------------------------------


@pytest.mark.parametrize("name,expected", [
    ("grounding-dino-tiny", "grounding-dino-tiny"), ("Grounding_DINO-T", "grounding-dino-tiny"),
    ("groundingdino-base", "grounding-dino-base"), ("grounding-dino-b", "grounding-dino-base"),
])
def test_names_and_aliases(name, expected):
    assert is_adapter_name(name)
    assert adapter_spec(name).name == expected


def test_listed_open_vocabulary_and_apache():
    assert list_models()["grounding-dino"] == ["grounding-dino-tiny", "grounding-dino-base"]
    for name in ("grounding-dino-tiny", "grounding-dino-base"):
        spec = ADAPTER_MODELS[name]
        assert spec.license == "Apache-2.0" and spec.task == "open-vocab"


def test_lofop_returns_the_adapter(model):
    assert isinstance(model, GroundingDINOModel)
    assert model.class_names == [] and model.image_size == 128


# -- text-prompted prediction ----------------------------------------------------------------


def test_prompts_become_the_class_names_of_standard_results(model):
    [result] = model.predict(scene(), text_prompts=["helmet", "Safety vest"], conf=0.0)
    assert result.class_names == ["helmet", "Safety vest"]
    assert len(result) > 0 and set(result.labels) <= {0, 1}
    assert set(result.names) <= {"helmet", "Safety vest"}
    assert result.orig_shape == (100, 140)
    for x1, y1, x2, y2 in result.boxes:
        assert 0 <= x1 <= x2 <= 140 and 0 <= y1 <= y2 <= 100
    assert result.scores == sorted(result.scores, reverse=True)


def test_scores_are_each_prompts_best_token_probability(model):
    model.predict(scene(), text_prompts=["safety vest", "car"])
    inputs = dict(model._text)
    inputs.update(model.processor.image_processor(images=scene(), return_tensors="pt"))
    with torch.no_grad():
        probabilities = model.hf_model(**inputs).logits[0].sigmoid()
    tokens = inputs["input_ids"][0].tolist()
    vocab = model.processor.tokenizer.convert_tokens_to_ids
    vest = probabilities[:, [tokens.index(vocab("safety")), tokens.index(vocab("vest"))]]
    car = probabilities[:, tokens.index(vocab("car"))]
    best = torch.stack([vest.amax(dim=1), car], dim=1).max().item()
    [result] = model.predict(scene(), conf=0.0)
    assert result.scores[0] == pytest.approx(best, abs=1e-6)


def test_prompts_persist_until_replaced(model):
    model.predict(scene(), text_prompts="person. car")
    assert model.text_prompts == ["person", "car"]
    [result] = model.predict(scene(), conf=0.0)
    assert result.class_names == ["person", "car"]
    model.predict(scene(), text_prompts=["box"])
    assert model.text_prompts == ["box"]


def test_classes_and_per_class_conf_name_prompts(model):
    [result] = model.predict(scene(), text_prompts=["helmet", "vest"], conf=0.0,
                             classes="vest")
    assert set(result.names) == {"vest"}
    [result] = model.predict(scene(), conf={"helmet": 1.0, "vest": 0.0})
    assert "helmet" not in result.names


def test_phrases_are_split_cleaned_and_deduplicated():
    assert _prompt_phrases("helmet. safety  vest.") == ["helmet", "safety vest"]
    assert _prompt_phrases(["helmet", "helmet", " vest. "]) == ["helmet", "vest"]
    with pytest.raises(LofopError, match="empty"):
        _prompt_phrases(" . ")
    with pytest.raises(LofopError, match="strings"):
        _prompt_phrases([3])


def test_predict_without_prompts_explains(model):
    with pytest.raises(LofopError, match="text_prompts"):
        model.predict(scene())


def test_too_many_prompts_for_the_text_encoder_are_refused(model):
    with pytest.raises(LofopError, match=f"at most {MAX_TEXT}"):
        model.predict(scene(), text_prompts=[f"{a} {b}" for a in WORDS[:3] for b in WORDS[3:]])


def test_fixed_class_models_refuse_text_prompts():
    native = LOFOP("lofop-n", device="cpu")
    with pytest.raises(LofopError, match="open-vocabulary model"):
        native.predict(scene(), text_prompts=["helmet"])
    assert len(native.predict(scene())) == 1  # without prompts nothing changes


def test_prompts_can_be_given_when_opening(weights):
    model = LOFOP("grounding-dino-tiny", weights=weights, device="cpu",
                  text_prompts=["helmet", "vest"])
    assert model.class_names == ["helmet", "vest"]
    assert "helmet, vest" in model.summary()


# -- the rest of the lifecycle -----------------------------------------------------------------


def test_evaluate_prompts_with_the_dataset_classes(model, tmp_path):
    data = generate_shapes_dataset(tmp_path / "data", num_images=2, image_size=64, seed=0)
    metrics = model.evaluate(data)
    assert model.text_prompts == ["box", "disc"]
    assert 0.0 <= metrics.map50 <= 1.0


def test_training_and_export_are_refused_with_directions(model, tmp_path):
    with pytest.raises(LofopError, match="zero-shot"):
        model.train(train_data=object(), device="cpu", epochs=1)
    with pytest.raises(LofopError, match="text as well as pixels"):
        model.export(tmp_path / "gd.onnx")


@pytest.fixture(autouse=True)
def _local_hub(weights, monkeypatch):
    """Serve the published hub ids from the tiny local copy (no network)."""
    for name in ("AutoModelForZeroShotObjectDetection", "AutoProcessor"):
        loader = getattr(transformers, name)
        original = loader.from_pretrained.__func__

        def local(cls, source, *args, _original=original, **kwargs):
            if str(source).startswith("IDEA-Research/"):
                source = weights
            return _original(cls, source, *args, **kwargs)

        monkeypatch.setattr(loader, "from_pretrained", classmethod(local))


def test_published_ids_load_through_transformers_auto_classes():
    model = LOFOP("grounding-dino-base", device="cpu")
    assert model.name == "grounding-dino-base"
    [result] = model.predict(scene(), text_prompts="car", conf=0.0)
    assert set(result.names) == {"car"}


def test_cli_json_lists_prompt_names(tmp_path, capsys):
    image = tmp_path / "scene.png"
    scene().save(image)
    assert main(["predict", "--model", "grounding-dino-tiny", "--source", str(image),
                 "--device", "cpu", "--text-prompts", "helmet", "vest", "--conf", "0",
                 "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert set(payload[0]["names"]) <= {"helmet", "vest"} and payload[0]["names"]
