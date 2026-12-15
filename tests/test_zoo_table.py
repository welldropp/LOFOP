"""scripts/generate_zoo_table.py: the Model Zoo & Benchmark table in the docs."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "generate_zoo_table.py"


@pytest.fixture(scope="module")
def zoo():
    spec = importlib.util.spec_from_file_location("generate_zoo_table", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up by name
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def test_native_rows_are_measured(zoo):
    from lofop import LOFOP

    table = zoo.build(["lofop-mb-n", "lofop-ocr-n"], adapters=False, notes=False)
    lines = table.strip().splitlines()
    assert lines[0] == "| " + " | ".join(zoo.HEADER) + " |"
    assert len(lines) == 4  # header, rule, two rows
    # The parameters inference uses: the NMS-free head's training-only branch is left out.
    network = LOFOP("lofop-mb-n", device="cpu").model
    params = sum(p.numel() for p in network.inference_parameters())
    assert params < sum(p.numel() for p in network.parameters())
    mb_n = lines[2].split(" | ")
    assert mb_n[0] == "| **lofop-mb-n**" and mb_n[4] == mb_n[5] == "pending"
    assert mb_n[6] == f"{params / 1e6:.2f}" and float(mb_n[7]) > 0
    ocr = lines[3].split(" | ")
    assert ocr[1] == "ocr" and "lines" in ocr[2]


def test_every_native_variant_named_in_the_request_is_in_the_table(zoo):
    names = {name for name, _ in zoo.NATIVE_ROWS}
    assert names == {"lofop-mb-n", "lofop-mb-s", "lofop-n", "lofop-s", "lofop-m", "lofop-ex",
                     "lofop-seg", "lofop-pos", "lf-detr-n", "lf-detr-s", "lf-detr-ex",
                     "lf-detr-seg", "lf-backv3-t", "lf-backv3-s", "lofop-ocr-n", "lofop-ocr-s"}


def test_adapter_rows_name_loadable_permissive_models(zoo):
    from lofop.ocr import OCR_MODELS
    from lofop.zoo import ADAPTER_MODELS, EXCLUDED_MODELS

    for row in zoo.ADAPTER_ROWS:
        names = [part.strip() for part in row.model.split("(")[0].split("/")]
        for name in names:
            assert name in ADAPTER_MODELS or name in OCR_MODELS, name
            assert name not in EXCLUDED_MODELS
        assert len(row.cells()) == len(zoo.HEADER)
    assert "YOLOv9" in zoo.ADAPTER_NOTES and "GPL-3.0" in zoo.ADAPTER_NOTES


def test_embed_replaces_only_the_marked_block(zoo):
    text = f"before\n{zoo.START}\nold table\n{zoo.END}\nafter\n"
    assert zoo.embed(text, "| new |\n") == f"before\n{zoo.START}\n| new |\n{zoo.END}\nafter\n"
    with pytest.raises(ValueError, match="markers"):
        zoo.embed("no markers here", "| new |\n")


def test_write_and_check(zoo, tmp_path, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text(f"# Zoo\n{zoo.START}\n{zoo.END}\n", encoding="utf-8")
    args = ["--models", "lofop-mb-n", "--no-adapters", "--write", str(doc)]
    assert zoo.main([*args, "--check"]) == 1  # empty block: out of date
    assert zoo.main(args) == 0
    assert "**lofop-mb-n**" in doc.read_text(encoding="utf-8")
    assert zoo.main([*args, "--check"]) == 0
    capsys.readouterr()


def test_docs_embed_an_up_to_date_table(zoo):
    """README.md and SDK_BOOK.md carry exactly what the script generates now."""
    assert zoo.main(["--write", "README.md", "SDK_BOOK.md", "--check"]) == 0


def test_core_lineup_is_the_four_edge_models_plus_native_ocr(zoo):
    assert zoo.CORE_MODELS == ("lofop-n", "lofop-s", "lofop-seg", "lf-detr-n")
    assert zoo.LINEUPS["core"] == (*zoo.CORE_MODELS, "lofop-ocr-n", "lofop-ocr-s")
    assert zoo.LINEUPS["all"] is None
    native = {name for name, _ in zoo.NATIVE_ROWS}
    assert set(zoo.LINEUPS["core"]) <= native


def test_marker_names_the_lineup(zoo):
    core = f"x\n<!-- zoo-table:start:core -->\nold\n{zoo.END}\ny\n"
    assert zoo.lineup_of(core) == "core"
    assert zoo.lineup_of(f"{zoo.START}\n{zoo.END}") == "all"
    assert zoo.embed(core, "| new |\n") == (
        f"x\n<!-- zoo-table:start:core -->\n| new |\n{zoo.END}\ny\n")
    with pytest.raises(ValueError, match="unknown lineup"):
        zoo.lineup_of(f"<!-- zoo-table:start:nope -->\n{zoo.END}")


def test_core_marker_writes_only_core_rows(zoo, tmp_path, capsys):
    doc = tmp_path / "doc.md"
    doc.write_text(f"<!-- zoo-table:start:core -->\n{zoo.END}\n", encoding="utf-8")
    args = ["--models", "lofop-n", "lofop-mb-n", "--no-adapters", "--write", str(doc)]
    assert zoo.main(args) == 0
    text = doc.read_text(encoding="utf-8")
    assert "**lofop-n**" in text and "lofop-mb-n**" not in text
    assert "Phase 1 core edge models" in text
    assert zoo.main([*args, "--check"]) == 0
    capsys.readouterr()


def test_readme_lists_only_the_core_native_models(zoo):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert zoo.lineup_of(readme) == "core"
    book = (ROOT / "SDK_BOOK.md").read_text(encoding="utf-8")
    assert zoo.lineup_of(book) == "all"
    table = readme.split("<!-- zoo-table:start:core -->", 1)[1].split(zoo.END, 1)[0]
    bold = {line.split("**")[1] for line in table.splitlines() if line.startswith("| **")}
    assert bold == set(zoo.LINEUPS["core"])
