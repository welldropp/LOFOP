#!/usr/bin/env python3
"""Generate LOFOP's Model Zoo & Benchmark table and embed it in the docs.

::

    python scripts/generate_zoo_table.py                       # print the table
    python scripts/generate_zoo_table.py --write README.md SDK_BOOK.md
    python scripts/generate_zoo_table.py --models lofop-n lofop-ocr-n --no-adapters

**Native rows are measured here.** Each native variant is instantiated from
its config; ``Params(M)`` counts every parameter and ``FLOPs(G)`` is
:func:`lofop.utils.benchmark.count_flops` (2 x MACs of the convolution and
linear layers) for one image at the model's input size, run through the same
``predict`` path :meth:`lofop.Detector.summary` uses. OCR rows add one text
line at the recognizer's widest input. ``AP^val`` / ``AP_50^val`` read
``pending`` until the COCO pretraining runs finish and their weights are
published; nothing in this table is estimated.

**Adapter rows quote the authors.** The accuracy, parameter and FLOP figures
of the third-party Apache-2.0 / MIT models are the numbers their authors
publish for COCO ``val2017`` (OCR models: the benchmark named in the row),
cited in the footnotes. LOFOP has not re-measured them; ``LOFOP(name).evaluate(
data="coco")`` scores any of them with LOFOP's own evaluator. A cell reads
``—`` where the authors publish no figure.

``--write`` replaces the text between ``<!-- zoo-table:start -->`` and
``<!-- zoo-table:end -->`` in each file; ``--check`` exits non-zero when a
file's table is out of date (for CI). A file whose start marker names a
lineup, ``<!-- zoo-table:start:core -->``, gets only that lineup's native rows
(see :data:`LINEUPS`); the README uses ``core``, the SDK Book the full table.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- zoo-table:start -->", "<!-- zoo-table:end -->"
START_PREFIX = "<!-- zoo-table:start"
HEADER = ("Model", "Task", "Input shape", "Dataset", "AP^val", "AP_50^val", "Params(M)",
          "FLOPs(G)", "Supported Exports")

ALL_FORMATS = "onnx, tensorrt, openvino, litert, torchscript"

# (name, task) of every native variant in the table, in display order.
NATIVE_ROWS: tuple[tuple[str, str], ...] = (
    ("lofop-mb-n", "detect"), ("lofop-mb-s", "detect"),
    ("lofop-n", "detect"), ("lofop-s", "detect"), ("lofop-m", "detect"),
    ("lofop-ex", "detect"), ("lofop-seg", "segment"), ("lofop-pos", "pose"),
    ("lf-detr-n", "detect"), ("lf-detr-s", "detect"), ("lf-detr-ex", "detect"),
    ("lf-detr-seg", "segment"), ("lf-backv3-t", "detect"), ("lf-backv3-s", "detect"),
    ("lofop-ocr-n", "ocr"), ("lofop-ocr-s", "ocr"),
)

#: Phase 1 core edge models: the primary training, benchmark and release focus.
CORE_MODELS: tuple[str, ...] = ("lofop-n", "lofop-s", "lofop-seg", "lf-detr-n")

#: Native rows per lineup a file's start marker can name; ``None`` means all.
LINEUPS: dict[str, tuple[str, ...] | None] = {
    "all": None,
    "core": (*CORE_MODELS, "lofop-ocr-n", "lofop-ocr-s"),
}


@dataclass(frozen=True)
class Row:
    """One table row; every cell is already a string."""

    model: str
    task: str
    input_shape: str
    dataset: str
    ap: str
    ap50: str
    params: str
    flops: str
    exports: str

    def cells(self) -> tuple[str, ...]:
        return (self.model, self.task, self.input_shape, self.dataset, self.ap, self.ap50,
                self.params, self.flops, self.exports)


# Published figures: (name, task, input, dataset, AP, AP50, params M, GFLOPs, exports, note).
# Sources are the footnotes in ADAPTER_NOTES; "—" where the authors publish none.
_DETR = ALL_FORMATS
_RF = ALL_FORMATS
ADAPTER_ROWS: tuple[Row, ...] = (
    Row("rtdetr-r18", "detect", "640×640", "COCO val2017", "46.5", "63.8", "20", "60", _DETR),
    Row("rtdetr-r34", "detect", "640×640", "COCO val2017", "48.9", "66.8", "31", "92", _DETR),
    Row("rtdetr-l (r50)", "detect", "640×640", "COCO val2017", "53.1", "71.3", "42", "136",
        _DETR),
    Row("rtdetr-x (r101)", "detect", "640×640", "COCO val2017", "54.3", "72.7", "76", "259",
        _DETR),
    Row("rtdetr-v2-s", "detect", "640×640", "COCO val2017", "48.1", "65.1", "20", "60", _DETR),
    Row("rtdetr-v2-m", "detect", "640×640", "COCO val2017", "49.9", "67.5", "31", "92", _DETR),
    Row("rtdetr-v2-l", "detect", "640×640", "COCO val2017", "53.4", "71.6", "42", "136", _DETR),
    Row("rtdetr-v2-x", "detect", "640×640", "COCO val2017", "54.3", "72.8", "76", "259", _DETR),
    Row("rfdetr-nano", "detect", "384×384", "COCO val2017", "48.4", "67.6", "30.5", "—", _RF),
    Row("rfdetr-small", "detect", "512×512", "COCO val2017", "53.0", "72.1", "32.1", "—", _RF),
    Row("rfdetr-medium", "detect", "576×576", "COCO val2017", "54.7", "73.6", "33.7", "—", _RF),
    Row("rfdetr-large", "detect", "704×704", "COCO val2017", "56.5", "75.1", "33.9", "—", _RF),
    Row("rfdetr-seg-nano", "segment", "312×312", "COCO val2017", "40.3", "63.0", "33.6", "—",
        _RF),
    Row("rfdetr-seg-small", "segment", "384×384", "COCO val2017", "43.1", "66.2", "33.7", "—",
        _RF),
    Row("rfdetr-seg-medium", "segment", "432×432", "COCO val2017", "45.3", "68.4", "35.7", "—",
        _RF),
    Row("rfdetr-seg-large", "segment", "504×504", "COCO val2017", "47.1", "70.5", "36.2", "—",
        _RF),
    Row("rfdetr-seg-xlarge", "segment", "624×624", "COCO val2017", "48.8", "72.2", "38.1", "—",
        _RF),
    Row("rfdetr-seg-2xlarge", "segment", "768×768", "COCO val2017", "49.9", "73.1", "38.6",
        "—", _RF),
    Row("dfine-n", "detect", "640×640", "COCO val2017", "42.8", "60.3", "4", "7", _DETR),
    Row("dfine-s", "detect", "640×640", "COCO val2017", "48.5", "65.6", "10", "25", _DETR),
    Row("dfine-m", "detect", "640×640", "COCO val2017", "52.3", "69.8", "19", "57", _DETR),
    Row("dfine-l", "detect", "640×640", "COCO val2017", "54.0", "71.6", "31", "91", _DETR),
    Row("dfine-x", "detect", "640×640", "COCO val2017", "55.8", "73.7", "62", "202", _DETR),
    Row("deim-n (DEIMv2)", "detect", "640×640", "COCO val2017", "43.0", "—", "3.6", "6.8",
        _DETR),
    Row("grounding-dino-tiny", "open-vocab", "800 short side", "zero-shot, see note", "—",
        "—", "—", "—", "— (PyTorch)"),
    Row("grounding-dino-base", "open-vocab", "800 short side", "zero-shot, see note", "—",
        "—", "—", "—", "— (PyTorch)"),
    Row("rapidocr (PP-OCRv3) / ppocr-v4", "ocr", "736 short side + 48×320 lines", "see note",
        "—", "—", "—",
        "—", "onnx, openvino"),
    Row("doctr-mobile", "ocr", "1024×1024 + 32×128 lines", "see note", "—", "—", "—", "—",
        "onnx, openvino"),
    Row("doctr-resnet50", "ocr", "1024×1024 + 32×128 lines", "see note", "—", "—", "—", "—",
        "onnx, openvino"),
    Row("trocr-small", "ocr (lines)", "384×384 line", "SROIE (F1 95.86)", "—", "—", "62",
        "—", "— (PyTorch)"),
    Row("trocr-base", "ocr (lines)", "384×384 line", "SROIE (F1 96.34)", "—", "—", "334",
        "—", "— (PyTorch)"),
)

ADAPTER_NOTES = """\
Published figures, quoted from the authors (not re-measured by LOFOP):

- **RT-DETR / RT-DETRv2** (Apache-2.0): the RT-DETR paper (Zhao et al., CVPR 2024) and the
  RT-DETRv2 report, `lyuwenyu/RT-DETR`; checkpoints `PekingU/rtdetr_*` in `transformers`.
- **RF-DETR** (Apache-2.0 sizes only): the tables in the `rfdetr` package README
  (`roboflow/rf-detr`); FLOPs are not published there. The rfdetr[plus] sizes stay blocked.
- **D-FINE** (Apache-2.0): `Peterande/D-FINE` (COCO-only training);
  checkpoints `ustc-community/dfine-*-coco`.
- **DEIMv2** (Apache-2.0): `Intellindust-AI-Lab/DEIMv2`, HGNetv2 N size. The DINOv3-based
  sizes (S/M/L/X) are refused by the licence guardrail.
- **Grounding DINO** (Apache-2.0): open-vocabulary detection from text prompts,
  `IDEA-Research/GroundingDINO` (Liu et al., ECCV 2024); checkpoints
  `IDEA-Research/grounding-dino-tiny` / `-base` in `transformers`. Zero-shot results depend on
  the prompts; see the authors' tables.
- **PP-OCR** (Apache-2.0, PaddleOCR via RapidOCR) and **docTR** (Apache-2.0, Mindee) report
  text-detection / recognition benchmarks rather than COCO AP; see `PaddlePaddle/PaddleOCR`
  and `mindee/doctr`. **TrOCR** (MIT, Microsoft `unilm`): SROIE task-2 F1 from the TrOCR
  paper (Li et al., AAAI 2023); parameter counts as published.
- YOLOv9 is not offered: no MIT-licensed YOLOv9 package with verifiable provenance exists,
  and the original YOLOv9 code and weights are GPL-3.0."""

NATIVE_NOTE = """\
Native rows: parameters and FLOPs measured by `scripts/generate_zoo_table.py` (FLOPs = 2 x
MACs of convolution and linear layers for one image at the listed input, via
`lofop.utils.benchmark.count_flops`; OCR rows include one text line at the recognizer's widest
input). Parameters and FLOPs are what inference runs: `lofop-n/s/m/ex` and `lofop-mb-n/s` are
NMS-free (consistent dual assignment) and deploy their one-to-one head branch only, so the
one-to-many branch they also train with is counted in neither. `lf-backv3-t/s` are Built with
DINOv3 (Meta's DINOv3 License, not Apache-2.0; measured without downloading the weights). AP is
`pending` until COCO
pretraining completes and the weights are published."""

CORE_NOTE = """\
Native rows: the Phase 1 core edge models (`lofop-n`, `lofop-s`, `lofop-seg`, `lf-detr-n`)
and native OCR. Parameters and FLOPs measured by `scripts/generate_zoo_table.py` (FLOPs = 2 x
MACs of convolution and linear layers for one image at the listed input, via
`lofop.utils.benchmark.count_flops`; OCR rows include one text line at the recognizer's widest
input). Parameters and FLOPs are what inference runs: `lofop-n` and `lofop-s` are NMS-free
(consistent dual assignment) and deploy their one-to-one head branch only, so the one-to-many
branch they also train with is counted in neither. Every other LOFOP variant still loads by
name and is listed in the [SDK Book](SDK_BOOK.md#the-model-zoo). AP is `pending` until COCO
pretraining completes and the weights are published."""


def _fmt(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def measure_native(name: str, task: str) -> Row:
    """Instantiate ``name`` and measure its parameters and FLOPs."""
    import torch

    from lofop import LOFOP
    from lofop.models.lf_backv3 import skip_pretrained
    from lofop.utils.benchmark import count_flops

    with skip_pretrained():  # counting needs the architecture, not Meta's weights
        model = LOFOP(name, device="cpu")
    if task == "ocr":
        network = model.network.eval()
        size, height = network.image_size, network.line_height
        width = network.max_line_width
        flops = count_flops(network, size, forward=network.forward)
        flops += count_flops(network.recognizer, (height, width))
        params = sum(p.numel() for p in network.parameters())
        shape = f"{size}×{size} + {height}×{width} lines"
        dataset = "pending"
    else:
        network = model.model.eval()
        size = int(model.image_size)
        with torch.inference_mode():
            flops = count_flops(network, size, forward=network.predict)
        # What inference runs: an NMS-free detector's training-only branch is left out.
        used = getattr(network, "inference_parameters", network.parameters)()
        params = sum(p.numel() for p in used)
        shape = f"{size}×{size}"
        dataset = "COCO val2017" + (" (keypoints)" if task == "pose" else "")
    return Row(f"**{name}**", task, shape, dataset, "pending", "pending",
               _fmt(params / 1e6), _fmt(flops / 1e9, 1), ALL_FORMATS)


def render(rows: list[Row], *, notes: bool = True, adapters: bool = True,
           note: str = NATIVE_NOTE) -> str:
    """The Markdown table (and its notes)."""
    lines = ["| " + " | ".join(HEADER) + " |", "|" + "|".join("---" for _ in HEADER) + "|"]
    lines += ["| " + " | ".join(row.cells()) + " |" for row in rows]
    text = "\n".join(lines)
    if notes:
        text += "\n\n" + note
        if adapters:
            text += "\n\n" + ADAPTER_NOTES
    return text + "\n"


def measure(models: list[str] | None = None) -> dict[str, Row]:
    """Measured native rows (all, or ``models``), keyed by model name."""
    chosen = [(n, t) for n, t in NATIVE_ROWS if not models or n in models]
    unknown = sorted(set(models or ()) - {n for n, _ in NATIVE_ROWS})
    if unknown:
        raise SystemExit(f"unknown native model(s): {', '.join(unknown)}")
    return {name: measure_native(name, task) for name, task in chosen}


def render_lineup(measured: dict[str, Row], lineup: str = "all", *, adapters: bool = True,
                  notes: bool = True) -> str:
    """The table for ``lineup`` (a :data:`LINEUPS` key) from already measured rows."""
    if lineup not in LINEUPS:
        raise ValueError(f"unknown lineup {lineup!r}; known: {', '.join(LINEUPS)}")
    names = LINEUPS[lineup]
    rows = [row for name, row in measured.items() if names is None or name in names]
    if adapters:
        rows += list(ADAPTER_ROWS)
    note = NATIVE_NOTE if names is None else CORE_NOTE
    return render(rows, notes=notes, adapters=adapters, note=note)


def build(models: list[str] | None = None, *, adapters: bool = True,
          notes: bool = True, lineup: str = "all") -> str:
    """Measure the native rows (all, or ``models``) and render the table."""
    return render_lineup(measure(models), lineup, adapters=adapters, notes=notes)


def _start_marker(text: str) -> tuple[str, str]:
    """``(marker, lineup)`` of the zoo-table start marker in ``text``."""
    if START_PREFIX not in text:
        raise ValueError(f"missing {START} / {END} markers")
    marker = text[text.index(START_PREFIX):]
    marker = marker[: marker.index("-->") + 3]
    if marker == START:
        return marker, "all"
    lineup = marker[len(START_PREFIX):-3].strip().lstrip(":").strip()
    if lineup not in LINEUPS:
        raise ValueError(f"unknown lineup {lineup!r} in {marker}; known: {', '.join(LINEUPS)}")
    return marker, lineup


def lineup_of(text: str) -> str:
    """The lineup ``text``'s start marker names (``"all"`` for the plain marker)."""
    return _start_marker(text)[1]


def embed(text: str, table: str) -> str:
    """``text`` with the block between the zoo-table markers replaced by ``table``."""
    if START_PREFIX not in text or END not in text:
        raise ValueError(f"missing {START} / {END} markers")
    marker, _ = _start_marker(text)
    head, rest = text.split(marker, 1)
    _, tail = rest.split(END, 1)
    return f"{head}{marker}\n{table}{END}{tail}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="*", help="native variants to measure (default all)")
    parser.add_argument("--no-adapters", action="store_true", help="native rows only")
    parser.add_argument("--no-notes", action="store_true", help="table without footnotes")
    parser.add_argument("--write", nargs="*", type=Path, default=[],
                        help="files whose zoo-table block is replaced")
    parser.add_argument("--check", action="store_true",
                        help="fail when a --write file is out of date (writes nothing)")
    parser.add_argument("--lineup", choices=sorted(LINEUPS), default="all",
                        help="native rows to print (a --write file's marker picks its own)")
    args = parser.parse_args(argv)
    measured = measure(args.models)

    def table_for(lineup: str) -> str:
        return render_lineup(measured, lineup, adapters=not args.no_adapters,
                             notes=not args.no_notes)

    if not args.write:
        sys.stdout.write(table_for(args.lineup))
        return 0
    stale = []
    for path in args.write:
        path = path if path.is_absolute() else ROOT / path
        current = path.read_text(encoding="utf-8")
        updated = embed(current, table_for(lineup_of(current)))
        if updated == current:
            continue
        if args.check:
            stale.append(str(path))
        else:
            path.write_text(updated, encoding="utf-8")
            print(f"updated {path}")
    if stale:
        print("zoo table out of date in: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
