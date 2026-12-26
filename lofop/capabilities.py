"""What each model family can do in LOFOP: one table, used by the docs and the errors.

:data:`FAMILIES` is the single source. The README and the SDK Book print it
(``python scripts/generate_capability_table.py --write``), the tests run every
claim in it (``tests/models/test_capabilities.py`` and
``tests/models/test_pipelines.py``), and :func:`check_training` turns its gaps
into errors that name an alternative. Torch-free.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from lofop.core.exceptions import LofopError

__all__ = ["COLUMNS", "FAMILIES", "Family", "capability_table", "check_training", "family_of"]

_ALL_FORMATS = ("onnx", "openvino", "litert", "torch_export", "torchscript")
_ONNX_ONLY = ("onnx", "openvino")

#: Column title -> :class:`Family` field, in table order.
COLUMNS = {
    "Train": "train", "Evaluate": "evaluate", "Predict": "predict", "Track": "track",
    "Export formats": "export", "Run tracking": "run_tracking", "Resume": "resume",
    "Multi-GPU": "multi_gpu", "`lofop.runtime`": "runtime", "C++ SDK": "cpp",
}


@dataclass(frozen=True)
class Family:
    """One model family. ``notes`` explain single cells, by field name."""

    name: str
    #: The names the family's models start with.
    prefixes: tuple[str, ...]
    train: bool
    evaluate: bool
    predict: bool
    track: bool
    export: tuple[str, ...]
    run_tracking: bool
    resume: bool
    multi_gpu: bool
    runtime: bool
    cpp: bool
    notes: Mapping[str, str] = field(default_factory=dict)


_BOXES_ONLY = "From a segmentation or pose model the C++ SDK reads the boxes only."
_TORCHRUN = "`torchrun --nproc_per_node=<GPUs> train.py`."
_STRETCHED = ("The C++ SDK refuses the file with a clear error: these models stretch the image, "
              "which it does not do. Use `LOFOP(\"model.onnx\")` in Python.")
_TORCHSCRIPT = ("`torchscript` needs PyTorch 2.15 or older; 2.16 removed it. `torch_export` "
                "takes its place; for D-FINE it fails on PyTorch 2.10 and is tested from 2.14 on.")
_OCR_CPP = "Run OCR exports with `LOFOP(\"model.onnx\")` in Python."

FAMILIES: tuple[Family, ...] = (
    Family("LOFOP", ("lofop-",), train=True, evaluate=True, predict=True, track=True,
           export=_ALL_FORMATS, run_tracking=True, resume=True, multi_gpu=True, runtime=True,
           cpp=True, notes={"export": _TORCHSCRIPT, "multi_gpu": _TORCHRUN, "cpp": _BOXES_ONLY}),
    Family("LF-DETR", ("lf-detr", "lfdetr", "lofop-q-", "lofop-mbq-"), train=True, evaluate=True,
           predict=True, track=True, export=_ALL_FORMATS, run_tracking=True, resume=True,
           multi_gpu=True, runtime=True, cpp=True,
           notes={"export": _TORCHSCRIPT, "multi_gpu": _TORCHRUN, "cpp": _BOXES_ONLY}),
    Family("RT-DETR", ("rtdetr-",), train=True, evaluate=True, predict=True, track=True,
           export=_ALL_FORMATS, run_tracking=True, resume=False, multi_gpu=False, runtime=True,
           cpp=False, notes={"export": _TORCHSCRIPT, "cpp": _STRETCHED}),
    Family("D-FINE", ("dfine-",), train=True, evaluate=True, predict=True, track=True,
           export=_ALL_FORMATS, run_tracking=True, resume=False, multi_gpu=False, runtime=True,
           cpp=False, notes={"export": _TORCHSCRIPT, "cpp": _STRETCHED}),
    Family("RF-DETR", ("rfdetr-",), train=True, evaluate=True, predict=True, track=True,
           export=_ALL_FORMATS, run_tracking=True, resume=True, multi_gpu=True, runtime=True,
           cpp=False, notes={
               "export": _TORCHSCRIPT,
               "train": 'Needs `pip install "lofop[detr-train]"`.',
               "run_tracking": "With rfdetr 1.6 or newer.",
               "resume": '`train(..., resume="<output_dir>/last.ckpt")`.',
               "multi_gpu": 'rfdetr\'s own options: `train(..., devices=2, strategy="ddp")`. '
                            "Tested with two CPU processes, not on GPUs.",
               "cpp": _STRETCHED}),
    Family("Grounding DINO", ("grounding-dino-",), train=False, evaluate=True, predict=True,
           track=True, export=(), run_tracking=False, resume=False, multi_gpu=False,
           runtime=False, cpp=False, notes={
               "predict": "Name what to find: `predict(..., text_prompts=[...])`. `evaluate()` "
                          "uses the dataset's class names."}),
    Family("LOFOP-OCR", ("lofop-ocr-",), train=True, evaluate=True, predict=True, track=False,
           export=_ALL_FORMATS, run_tracking=True, resume=False, multi_gpu=False, runtime=True,
           cpp=False, notes={"export": _TORCHSCRIPT, "cpp": _OCR_CPP}),
    Family("PP-OCR", ("rapidocr", "ppocr-"), train=False, evaluate=True, predict=True,
           track=False, export=_ONNX_ONLY, run_tracking=False, resume=False, multi_gpu=False,
           runtime=True, cpp=False, notes={"cpp": _OCR_CPP}),
    Family("docTR", ("doctr-",), train=False, evaluate=True, predict=True, track=False,
           export=_ONNX_ONLY, run_tracking=False, resume=False, multi_gpu=False, runtime=True,
           cpp=False, notes={"cpp": _OCR_CPP}),
    Family("TrOCR", ("trocr-",), train=True, evaluate=True, predict=True, track=False, export=(),
           run_tracking=True, resume=False, multi_gpu=False, runtime=False, cpp=False,
           notes={"predict": "Reads one text line per image; it does not look for lines."}),
)


def family_of(name: str) -> Family:
    """The family a model name belongs to, such as ``"dfine-n"``."""
    lowered = name.lower()
    matches = [(prefix, family) for family in FAMILIES for prefix in family.prefixes
               if lowered.startswith(prefix)]
    if not matches:
        raise LofopError("No model family has this name", context={"name": name})
    return max(matches, key=lambda match: len(match[0]))[1]


def capability_table() -> str:
    """The table as Markdown, with its notes numbered below."""
    lines = ["| Models | " + " | ".join(COLUMNS) + " |",
             "|---|" + ":-:|" * len(COLUMNS)]
    notes: list[str] = []
    for family in FAMILIES:
        cells = []
        for column in COLUMNS.values():
            value = getattr(family, column)
            if isinstance(value, tuple):
                cell = ", ".join(value) or "—"
            else:
                cell = "✓" if value else "—"
            note = family.notes.get(column)
            if note:
                if note not in notes:
                    notes.append(note)
                cell += f" [{notes.index(note) + 1}]"
            cells.append(cell)
        names = ", ".join(f"`{prefix}{'*' if prefix[-1] == '-' else ''}`"
                          for prefix in family.prefixes if prefix != "lfdetr")
        lines.append(f"| **{family.name}** ({names}) | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\n" + "\n".join(
        f"[{number}] {note}<br>" for number, note in enumerate(notes, 1)) + "\n"


def check_training(family: str, options: Mapping[str, Any], device: Any = None) -> None:
    """Refuse a training option the family does not have, naming what to do instead.

    Args:
        family: A :attr:`Family.name`.
        options: The keywords ``train()`` got; ``resume`` and ``devices`` are
            looked at.
        device: ``train(device=...)``; several devices are a multi-GPU run.

    Raises:
        LofopError: For ``resume`` or several GPUs where the family has none.
    """
    [found] = [entry for entry in FAMILIES if entry.name == family]
    if options.get("resume") and not found.resume:
        last = ("LOFOP('<output_dir>/last.pt')" if family == "LOFOP-OCR"
                else "LOFOP('<model name>', weights='<output_dir>/last')")
        raise LofopError(
            f"{family} training cannot resume a run. Start a new one from its last weights "
            f"instead: {last}.train(...); the learning-rate schedule and the optimizer start "
            f"over. {_having('resume')} models can resume")
    several = (isinstance(device, (list, tuple)) and len(device) > 1) or (
        isinstance(device, str) and "," in device)
    wanted = options.get("devices") not in (None, 1, "1")
    if family == "RF-DETR":
        if several:
            raise LofopError("RF-DETR trains on several GPUs with devices= and strategy=, not "
                             "device=: train(..., devices=2, strategy='ddp')",
                             context={"device": device})
    elif found.multi_gpu:
        if several or wanted:
            raise LofopError(
                "Native LOFOP models train on several GPUs under torchrun, which starts one "
                "process for each: torchrun --nproc_per_node=<GPUs> train.py, without devices=",
                context={"device": device, "devices": options.get("devices")})
    elif several or wanted or int(os.environ.get("WORLD_SIZE") or 1) > 1:
        raise LofopError(
            f"{family} trains on one GPU. Start it with plain python and device='cuda:0' (under "
            "torchrun every process would train a model of its own). "
            f"{_having('multi_gpu')} models train on several GPUs",
            context={"device": device, "devices": options.get("devices"),
                     "world_size": os.environ.get("WORLD_SIZE")})


def _having(column: str) -> str:
    names = [family.name for family in FAMILIES if getattr(family, column)]
    return ", ".join(names[:-1]) + " and " + names[-1]
