"""Keras-style layer summaries for LOFOP models.

:func:`summarize_model` runs one dummy batch through a module with forward
hooks on its submodules, and records for each one the class, the shapes it
produced, its parameter count and whether those parameters train. The result
is a :class:`ModelSummary` whose :meth:`~ModelSummary.render` gives the ASCII
table that :meth:`lofop.Detector.summary` prints.

Parameter counts are recursive (a parent includes its children), as in the
usual nested summaries; the footer totals count each parameter once.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from lofop.core.exceptions import LofopError
from lofop.utils.benchmark import count_flops, module_device

# Shapes listed per row before the rest collapse into "... (+N more)".
_MAX_SHAPES_PER_ROW = 4


@dataclass(frozen=True)
class LayerRow:
    """One submodule of a summary.

    Attributes:
        name: Dotted path from the root model, e.g. ``"backbone.stem"``.
        type_name: The submodule's class name.
        output_shapes: One entry per output tensor, over every call the
            dummy pass made; empty when the module never ran.
        parameters: Parameters owned by the module and its children.
        trainable: How many of those have ``requires_grad`` set.
    """

    name: str
    type_name: str
    output_shapes: tuple[str, ...]
    parameters: int
    trainable: int

    @property
    def depth(self) -> int:
        """Nesting level below the root (1 = direct child)."""
        return self.name.count(".") + 1

    @property
    def status(self) -> str:
        """``yes`` / ``no`` / ``partial`` for trainability, ``-`` without parameters."""
        if self.parameters == 0:
            return "-"
        if self.trainable == self.parameters:
            return "yes"
        return "no" if self.trainable == 0 else "partial"


@dataclass(frozen=True)
class ModelSummary:
    """Structured result of :func:`summarize_model`."""

    model_name: str
    input_shape: tuple[int, ...]
    device: str
    rows: tuple[LayerRow, ...]
    total_parameters: int
    trainable_parameters: int
    flops: int

    @property
    def non_trainable_parameters(self) -> int:
        return self.total_parameters - self.trainable_parameters

    @property
    def gflops(self) -> float:
        return self.flops / 1e9

    @property
    def size_mb_fp32(self) -> float:
        """Weight storage at 4 bytes per parameter, in megabytes (1e6 bytes)."""
        return self.total_parameters * 4 / 1e6

    @property
    def size_mb_int8(self) -> float:
        """Weight storage at 1 byte per parameter (quantization scales excluded)."""
        return self.total_parameters / 1e6

    def render(self) -> str:
        """The summary as a fixed-width ASCII table with a totals footer."""
        header = ("Layer (type)", "Output Shape", "Param #", "Trainable")
        body: list[tuple[str, str, str, str]] = []
        for row in self.rows:
            label = "  " * (row.depth - 1) + f"{row.name.rsplit('.', 1)[-1]} ({row.type_name})"
            shapes = list(row.output_shapes) or ["-"]
            params = f"{row.parameters:,}" if row.parameters else "0"
            body.append((label, shapes[0], params, row.status))
            body.extend(("", shape, "", "") for shape in shapes[1:])
        widths = [
            max(len(header[col]), *(len(line[col]) for line in body)) if body else len(header[col])
            for col in range(4)
        ]
        total_width = sum(widths) + 3 * 3

        def line(cells: Sequence[str]) -> str:
            return "   ".join(
                cell.rjust(width) if col == 2 else cell.ljust(width)
                for col, (cell, width) in enumerate(zip(cells, widths))
            ).rstrip()

        shape = ", ".join(str(d) for d in self.input_shape)
        footer = [
            ("Total params:", f"{self.total_parameters:,}"),
            ("Trainable params:", f"{self.trainable_parameters:,}"),
            ("Non-trainable params:", f"{self.non_trainable_parameters:,}"),
            ("Estimated GFLOPs:", f"{self.gflops:,.2f}"),
            ("Model size (FP32):", f"{self.size_mb_fp32:,.2f} MB"),
            ("Model size (INT8):", f"{self.size_mb_int8:,.2f} MB"),
        ]
        key_width = max(len(key) for key, _ in footer)
        thick, thin = "=" * total_width, "-" * total_width
        out = [
            f'Model: "{self.model_name}"',
            f"Input: ({shape}) on {self.device}",
            thick,
            line(header),
            thick,
        ]
        out.extend(line(cells) for cells in body)
        out.append(thick)
        out.extend(f"{key.ljust(key_width)}  {value}" for key, value in footer)
        out.append(thin)
        return "\n".join(out)

    def __str__(self) -> str:
        return self.render()


def summarize_model(
    model: nn.Module,
    input_size: int | tuple[int, int] = 640,
    *,
    depth: int = 2,
    forward: Callable[[Tensor], Any] | None = None,
    device: torch.device | str | None = None,
) -> ModelSummary:
    """Run one dummy batch through ``model`` and summarize its submodules.

    Args:
        model: The module to describe. Its train/eval mode is restored.
        input_size: Square side, or ``(height, width)``, of the dummy
            ``(1, 3, H, W)`` batch.
        depth: Deepest nesting level listed (1 = direct children only).
        forward: What to run on the batch; defaults to ``model`` itself.
            Pass e.g. ``model.predict`` so task heads that the plain forward
            skips appear with their shapes and count towards the FLOPs.
        device: Where the batch is created; defaults to the model's device.

    Raises:
        LofopError: ``depth`` is below 1 or ``input_size`` is not positive.
    """
    if depth < 1:
        raise LofopError("depth must be >= 1", context={"depth": depth})
    height, width = (input_size, input_size) if isinstance(input_size, int) else input_size
    if height < 1 or width < 1:
        raise LofopError("input_size must be positive", context={"input_size": input_size})
    target = torch.device(device) if device is not None else module_device(model)
    run = forward or model

    listed = [
        (name, module) for name, module in model.named_modules()
        if name and name.count(".") < depth
    ]
    outputs: dict[str, list[str]] = {name: [] for name, _ in listed}
    hooks = []
    for name, module in listed:
        def record(_module: nn.Module, _inputs: Any, output: Any, key: str = name) -> None:
            outputs[key].extend(_shapes(output))
        hooks.append(module.register_forward_hook(record))

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            run(torch.zeros(1, 3, height, width, device=target))
    finally:
        for hook in hooks:
            hook.remove()
    try:
        flops = count_flops(model, (height, width), forward=forward, device=target)
    finally:
        model.train(was_training)

    rows = []
    for name, module in listed:
        params = list(module.parameters())
        rows.append(LayerRow(
            name=name,
            type_name=type(module).__name__,
            output_shapes=_collapse(outputs[name]),
            parameters=sum(p.numel() for p in params),
            trainable=sum(p.numel() for p in params if p.requires_grad),
        ))
    params = list(model.parameters())
    return ModelSummary(
        model_name=type(model).__name__,
        input_shape=(1, 3, height, width),
        device=str(target),
        rows=tuple(rows),
        total_parameters=sum(p.numel() for p in params),
        trainable_parameters=sum(p.numel() for p in params if p.requires_grad),
        flops=flops,
    )


def _shapes(output: Any, prefix: str = "") -> list[str]:
    """Flatten a module output (tensor, sequence, mapping) into shape strings."""
    if isinstance(output, Tensor):
        return [prefix + "(" + ", ".join(str(d) for d in output.shape) + ")"]
    if isinstance(output, Mapping):
        found: list[str] = []
        for key, value in output.items():
            found.extend(_shapes(value, f"{prefix}{key}: "))
        return found
    if isinstance(output, (list, tuple)):
        found = []
        for value in output:
            found.extend(_shapes(value, prefix))
        return found
    return []


def _collapse(shapes: list[str]) -> tuple[str, ...]:
    if len(shapes) <= _MAX_SHAPES_PER_ROW:
        return tuple(shapes)
    kept = shapes[:_MAX_SHAPES_PER_ROW - 1]
    return (*kept, f"... (+{len(shapes) - len(kept)} more)")
