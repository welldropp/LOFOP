"""Keras-style layer summaries for LOFOP models.

:func:`summarize_model` runs one dummy batch through a module with forward
hooks on its submodules, and records for each one the class, the shapes it
produced, its parameter count and whether those parameters train. The result
is a :class:`ModelSummary`; its :meth:`~ModelSummary.render` draws the table
:meth:`lofop.Detector.summary` prints, in the layout of Keras 3's
``model.summary()``: box-drawn ``Layer (type)`` / ``Output Shape`` /
``Param #`` columns, shapes in ``(None, C, H, W)`` batch notation, and a
footer with parameter totals and their memory, compute and edge size.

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
from lofop.core.table import format_bytes, render_summary_table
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
    """Structured result of :func:`summarize_model`.

    Attributes:
        model_name: The name in the title (a variant name such as
            ``"lofop-n"``, else the class name).
        input_shape: Shape of the dummy batch, ``(1, 3, H, W)``.
        device: Where the dummy pass ran.
        rows: One :class:`LayerRow` per listed submodule.
        total_parameters / trainable_parameters: Each parameter counted once.
        flops: Estimated FLOPs of the dummy pass.
        task: ``detect`` / ``segment`` / ``pose``; ``None`` leaves it out of
            the title.
        fused: Whether batch-norms and re-parameterizable branches are
            merged; ``None`` leaves it out of the title.
        parameter_bytes / trainable_bytes: Storage of those parameters at
            their current dtype (``None``: 4 bytes each).
    """

    model_name: str
    input_shape: tuple[int, ...]
    device: str
    rows: tuple[LayerRow, ...]
    total_parameters: int
    trainable_parameters: int
    flops: int
    task: str | None = None
    fused: bool | None = None
    parameter_bytes: int | None = None
    trainable_bytes: int | None = None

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

    @property
    def size_mb_fp16(self) -> float:
        """Weight storage at 2 bytes per parameter, in megabytes (1e6 bytes)."""
        return self.total_parameters * 2 / 1e6

    def title(self) -> str:
        """``Model: "lofop-n" (detect, input: (1, 3, 640, 640), device: cpu, fused: no)``."""
        details = [self.task] if self.task else []
        details.append("input: (" + ", ".join(str(d) for d in self.input_shape) + ")")
        details.append(f"device: {self.device}")
        if self.fused is not None:
            details.append(f"fused: {'yes' if self.fused else 'no'}")
        return f'Model: "{self.model_name}" ({", ".join(details)})'

    def footer(self) -> list[str]:
        """The totals lines under the table, Keras 3 style."""
        total_bytes = (self.parameter_bytes if self.parameter_bytes is not None
                       else self.total_parameters * 4)
        trainable_bytes = (self.trainable_bytes if self.trainable_bytes is not None
                           else self.trainable_parameters * 4)
        frozen_bytes = total_bytes - trainable_bytes
        return [
            f"Total params: {self.total_parameters:,} ({format_bytes(total_bytes)})",
            f"Trainable params: {self.trainable_parameters:,} "
            f"({format_bytes(trainable_bytes)})",
            f"Non-trainable params: {self.non_trainable_parameters:,} "
            f"({format_bytes(frozen_bytes)})",
            f"Compute: {self.gflops:,.2f} GFLOPs | Edge Size: "
            f"{format_bytes(self.total_parameters * 2)} (FP16) / "
            f"{format_bytes(self.total_parameters)} (INT8)",
        ]

    def render(self, *, ascii: bool = False, show_trainable: bool = False) -> str:
        """The summary as a Keras-3-style table.

        Args:
            ascii: Draw borders with ``=`` and ``-`` instead of Unicode box
                characters (for terminals and logs without them).
            show_trainable: Add Keras's ``Trainable`` column: ``Y``, ``N``,
                ``partial``, or ``-`` for a layer without parameters.
        """
        columns: list[tuple[str, int]] = [("Layer (type)", 31), ("Output Shape", 22),
                                          ("Param #", 13)]
        if show_trainable:
            columns.append(("Trainable", 9))
        marks = {"yes": "Y", "no": "N", "partial": "partial", "-": "-"}
        body = []
        for row in self.rows:
            label = "  " * (row.depth - 1) + f"{row.name.rsplit('.', 1)[-1]} ({row.type_name})"
            cells: list[Any] = [label, _shape_cell(row.output_shapes), f"{row.parameters:,}"]
            if show_trainable:
                cells.append(marks[row.status])
            body.append(cells)
        return render_summary_table(self.title(), body, self.footer(), columns=columns,
                                    ascii=ascii)

    def __str__(self) -> str:
        return self.render()


def summarize_model(
    model: nn.Module,
    input_size: int | tuple[int, int] = 640,
    *,
    depth: int = 2,
    forward: Callable[[Tensor], Any] | None = None,
    device: torch.device | str | None = None,
    name: str | None = None,
    task: str | None = None,
    fused: bool | None = None,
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
        name: Name for the title; defaults to the model's class name.
        task: Task for the title (``detect``, ``segment``, ``pose``).
        fused: Fused state for the title; ``None`` leaves it out.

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
    title = name or type(model).__name__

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
        model_name=title,
        input_shape=(1, 3, height, width),
        device=str(target),
        rows=tuple(rows),
        total_parameters=sum(p.numel() for p in params),
        trainable_parameters=sum(p.numel() for p in params if p.requires_grad),
        flops=flops,
        task=task,
        fused=fused,
        parameter_bytes=sum(p.numel() * p.element_size() for p in params),
        trainable_bytes=sum(p.numel() * p.element_size() for p in params if p.requires_grad),
    )


def _shape_cell(shapes: Sequence[str]) -> list[str]:
    """One shape as is; several as a Keras-style list, one shape per line."""
    if not shapes:
        return ["-"]
    if len(shapes) == 1:
        return [shapes[0]]
    last = len(shapes) - 1
    return [("[" if i == 0 else " ") + shape + ("]" if i == last else ",")
            for i, shape in enumerate(shapes)]


def _shapes(output: Any, prefix: str = "") -> list[str]:
    """Flatten a module output (tensor, sequence, mapping) into shape strings.

    The leading dimension of a batched tensor (two or more dimensions, the
    dummy batch of one) prints as ``None``, as Keras writes the batch axis.
    """
    if isinstance(output, Tensor):
        dims = [str(d) for d in output.shape]
        if output.dim() >= 2 and output.shape[0] == 1:
            dims[0] = "None"
        inner = ", ".join(dims) + ("," if len(dims) == 1 else "")
        return [prefix + "(" + inner + ")"]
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
