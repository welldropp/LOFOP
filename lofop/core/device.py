"""One place that turns ``device=`` into a torch device, with clear errors."""

from __future__ import annotations

from typing import Any

from lofop.core.exceptions import LofopError

__all__ = ["resolve_device"]


def resolve_device(device: Any = None) -> Any:
    """The ``torch.device`` for ``device``; ``None`` picks a CUDA GPU when there is one.

    Raises:
        LofopError: If the name is not a device, or that GPU is not there.
    """
    import torch

    if device is None or device == "":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        target = torch.device(device)
    except (RuntimeError, TypeError) as exc:
        raise LofopError(
            f"Unknown device {device!r}; use 'cpu', 'cuda' or 'cuda:<number>'",
        ) from exc
    if target.type == "cuda" and not torch.cuda.is_available():
        raise LofopError(
            "CUDA is not available: PyTorch was built without CUDA support or "
            "no NVIDIA GPU is visible (run `lofop doctor`)",
            context={"device": str(device), "torch": str(torch.__version__)},
        )
    return target
