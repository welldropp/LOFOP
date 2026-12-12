"""LOFOP ops: performance-critical primitives with native acceleration.

Three tiers, auto-selected fastest-first (``cuda`` > ``native`` C++ >
``python``): every op has a pure Python reference implementation; compiling
``lofop/csrc`` (``build_native()``) adds a drop-in C++ fast path producing
identical results; and ``build_native(cuda=True)`` adds CUDA kernels for the
parallel ops on NVIDIA GPUs. :func:`backend` reports the active tier.
"""

from lofop.ops.boxes import (
    batched_nms,
    class_offset_boxes,
    decode_dense,
    iou_matrix,
    nms,
    soft_nms,
)
from lofop.ops.native import backend, build_native, find_library, load_native, load_native_cuda
from lofop.ops.preprocess import (
    DEFAULT_PAD_VALUE,
    LetterboxMeta,
    letterbox,
    letterbox_geometry,
    nonempty_boxes,
    unletterbox_boxes,
)

__all__ = [
    "iou_matrix", "nms", "batched_nms", "class_offset_boxes", "soft_nms", "decode_dense",
    "letterbox", "letterbox_geometry", "unletterbox_boxes", "nonempty_boxes",
    "LetterboxMeta", "DEFAULT_PAD_VALUE",
    "backend", "build_native", "find_library", "load_native", "load_native_cuda",
]
