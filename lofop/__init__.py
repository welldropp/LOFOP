"""LOFOP: a modular, enterprise-grade computer vision framework.

``from lofop import LOFOP`` opens any model -- a native LOFOP variant
(``"lofop-n"``, ``"lofop-seg"``, ``"lofop-pos"``...), an Apache-2.0 RT-DETR
or RF-DETR (``"rtdetr-l"``, ``"rfdetr-small"``), a ``.pt`` checkpoint or an
exported ``.onnx`` file -- behind one interface; ``lofop.list_models()``
names them all. Every heavy library loads lazily: ``import lofop`` and
``LOFOP("model.onnx")`` never import torch or transformers.

Public entry point. Import surface is intentionally small; subsystems live in
their own packages (``lofop.core``, ``lofop.registries``, and -- as the
framework grows -- ``lofop.data``, ``lofop.models``, ``lofop.training``, ...).
"""

from lofop.core import Config, LofopError, configure_logging, get_logger
from lofop.registries import EVENTS, HUB, PLUGINS
from lofop.version import __version__

__all__ = [
    "__version__",
    "Config",
    "LofopError",
    "configure_logging",
    "get_logger",
    "HUB",
    "EVENTS",
    "PLUGINS",
    "Detector",
    "LOFOP",
    "Results",
    "list_models",
]


def __getattr__(name: str):
    # Lazy so `import lofop` stays torch-free. LOFOP and Results are torch-free
    # themselves (LOFOP imports the PyTorch SDK only for a PyTorch model);
    # Detector is the PyTorch SDK and needs lofop[models].
    if name == "LOFOP":
        from lofop.api import LOFOP

        return LOFOP
    if name == "Results":
        from lofop.deploy.postprocess import Results

        return Results
    if name == "list_models":
        from lofop.zoo import list_models

        return list_models
    if name == "Detector":
        from lofop.sdk import Detector

        return Detector
    raise AttributeError(f"module 'lofop' has no attribute {name!r}")
