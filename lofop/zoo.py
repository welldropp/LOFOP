"""The model zoo: every name ``LOFOP(...)`` accepts, resolved without torch.

Two families live behind one entry point:

* **LOFOP native** -- ``lofop-n``, ``lofop-s``, ``lofop-m``, ``lofop-ex``
  (detection), ``lofop-seg`` / ``lofop-s-seg`` / ``lofop-ex-seg``
  (segmentation), ``lofop-pos`` / ``lofop-s-pose`` / ``lofop-ex-pose``
  (pose), plus the edge (``lofop-mb-n``, ``lofop-mb-s``), NMS-free
  (``lofop-q-n``, ``lofop-q-s``, ``lofop-mbq-n``) and LOFOP 1.2 (``-v1``)
  variants. The earlier ``lofop-detect-*`` names stay valid aliases.
* **LF-DETR native** -- ``lf-detr-n`` (also ``lf-detr``), ``lf-detr-s``, ``lf-detr-ex``
  (also spelled ``lfdetr-n`` or ``LF-DETR-n``): LOFOP's own NMS-free
  transformer detectors, and their segmentation variants ``lf-detr-seg``
  (``lf-detr-n-seg``), ``lf-detr-s-seg`` and ``lf-detr-ex-seg``.
* **LF-BACKV3 native** -- ``lf-backv3-t`` (DINOv3 ConvNeXt-Tiny) and
  ``lf-backv3-s`` (DINOv3 ViT-S/16): LOFOP detectors on Meta's DINOv3
  backbones. Built with DINOv3: the weights are under the DINOv3 License,
  not Apache-2.0, and are downloaded from the Hugging Face Hub on use.
* **Apache-2.0 DETR adapters** -- RT-DETR (``rtdetr-l``, ``rtdetr-x``,
  ``rtdetr-v2-s|m|l``), D-FINE (``dfine-n|s|m|l|x``) and DEIMv2
  (``deim-n``) through ``transformers``, and RF-DETR
  (``rfdetr-nano|small|medium|large``, ``rfdetr-seg-*``) through ``rfdetr``.
* **Open-vocabulary adapter** -- Grounding DINO (``grounding-dino-tiny``,
  ``grounding-dino-base``, Apache-2.0) through ``transformers``: detects
  whatever ``predict(..., text_prompts=[...])`` names.

This module only maps names; it imports nothing heavy, so name checks --
including the licence guardrail that refuses non-Apache RF-DETR models --
run before any model library loads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lofop.core.exceptions import ModelError

__all__ = [
    "AdapterSpec", "ADAPTER_MODELS", "EXCLUDED_MODELS", "NATIVE_MODELS",
    "PERMISSIVE_LICENSES", "is_permissive_license", "adapter_spec", "list_models",
    "native_variant", "public_name", "is_adapter_name",
]

CONFIG_DIR = Path(__file__).resolve().parent / "configs" / "lofop-detect"

# Canonical public name -> config file stem in lofop/configs/lofop-detect/.
NATIVE_MODELS: dict[str, str] = {
    "lofop-n": "n", "lofop-s": "s", "lofop-m": "m", "lofop-ex": "ex",
    "lofop-seg": "n-seg", "lofop-s-seg": "s-seg", "lofop-ex-seg": "ex-seg",
    "lofop-pos": "n-pose", "lofop-s-pose": "s-pose", "lofop-ex-pose": "ex-pose",
    "lofop-mb-n": "mb-n", "lofop-mb-s": "mb-s",
    "lofop-q-n": "q-n", "lofop-q-s": "q-s", "lofop-mbq-n": "mbq-n",
    "lf-detr-n": "lf-detr-n", "lf-detr-s": "lf-detr-s", "lf-detr-ex": "lf-detr-ex",
    "lf-detr-seg": "lf-detr-n-seg", "lf-detr-s-seg": "lf-detr-s-seg",
    "lf-detr-ex-seg": "lf-detr-ex-seg",
    "lofop-n-v1": "n-v1", "lofop-s-v1": "s-v1", "lofop-ex-v1": "ex-v1",
    "lofop-mb-n-v1": "mb-n-v1", "lofop-mb-s-v1": "mb-s-v1",
    "lofop-n-seg-v1": "n-seg-v1", "lofop-s-seg-v1": "s-seg-v1",
    "lofop-ex-seg-v1": "ex-seg-v1", "lofop-n-pose-v1": "n-pose-v1",
    "lofop-s-pose-v1": "s-pose-v1", "lofop-ex-pose-v1": "ex-pose-v1",
    "lf-backv3-t": "lf-backv3-t", "lf-backv3-s": "lf-backv3-s",
    # v2.1 opt-in variants of the Phase 1 core models (fusable batch-norm
    # heads, NMS-free segmentation, lighter LF-DETR decoding).
    "lofop-n-v21": "n-v21", "lofop-s-v21": "s-v21", "lofop-seg-v21": "n-seg-v21",
    "lf-detr-n-v21": "lf-detr-n-v21",
    "lf-detr-n-q100": "lf-detr-n-q100", "lf-detr-n-q150": "lf-detr-n-q150",
}

# Short forms that are not simply a canonical name minus "lofop-".
_SHORT_ALIASES = {
    "seg": "n-seg", "pos": "n-pose", "pose": "n-pose",
    "n-pos": "n-pose", "s-pos": "s-pose", "ex-pos": "ex-pose",
    "lf-detr": "lf-detr-n", "lfdetr": "lf-detr-n",
    "lfdetr-n": "lf-detr-n", "lfdetr-s": "lf-detr-s", "lfdetr-ex": "lf-detr-ex",
    "lfdetr-seg": "lf-detr-n-seg", "lfdetr-n-seg": "lf-detr-n-seg",
    "lfdetr-s-seg": "lf-detr-s-seg", "lfdetr-ex-seg": "lf-detr-ex-seg",
    "lfbackv3-t": "lf-backv3-t", "lfbackv3-s": "lf-backv3-s",
    "lf-backv3-tiny": "lf-backv3-t", "lf-backv3-small": "lf-backv3-s",
}

_CHECKPOINT_SUFFIXES = (".pt", ".pth")
_MODEL_FILE_SUFFIXES = _CHECKPOINT_SUFFIXES + (".onnx",)


@dataclass(frozen=True)
class AdapterSpec:
    """One third-party model LOFOP can drive.

    Attributes:
        name: The name ``LOFOP(...)`` takes.
        family: ``"rtdetr"``, ``"dfine"``, ``"deim"``, ``"grounding-dino"``
            (transformers) or ``"rfdetr"`` (rfdetr).
        source: Hugging Face hub id (transformers families) or ``rfdetr``
            class name.
        task: ``"detect"``, ``"segment"`` or ``"open-vocab"`` (detects
            the classes named by text prompts).
        license: Licence of the code and weights.
    """

    name: str
    family: str
    source: str
    task: str = "detect"
    license: str = "Apache-2.0"


def _specs(*specs: AdapterSpec) -> dict[str, AdapterSpec]:
    return {spec.name: spec for spec in specs}


# RT-DETR names follow the paper's L/X sizes; the transformers checkpoints of
# comparable size and accuracy are the ResNet-50 / ResNet-101 releases.
ADAPTER_MODELS: dict[str, AdapterSpec] = _specs(
    AdapterSpec("rtdetr-l", "rtdetr", "PekingU/rtdetr_r50vd"),
    AdapterSpec("rtdetr-x", "rtdetr", "PekingU/rtdetr_r101vd"),
    AdapterSpec("rtdetr-r18", "rtdetr", "PekingU/rtdetr_r18vd"),
    AdapterSpec("rtdetr-r34", "rtdetr", "PekingU/rtdetr_r34vd"),
    AdapterSpec("rtdetr-r50", "rtdetr", "PekingU/rtdetr_r50vd"),
    AdapterSpec("rtdetr-r101", "rtdetr", "PekingU/rtdetr_r101vd"),
    AdapterSpec("rtdetr-v2-s", "rtdetr", "PekingU/rtdetr_v2_r18vd"),
    AdapterSpec("rtdetr-v2-m", "rtdetr", "PekingU/rtdetr_v2_r34vd"),
    AdapterSpec("rtdetr-v2-l", "rtdetr", "PekingU/rtdetr_v2_r50vd"),
    AdapterSpec("rtdetr-v2-x", "rtdetr", "PekingU/rtdetr_v2_r101vd"),
    AdapterSpec("rfdetr-nano", "rfdetr", "RFDETRNano"),
    AdapterSpec("rfdetr-small", "rfdetr", "RFDETRSmall"),
    AdapterSpec("rfdetr-medium", "rfdetr", "RFDETRMedium"),
    AdapterSpec("rfdetr-large", "rfdetr", "RFDETRLarge"),
    AdapterSpec("rfdetr-seg-nano", "rfdetr", "RFDETRSegNano", task="segment"),
    AdapterSpec("rfdetr-seg-small", "rfdetr", "RFDETRSegSmall", task="segment"),
    AdapterSpec("rfdetr-seg-medium", "rfdetr", "RFDETRSegMedium", task="segment"),
    AdapterSpec("rfdetr-seg-large", "rfdetr", "RFDETRSegLarge", task="segment"),
    AdapterSpec("rfdetr-seg-xlarge", "rfdetr", "RFDETRSegXLarge", task="segment"),
    AdapterSpec("rfdetr-seg-2xlarge", "rfdetr", "RFDETRSeg2XLarge", task="segment"),
    AdapterSpec("dfine-n", "dfine", "ustc-community/dfine-nano-coco"),
    AdapterSpec("dfine-s", "dfine", "ustc-community/dfine-small-coco"),
    AdapterSpec("dfine-m", "dfine", "ustc-community/dfine-medium-coco"),
    AdapterSpec("dfine-l", "dfine", "ustc-community/dfine-large-coco"),
    AdapterSpec("dfine-x", "dfine", "ustc-community/dfine-xlarge-coco"),
    # DEIMv2 sizes built on the HGNetv2 backbone (Apache-2.0 code and weights).
    AdapterSpec("deim-n", "deim", "Intellindust/DEIMv2_HGNetv2_N_COCO"),
    # Open-vocabulary detection from text prompts (Apache-2.0 code and weights).
    AdapterSpec("grounding-dino-tiny", "grounding-dino", "IDEA-Research/grounding-dino-tiny",
                task="open-vocab"),
    AdapterSpec("grounding-dino-base", "grounding-dino", "IDEA-Research/grounding-dino-base",
                task="open-vocab"),
)

# Alternative spellings of adapter names.
_ADAPTER_ALIASES = {
    "dfine-nano": "dfine-n", "dfine-small": "dfine-s", "dfine-medium": "dfine-m",
    "dfine-large": "dfine-l", "dfine-xlarge": "dfine-x",
    "deimv2-n": "deim-n", "deim-v2-n": "deim-n", "deim-nano": "deim-n",
    "deimv2-nano": "deim-n",
    "rfdetr-seg-xl": "rfdetr-seg-xlarge", "rfdetr-seg-2xl": "rfdetr-seg-2xlarge",
    "grounding-dino-t": "grounding-dino-tiny", "grounding-dino-b": "grounding-dino-base",
    "groundingdino-tiny": "grounding-dino-tiny", "groundingdino-base": "grounding-dino-base",
}

# Licences LOFOP's adapters accept: permissive, commercial-use-safe licences
# whose only condition is keeping the copyright and licence notice.
PERMISSIVE_LICENSES: frozenset[str] = frozenset({"Apache-2.0", "MIT"})
_LICENSE_ALIASES = {
    "apache-2.0": "Apache-2.0", "apache 2.0": "Apache-2.0", "apache2": "Apache-2.0",
    "apache-2": "Apache-2.0", "apache license 2.0": "Apache-2.0",
    "apache license, version 2.0": "Apache-2.0", "mit": "MIT", "mit license": "MIT",
}


def is_permissive_license(license: object) -> bool:
    """True when ``license`` names Apache-2.0 or MIT (SPDX id or common spelling)."""
    text = str(license).strip()
    return _LICENSE_ALIASES.get(text.lower(), text) in PERMISSIVE_LICENSES


# Models deliberately not offered, with the reason shown to the user.
_PLUS_REASON = (
    "is an rfdetr[plus] model, distributed under Roboflow's Platform Model "
    "License rather than Apache-2.0. LOFOP excludes it so that everything "
    "LOFOP(...) loads stays Apache-2.0 and safe for commercial use"
)
_DINOV3_REASON = (
    "is a DEIMv2 size built on a DINOv3-derived backbone, whose weights are "
    "covered by Meta's DINOv3 License rather than Apache-2.0. LOFOP's adapters "
    "offer only the HGNetv2-based DEIMv2 sizes (deim-n), so every third-party "
    "detector LOFOP(...) loads stays Apache-2.0; LOFOP's own DINOv3 models are "
    "the explicitly labelled LF-BACKV3 family (lf-backv3-t, lf-backv3-s)"
)
EXCLUDED_MODELS: dict[str, str] = {
    **{name: _PLUS_REASON for name in (
        "rfdetr-atto", "rfdetr-femto", "rfdetr-pico", "rfdetr-xl", "rfdetr-xlarge",
        "rfdetr-2xl", "rfdetr-2xlarge", "rfdetr-xxl", "rfdetr-xxlarge",
    )},
    **{name: _DINOV3_REASON for name in (
        "deim-s", "deim-m", "deim-l", "deim-x", "deimv2-s", "deimv2-m", "deimv2-l",
        "deimv2-x",
    )},
}
# rfdetr class names that only rfdetr_plus provides; refused if reached by
# any route (a checkpoint naming its class, a future rfdetr release).
EXCLUDED_RFDETR_CLASSES = frozenset(
    {"RFDETRAtto", "RFDETRFemto", "RFDETRPico", "RFDETRXLarge", "RFDETR2XLarge"}
)

_ADAPTER_PREFIXES = (
    "rtdetr", "rt-detr", "rfdetr", "rf-detr", "dfine", "d-fine", "deim",
    "grounding-dino", "groundingdino",
)


def _normalize(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _strip_model_suffix(name: str) -> str:
    path = Path(name)
    return path.stem if path.suffix.lower() in _MODEL_FILE_SUFFIXES else name


def native_variant(model: Any) -> str | None:
    """The config stem for a native variant name, or ``None``.

    Accepts canonical names (``lofop-n``), short forms (``n``, ``seg``,
    ``pos``), the earlier ``lofop-detect-*`` names, and any of these with a
    ``.pt``/``.onnx`` suffix (``lofop-n.pt``).
    """
    if not isinstance(model, (str, Path)):
        return None
    raw = _normalize(_strip_model_suffix(Path(str(model)).name))
    if raw in NATIVE_MODELS:
        return NATIVE_MODELS[raw]
    for prefix in ("lofop-detect-", "lofop-"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    raw = _SHORT_ALIASES.get(raw, raw)
    raw = re.sub(r"-pos(?=$|-)", "-pose", raw)
    if raw in NATIVE_MODELS.values() and (CONFIG_DIR / f"{raw}.yaml").is_file():
        return raw
    return None


def public_name(stem: str) -> str:
    """The canonical public name of a config stem: ``"n-seg"`` -> ``"lofop-seg"``."""
    for name, value in NATIVE_MODELS.items():
        if value == stem:
            return name
    return stem


def is_adapter_name(model: Any) -> bool:
    """Whether ``model`` names (or tries to name) a DETR adapter model."""
    if not isinstance(model, str) or Path(model).suffix:
        return False
    return _normalize(model).startswith(_ADAPTER_PREFIXES)


def adapter_spec(name: str) -> AdapterSpec:
    """The :class:`AdapterSpec` for an adapter name.

    Raises:
        ModelError: For a model excluded by the licence guardrail (with the
            reason), or an unknown name (listing the known ones).
    """
    key = _normalize(name).replace("rt-detr", "rtdetr").replace("rf-detr", "rfdetr")
    key = key.replace("rtdetrv2", "rtdetr-v2").replace("d-fine", "dfine")
    key = _ADAPTER_ALIASES.get(key, key)
    families = ("rfdetr", "dfine", "deim", "grounding-dino")
    family = next((f for f in families if key.startswith(f)), "rtdetr")
    if key in EXCLUDED_MODELS:
        raise ModelError(
            f"{name!r} {EXCLUDED_MODELS[key]}",
            context={f"apache_2_{family}_models": _names(family)},
        )
    if key not in ADAPTER_MODELS:
        raise ModelError(
            f"Unknown model {name!r}", context={"known": _names(family)}
        )
    return ADAPTER_MODELS[key]


def _names(family: str) -> list[str]:
    return [name for name, spec in ADAPTER_MODELS.items() if spec.family == family]


def list_models() -> dict[str, list[str]]:
    """Every model name ``LOFOP(...)`` accepts, by family."""
    native = [n for n in NATIVE_MODELS if not n.startswith(("lf-detr", "lf-backv3"))]
    return {
        "lofop": [n for n in native if "-v1" not in n],
        "lf-detr": [n for n in NATIVE_MODELS if n.startswith("lf-detr")],
        "lf-backv3": [n for n in NATIVE_MODELS if n.startswith("lf-backv3")],
        "lofop-v1": [n for n in native if "-v1" in n],
        "rtdetr": _names("rtdetr"),
        "rfdetr": _names("rfdetr"),
        "dfine": _names("dfine"),
        "deim": _names("deim"),
        "grounding-dino": _names("grounding-dino"),
        "ocr": _ocr_names(),
    }


def _ocr_names() -> list[str]:
    from lofop.ocr import OCR_MODELS

    return list(OCR_MODELS)
