"""OCR behind ``LOFOP(...)``: one interface for every text-reading model.

``LOFOP(name)`` opens any of these and returns an :class:`OCRModel`; its
:meth:`~lofop.api.LOFOP.predict` gives :class:`~lofop.deploy.postprocess.Results`
whose ``texts`` hold the recognized strings (``result.text`` joins them in
reading order)::

    from lofop import LOFOP

    ocr = LOFOP("lofop-ocr-n")                 # native, trainable
    ocr = LOFOP("rapidocr")                    # PP-OCR, torch-free
    [page] = ocr.predict("invoice.png")
    print(page.text)
    ocr.evaluate("my_text_data.yaml")          # detection mAP + word accuracy + CER
    ocr.export(format="onnx")                  # then LOFOP("lofop-ocr-n.onnx")

======================== ====================== ============== ===========
Name                     Library                Licence        Needs torch
======================== ====================== ============== ===========
``lofop-ocr-n``/``-s``   LOFOP (native)         Apache-2.0     yes
``rapidocr``/``ppocr-v3`` rapidocr-onnxruntime   Apache-2.0     no
``ppocr-v4``             PP-OCRv4 ONNX files    Apache-2.0     no
``doctr-mobile``         python-doctr           Apache-2.0     yes
``doctr-resnet50``       python-doctr           Apache-2.0     yes
``trocr-small``/``-base`` transformers           MIT            yes
======================== ====================== ============== ===========

This module, the exported-model path and the PP-OCR adapter import neither
torch nor any training library; the native model and the docTR / TrOCR
adapters live in :mod:`lofop.models.ocr`.

**Data.** OCR datasets are ordinary LOFOP datasets whose boxes carry their
transcription in ``attributes["text"]`` -- COCO annotations with a ``text``
(or COCO-Text ``utf8_string``) field load that way. Boxes may carry a
polygon (``segmentation``) for rotated text. Text ``"###"`` marks an
unreadable region: it is neither trained on nor scored.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lofop.api import LOFOP
from lofop.core.exceptions import LofopError, ModelError, missing_dependency
from lofop.core.logging import get_logger
from lofop.deploy.postprocess import Results
from lofop.runtime.ocr import (
    DetectionSettings,
    OCREngine,
    OCRPipeline,
    RecognitionSettings,
    read_onnx_metadata,
)
from lofop.version import __version__

__all__ = [
    "OCR_MODELS",
    "IGNORE_TEXT",
    "OCRModel",
    "OCROnnxModel",
    "OCRSpec",
    "RapidOCRModel",
    "is_ocr_checkpoint",
    "is_ocr_name",
    "ocr_class",
    "ocr_spec",
]

logger = get_logger(__name__)

IGNORE_TEXT = "###"


@dataclass(frozen=True)
class OCRSpec:
    """One OCR model ``LOFOP(...)`` can open."""

    name: str
    family: str  # lofop | rapidocr | doctr | trocr
    source: str
    license: str
    library: str


def _specs(*specs: OCRSpec) -> dict[str, OCRSpec]:
    return {spec.name: spec for spec in specs}


OCR_MODELS: dict[str, OCRSpec] = _specs(
    OCRSpec("lofop-ocr-n", "lofop", "lofop-ocr-n", "Apache-2.0", "LOFOP"),
    OCRSpec("lofop-ocr-s", "lofop", "lofop-ocr-s", "Apache-2.0", "LOFOP"),
    OCRSpec("rapidocr", "rapidocr", "PP-OCRv3", "Apache-2.0", "rapidocr-onnxruntime"),
    OCRSpec("ppocr-v3", "rapidocr", "PP-OCRv3", "Apache-2.0", "rapidocr-onnxruntime"),
    OCRSpec("ppocr-v4", "rapidocr", "PP-OCRv4", "Apache-2.0", "rapidocr-onnxruntime"),
    OCRSpec("doctr-mobile", "doctr", "db_mobilenet_v3_large+crnn_mobilenet_v3_small",
            "Apache-2.0", "python-doctr"),
    OCRSpec("doctr-resnet50", "doctr", "db_resnet50+crnn_vgg16_bn", "Apache-2.0",
            "python-doctr"),
    OCRSpec("trocr-small", "trocr", "microsoft/trocr-small-printed", "MIT", "transformers"),
    OCRSpec("trocr-base", "trocr", "microsoft/trocr-base-printed", "MIT", "transformers"),
)
_ALIASES = {"rapid-ocr": "rapidocr", "pp-ocrv4": "ppocr-v4", "ppocrv4": "ppocr-v4",
            "pp-ocrv3": "ppocr-v3", "ppocrv3": "ppocr-v3", "lofop-ocr": "lofop-ocr-n",
            "ocr-n": "lofop-ocr-n", "ocr-s": "lofop-ocr-s"}
_PREFIXES = ("lofop-ocr", "ocr-", "rapidocr", "rapid-ocr", "ppocr", "pp-ocr", "doctr", "trocr")


def _key(name: str) -> str:
    key = Path(str(name)).name.strip().lower().replace("_", "-")
    return _ALIASES.get(key, key)


def is_ocr_name(model: Any) -> bool:
    """Whether ``model`` names (or tries to name) an OCR model."""
    if not isinstance(model, str) or Path(model).suffix:
        return False
    return _key(model).startswith(_PREFIXES)


def ocr_spec(name: str) -> OCRSpec:
    """The :class:`OCRSpec` for ``name``; unknown names list the known ones."""
    key = _key(name)
    if key not in OCR_MODELS:
        raise ModelError(f"Unknown OCR model {name!r}", context={"known": sorted(OCR_MODELS)})
    return OCR_MODELS[key]


def ocr_class(name: str) -> type[OCRModel]:
    """The LOFOP class serving OCR model ``name`` (imports only what it needs)."""
    family = ocr_spec(name).family
    if family == "rapidocr":
        return RapidOCRModel
    from lofop.models import ocr as torch_ocr

    return {"lofop": torch_ocr.LofopOCRModel, "doctr": torch_ocr.DocTRModel,
            "trocr": torch_ocr.TrOCRModel}[family]


class OCRModel(LOFOP):
    """Shared behaviour of every OCR model (see the module docs).

    Subclasses set :attr:`engine` (an :class:`~lofop.runtime.ocr.OCREngine`)
    or override :meth:`read` and :meth:`read_crops`.
    """

    task = "ocr"
    engine: OCREngine | None = None
    name = "ocr"

    def _setup(self, text_score: float) -> None:
        self.class_names = ["text"]
        self.text_score = float(text_score)
        self._stop_requested = False
        self._init_events()

    @property
    def default_conf(self) -> float:
        return self.text_score

    def read(self, image: Any, text_score: float) -> dict[str, Any]:
        """Boxes, scores, texts and timings for one image."""
        if self.engine is None:
            raise NotImplementedError
        return self.engine(image, text_score=text_score)

    def read_crops(self, crops: list[Any]) -> tuple[list[str], list[float]]:
        """Recognize line crops (HWC uint8 RGB arrays); returns texts and confidences."""
        if self.engine is None:
            raise NotImplementedError
        return self.engine.read_lines(crops)

    def _infer(self, image: Any, score_threshold: float) -> Results:
        from lofop.deploy.postprocess import as_pil_image

        found = self.read(image, score_threshold)
        picture = found.get("image")
        shape = picture.shape[:2] if picture is not None else None
        return Results(
            boxes=[list(map(float, box)) for box in found["boxes"]],
            scores=[float(s) for s in found["scores"]],
            labels=[0] * len(found["boxes"]),
            texts=[str(t) for t in found["texts"]],
            class_names=["text"],
            orig_shape=(int(shape[0]), int(shape[1])) if shape is not None else None,
            speed=found.get("speed", {}),
            orig_img=as_pil_image(picture) if picture is not None else image,
            source=str(image) if isinstance(image, (str, Path)) else None,
        )

    def evaluate(self, data: Any = None, *, split: str = "val", batch_size: int | None = None,
                 conf: float | None = None, iou: float = 0.5, verbose: bool = True) -> Any:
        """Score on an OCR dataset (boxes with ``attributes["text"]``).

        Returns :class:`~lofop.training.ocr_metrics.OCRMetrics`, a
        :class:`~lofop.training.DetectionMetrics` (``map50`` / ``map50_95``
        of the text boxes) that adds recognition and end-to-end scores:
        ``word_accuracy`` and ``char_error_rate`` on the ground-truth line
        crops, and ``e2e_precision`` / ``e2e_recall`` / ``e2e_f1`` (a read
        line counts when its box overlaps a true one by ``iou`` and its text
        matches exactly). ``batch_size`` is accepted for API symmetry.
        """
        from lofop.data import Dataset

        if data is None:
            raise LofopError("evaluate() needs data= (a Dataset, hub name or data: YAML)")
        if not isinstance(data, Dataset):
            from lofop.sdk import _load_split

            data = _load_split(data, split)
        from lofop.training.ocr_metrics import evaluate_ocr

        return evaluate_ocr(self, data, text_score=self.text_score if conf is None else conf,
                            iou=iou, verbose=verbose)

    def stop_training(self) -> None:
        """Ask a running :meth:`train` to stop after the current batch."""
        self._stop_requested = True

    def track(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - simple guard
        raise LofopError(f"track() follows objects across frames; {self.name} reads text. "
                         "Use predict() on each frame")

    def summary(self, *args: Any, **kwargs: Any) -> str:
        text = f"{self.name} (OCR, {type(self).__name__})"
        print(text)
        return text

    def __repr__(self) -> str:
        return f"{type(self).__name__}(model={self.name!r})"


# -- exported OCR models -------------------------------------------------------------


class OCROnnxModel(OCRModel):
    """An exported LOFOP OCR model (``model.onnx`` + ``model.rec.onnx``).

    Returned by ``LOFOP("model.onnx")`` when the file records ``task: ocr``.
    Runs on ONNX Runtime with no torch import.

    Args:
        model: The detector ``.onnx``.
        text_score: Lines read with lower confidence are dropped
            (default: the value stored at export).
        device: ``"cpu"`` or ``"cuda"``; picks ONNX Runtime providers.
        providers: Explicit ONNX Runtime providers (overrides ``device``).
    """

    def __init__(self, model: str | Path, *, text_score: float | None = None,
                 score_threshold: float | None = None, device: str | None = None,
                 providers: list[str] | None = None) -> None:
        if providers is None and device is not None:
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if str(device).startswith("cuda") else ["CPUExecutionProvider"])
        threshold = text_score if text_score is not None else score_threshold
        self.engine = OCRPipeline(model, text_score=threshold, providers=providers)
        self.model_path = self.engine.detector_path
        self.name = str(self.engine.metadata.get("model_name") or self.model_path.stem)
        self._setup(self.engine.text_score)

    def export(self, *args: Any, **kwargs: Any) -> Path:
        raise LofopError("This model is already exported; export the PyTorch model, or copy "
                         f"{self.model_path.name} with its recognizer file")


CHECKPOINT_MARKER = "lofop-ocr-checkpoint"


def is_ocr_checkpoint(path: str | Path) -> bool:
    """Whether ``path`` is a native OCR checkpoint, read without torch.

    PyTorch checkpoints are zip archives whose small ``data.pkl`` member
    holds the dictionary (tensors live in other members); an OCR checkpoint
    records :data:`CHECKPOINT_MARKER` there.
    """
    import zipfile

    try:
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                if member.endswith("data.pkl"):
                    return CHECKPOINT_MARKER.encode() in archive.read(member)
    except (OSError, zipfile.BadZipFile):
        return False
    return False


def is_ocr_onnx(path: str | Path) -> bool:
    """Whether ``path`` is an exported LOFOP OCR model."""
    candidate = Path(path)
    return candidate.is_file() and read_onnx_metadata(candidate).get("task") == "ocr"


# -- PP-OCR through RapidOCR's ONNX models ---------------------------------------------

_PPOCR_DETECTION = {
    "limit_side_len": 736, "limit_type": "min", "multiple": 32, "channel_order": "bgr",
    "thresh": 0.3, "box_thresh": 0.5, "unclip_ratio": 1.6,
}
_PPOCR_RECOGNITION = {
    "height": 48, "min_width": 320, "max_width": 3200, "mean": (0.5, 0.5, 0.5),
    "std": (0.5, 0.5, 0.5), "channel_order": "bgr", "batch_size": 6, "blank": 0,
}


def ppocr_charset(rec_model: Path, charset_file: str | Path | None = None) -> list[str]:
    """PP-OCR's class list: blank, the dictionary, then the space."""
    if charset_file is not None:
        symbols = Path(charset_file).read_text(encoding="utf-8").splitlines()
    else:
        try:
            import onnxruntime
        except ImportError as exc:
            raise LofopError("PP-OCR models need onnxruntime") from exc
        meta = onnxruntime.InferenceSession(str(rec_model)).get_modelmeta().custom_metadata_map
        if "character" not in meta:
            raise ModelError(
                "This PP-OCR recognizer stores no dictionary; pass charset_file= (the "
                "PaddleOCR dictionary it was trained with, one symbol per line)",
                context={"recognizer": str(rec_model)},
            )
        symbols = meta["character"].splitlines()
    return ["<blank>", *symbols, " "]


class RapidOCRModel(OCRModel):
    """PP-OCR (Apache-2.0) text detection + recognition, torch-free.

    ``LOFOP("rapidocr")`` / ``LOFOP("ppocr-v3")`` run the PP-OCRv3 models
    that ship inside ``rapidocr-onnxruntime``; ``LOFOP("ppocr-v4",
    weights="dir/")`` runs PP-OCRv4 ONNX files you provide (a folder holding
    ``*det*.onnx`` and ``*rec*.onnx``, as RapidOCR publishes them). LOFOP's
    own OCR runtime runs them, so results, export and evaluation match the
    other OCR families.

    Args:
        model: ``"rapidocr"``, ``"ppocr-v3"`` or ``"ppocr-v4"``.
        weights: A folder with the detector and recognizer ONNX files.
        det_model, rec_model: The two files, given separately.
        charset_file: The recognizer's dictionary, when its ONNX file does
            not embed one.
        text_score: Lines read with lower confidence are dropped.
        device / providers: ONNX Runtime placement.
    """

    def __init__(self, model: str = "rapidocr", *, weights: str | Path | None = None,
                 det_model: str | Path | None = None, rec_model: str | Path | None = None,
                 charset_file: str | Path | None = None, text_score: float = 0.5,
                 score_threshold: float | None = None, device: str | None = None,
                 providers: list[str] | None = None) -> None:
        self.spec = ocr_spec(model)
        self.name = self.spec.name
        det, rec = self._model_files(weights, det_model, rec_model)
        if providers is None and device is not None:
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if str(device).startswith("cuda") else ["CPUExecutionProvider"])
        recognition = RecognitionSettings.from_dict(
            {**_PPOCR_RECOGNITION, "charset": ppocr_charset(rec, charset_file)})
        threshold = score_threshold if score_threshold is not None else text_score
        self.engine = OCRPipeline(
            det, rec, metadata={}, detection=DetectionSettings.from_dict(_PPOCR_DETECTION),
            recognition=recognition, text_score=threshold, providers=providers,
        )
        self.det_model, self.rec_model = det, rec
        self._setup(threshold)

    def _model_files(self, weights: Any, det: Any, rec: Any) -> tuple[Path, Path]:
        if det is not None and rec is not None:
            return Path(det), Path(rec)
        if weights is not None:
            folder = Path(weights)
            dets = sorted(folder.glob("*det*.onnx"))
            recs = sorted(folder.glob("*rec*.onnx"))
            if not dets or not recs:
                raise ModelError("The weights folder needs a *det*.onnx and a *rec*.onnx file",
                                 context={"folder": str(folder)})
            return dets[0], recs[0]
        if self.spec.source != "PP-OCRv3":
            raise ModelError(
                f"{self.name} needs its ONNX files: LOFOP({self.name!r}, weights='folder/') "
                "with the PP-OCRv4 detector and recognizer (*det*.onnx, *rec*.onnx) that "
                "RapidOCR publishes (Apache-2.0). LOFOP('rapidocr') runs the bundled "
                "PP-OCRv3 models with no download",
            )
        try:
            import rapidocr_onnxruntime
        except ModuleNotFoundError as exc:
            raise missing_dependency("rapidocr-onnxruntime", "ocr",
                                     feature=f"LOFOP({self.name!r})") from exc
        folder = Path(rapidocr_onnxruntime.__file__).parent / "models"
        dets, recs = sorted(folder.glob("*det*.onnx")), sorted(folder.glob("*rec*.onnx"))
        if not dets or not recs:
            raise ModelError("This rapidocr-onnxruntime release ships no PP-OCR models",
                             context={"folder": str(folder)})
        return dets[-1], recs[-1]

    def train(self, *args: Any, **kwargs: Any) -> Any:
        raise LofopError(
            f"train() is not offered for {self.name}: PP-OCR models train in PaddlePaddle, "
            "and the ONNX files here are inference graphs. Fine-tune a trainable OCR model "
            "instead -- LOFOP('lofop-ocr-n').train(...) or LOFOP('trocr-small').train(...)"
        )

    def export(self, path: str | Path | None = None, *, format: str | None = None,
               **kwargs: Any) -> Path:
        """Write the PP-OCR graphs as a LOFOP OCR model (``onnx`` or ``openvino``).

        The ONNX export copies the detector and recognizer and records
        LOFOP's OCR contract in the detector, so ``LOFOP("<path>.onnx")``
        reads text exactly as this model does.
        """
        return export_ocr_onnx_pair(
            self.det_model, self.rec_model, path, format=format or "onnx", name=self.name,
            detection=self.engine.detection, recognition=self.engine.recognition,
            text_score=self.text_score, **kwargs,
        )


def ocr_contract(name: str, rec_file: str, detection: DetectionSettings,
                 recognition: RecognitionSettings, text_score: float) -> dict[str, Any]:
    """The ``lofop.*`` metadata of an exported OCR detector."""
    from dataclasses import asdict

    rec = asdict(recognition)
    rec["file"] = rec_file
    return {
        "task": "ocr", "class_names": ["text"], "model_name": name,
        "version": __version__, "lofop_version": __version__,
        "ocr": {"detection": asdict(detection), "recognition": rec,
                "text_score": float(text_score)},
    }


def write_onnx_metadata(path: Path, metadata: dict[str, Any]) -> None:
    """Store ``metadata`` as ``lofop.<key>`` JSON entries (replacing old ones)."""
    import json

    import onnx

    proto = onnx.load(str(path))
    keep = [e for e in proto.metadata_props if not e.key.startswith("lofop.")]
    del proto.metadata_props[:]
    proto.metadata_props.extend(keep)
    for key, value in metadata.items():
        entry = proto.metadata_props.add()
        entry.key, entry.value = f"lofop.{key}", json.dumps(value, ensure_ascii=False)
    onnx.save(proto, str(path))


def export_ocr_onnx_pair(det: Path, rec: Path, path: str | Path | None, *, format: str,
                         name: str, detection: DetectionSettings,
                         recognition: RecognitionSettings, text_score: float,
                         half: bool = False, **_: Any) -> Path:
    """Export an OCR model that already exists as two ONNX graphs."""
    fmt = format.lower()
    if fmt not in ("onnx", "openvino"):
        raise LofopError(
            f"{name} exists only as ONNX graphs, so it exports to onnx or openvino; "
            "TensorRT engines can be built from the ONNX export",
            context={"format": format},
        )
    suffix = ".onnx" if fmt == "onnx" else ".xml"
    target = Path(path) if path else Path("runs/export") / f"{name}{suffix}"
    target = target.with_suffix(suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    onnx_det = target.with_suffix(".onnx")
    onnx_rec = onnx_det.with_name(f"{onnx_det.stem}.rec.onnx")
    shutil.copyfile(det, onnx_det)
    shutil.copyfile(rec, onnx_rec)
    contract = ocr_contract(name, onnx_rec.name, detection, recognition, text_score)
    write_onnx_metadata(onnx_det, contract)
    if fmt == "onnx":
        logger.info("Exported %s to %s (+ %s)", name, onnx_det, onnx_rec.name)
        return onnx_det
    return onnx_pair_to_openvino(onnx_det, onnx_rec, target, contract, half=half)


def onnx_pair_to_openvino(onnx_det: Path, onnx_rec: Path, target: Path,
                          contract: dict[str, Any], *, half: bool = False) -> Path:
    """Convert an ONNX OCR pair to OpenVINO IR (``x.xml`` + ``x.rec.xml``)."""
    import json

    try:
        import openvino
    except ModuleNotFoundError as exc:
        raise missing_dependency("OpenVINO", "openvino", feature="openvino export") from exc
    rec_target = target.with_name(f"{target.stem}.rec.xml")
    contract = json.loads(json.dumps(contract))
    contract["ocr"]["recognition"]["file"] = rec_target.name
    try:
        det_model = openvino.convert_model(str(onnx_det))
        for key, value in contract.items():
            det_model.set_rt_info(json.dumps(value), ["lofop", key])
        openvino.save_model(det_model, str(target), compress_to_fp16=half)
        openvino.save_model(openvino.convert_model(str(onnx_rec)), str(rec_target),
                            compress_to_fp16=half)
    finally:
        onnx_det.unlink(missing_ok=True)
        onnx_rec.unlink(missing_ok=True)
    logger.info("Exported OCR model to %s (+ %s)", target, rec_target.name)
    return target
