"""Apache-2.0 DETR models behind the ``LOFOP(...)`` interface.

LOFOP drives two families of third-party, Apache-2.0 real-time DETRs with
the same ``predict`` / ``track`` / ``export`` API and the same
:class:`~lofop.deploy.postprocess.Results` as its native models::

    from lofop import LOFOP

    model = LOFOP("rtdetr-l")                 # RT-DETR via transformers
    model = LOFOP("rfdetr-seg-small")         # RF-DETR via rfdetr
    for result in model.predict("photos/", stream=True, conf=0.4):
        print(result.names, result.scores, result.speed)
    model.export(format="onnx")               # then LOFOP("model.onnx"), torch-free

* **RT-DETR** (``rtdetr-l``, ``rtdetr-x``, ``rtdetr-v2-s|m|l``, and the
  ``rtdetr-r18|r34|r50|r101`` / ``rtdetr-v2-x`` names) loads the Apache-2.0
  checkpoints published for ``transformers``. Pre- and post-processing are
  LOFOP's own torch-free functions, so the PyTorch model and its ONNX export
  produce the same detections.
* **RF-DETR** (``rfdetr-nano|small|medium|large``, ``rfdetr-seg-nano|small|
  medium|large``) runs the ``rfdetr`` package; ``export`` uses rfdetr's own
  exporters and adds LOFOP's metadata so the file opens with ``LOFOP(...)``.

**Licence guardrail.** Only Apache-2.0 models are offered. The rfdetr[plus]
models (``rfdetr-atto``, ``-femto``, ``-pico``, ``-xl``, ``-2xl``) are under
Roboflow's Platform Model License and are refused with a
:class:`~lofop.core.exceptions.ModelError`, by name (see :mod:`lofop.zoo`)
and again by class and by the licence an rfdetr model reports, so no route
loads one.

Neither ``transformers`` nor ``rfdetr`` is imported until a model of that
family is requested; this module imports no model library at load time.
"""

from __future__ import annotations

import importlib
import time
from pathlib import Path
from typing import Any

from lofop.api import LOFOP
from lofop.core.exceptions import LofopError, ModelError, missing_dependency
from lofop.core.logging import get_logger
from lofop.deploy.postprocess import Results, as_pil_image, postprocess_query
from lofop.version import __version__
from lofop.zoo import EXCLUDED_RFDETR_CLASSES, AdapterSpec, adapter_spec

__all__ = ["DetrModel", "RTDETRModel", "RFDETRModel", "adapter_class", "IMAGENET_MEAN",
           "IMAGENET_STD"]

logger = get_logger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_APACHE = "Apache-2.0"


def _require(module: str, package: str, extra: str = "models") -> Any:
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name != module.split(".")[0]:
            raise
        raise missing_dependency(package, extra, feature=f"LOFOP({module} models)") from exc


def adapter_class(spec: AdapterSpec) -> type[DetrModel]:
    """The LOFOP model class serving ``spec``'s family."""
    return RTDETRModel if spec.family == "rtdetr" else RFDETRModel


class DetrModel(LOFOP):
    """Shared behaviour of the DETR adapters (see :mod:`lofop.models.adapters`).

    Args:
        model: The model name (``"rtdetr-l"``, ``"rfdetr-small"``, ...).
        weights: Optional weights to load instead of the published COCO ones
            (a Hugging Face hub id or local directory for RT-DETR, a
            checkpoint path for RF-DETR).
        score_threshold: Default confidence threshold.
        max_detections: Cap on detections per image.
        class_names: Override the model's class names.
        device: ``"cpu"``, ``"cuda"``...; auto-selects CUDA when available.
    """

    family = ""

    def __init__(
        self,
        model: str,
        *,
        weights: str | Path | None = None,
        score_threshold: float = 0.25,
        max_detections: int = 300,
        class_names: list[str] | None = None,
        device: str | None = None,
    ) -> None:
        self.spec = adapter_spec(model)
        if self.spec.family != self.family:
            raise ModelError(f"{model!r} is not an {self.family} model")
        torch = _require("torch", "PyTorch")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = torch.float32
        self.score_threshold = float(score_threshold)
        self.max_detections = int(max_detections)
        self.weights = weights
        self._class_override = list(class_names) if class_names else None
        self._init_events()

    @property
    def name(self) -> str:
        """The model's LOFOP name."""
        return self.spec.name

    @property
    def default_conf(self) -> float:
        return self.score_threshold

    @property
    def task(self) -> str:
        """``"detect"`` or ``"segment"``."""
        return self.spec.task

    def train(self, *args: Any, **kwargs: Any) -> Any:
        raise LofopError(
            f"train() is not offered for {self.name} in LOFOP yet; fine-tune it with "
            f"its own library ({self.spec.family}) and load the result with weights="
        )

    def evaluate(self, *args: Any, **kwargs: Any) -> Any:
        raise LofopError(f"evaluate() is not offered for {self.name} in LOFOP yet")

    def fuse(self) -> DetrModel:
        """No-op: DETR models have no Conv+BN pairs LOFOP folds."""
        return self

    # -- device and precision (see LOFOP.to and friends) --------------------------

    def _move(self, device: Any) -> None:
        """Place the wrapped model's weights on ``device``."""
        raise NotImplementedError

    def to(self, device: Any) -> DetrModel:
        """Move the model to ``device``; returns ``self`` for chaining."""
        torch = _require("torch", "PyTorch")
        target = torch.device(device)
        if target.type == "cuda" and not torch.cuda.is_available():
            raise LofopError("CUDA is not available", context={"device": str(device)})
        self._move(target)
        self.device = target
        return self

    def cuda(self, index: int | None = None) -> DetrModel:
        """Move the model to a CUDA GPU; ``index`` picks one."""
        return self.to("cuda" if index is None else f"cuda:{int(index)}")

    def cpu(self) -> DetrModel:
        """Move the model to the CPU."""
        return self.to("cpu")

    def eval(self) -> DetrModel:
        """Inference mode is the only mode these adapters run in; returns ``self``."""
        return self

    @staticmethod
    def _image(source: Any) -> Any:
        """The source as an RGB PIL image (paths, PIL, arrays, tensors, runtime images)."""
        return as_pil_image(source)

    def _results(self, result: Results, image: Any, source: Any, speed: dict) -> Results:
        from dataclasses import replace

        return replace(
            result, class_names=self.class_names, orig_shape=(image.height, image.width),
            speed=speed, orig_img=image,
            source=str(source) if isinstance(source, (str, Path)) else None,
        )

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(model={self.name!r}, classes={len(self.class_names)}, "
                f"device={self.device.type!r})")


class RTDETRModel(DetrModel):
    """RT-DETR / RT-DETRv2 (Apache-2.0) through ``transformers``.

    Returned by ``LOFOP("rtdetr-l")`` and the other RT-DETR names; see
    :class:`DetrModel` for the arguments. ``hf_model`` / ``processor`` accept
    already-loaded ``transformers`` objects instead of downloading.
    """

    family = "rtdetr"

    def __init__(self, model: str = "rtdetr-l", *, hf_model: Any = None,
                 processor: Any = None, **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        source = str(self.weights or self.spec.source)
        if hf_model is None:
            transformers = _require("transformers", "transformers")
            hf_model = transformers.AutoModelForObjectDetection.from_pretrained(source)
            if processor is None:
                try:
                    processor = transformers.AutoImageProcessor.from_pretrained(source)
                except Exception:  # processor config is optional; defaults below match
                    processor = None
        model_type = getattr(getattr(hf_model, "config", None), "model_type", None)
        if model_type not in ("rt_detr", "rt_detr_v2"):
            raise ModelError(
                "The RT-DETR adapter loads RT-DETR checkpoints only",
                context={"model_type": model_type, "source": source},
            )
        self.hf_model = hf_model.to(self.device).eval()
        config = hf_model.config
        id2label = {int(k): str(v) for k, v in (getattr(config, "id2label", None) or {}).items()}
        num_labels = int(getattr(config, "num_labels", len(id2label)))
        self.class_names = self._class_override or [
            id2label.get(i, f"class_{i}") for i in range(num_labels)
        ]
        size = getattr(processor, "size", None) or {}
        size = dict(size) if not isinstance(size, dict) else size
        self.image_size = int(size.get("height") or size.get("shortest_edge") or 640)
        normalize = bool(getattr(processor, "do_normalize", False))
        self.mean = tuple(getattr(processor, "image_mean", IMAGENET_MEAN)) if normalize else None
        self.std = tuple(getattr(processor, "image_std", IMAGENET_STD)) if normalize else None
        self.sigmoid = bool(getattr(config, "use_focal_loss", True))

    def _move(self, device: Any) -> None:
        self.hf_model.to(device)

    def half(self) -> RTDETRModel:
        """Run the transformers model in FP16; inputs are cast to match."""
        self.hf_model.half()
        self.dtype = _require("torch", "PyTorch").float16
        return self

    def float(self) -> RTDETRModel:
        """Run in FP32, the default precision."""
        self.hf_model.float()
        self.dtype = _require("torch", "PyTorch").float32
        return self

    def eval(self) -> RTDETRModel:
        """Put the transformers model in inference mode; returns ``self``."""
        self.hf_model.eval()
        return self

    def _probabilities(self, logits: Any) -> Any:
        torch = _require("torch", "PyTorch")
        if self.sigmoid:
            return logits.sigmoid()
        return torch.softmax(logits, dim=-1)[..., :-1]

    def _infer(self, image: Any, score_threshold: float) -> Results:
        import torch

        from lofop.runtime.detector import stretch_image

        start = time.perf_counter()
        picture = self._image(image)
        pixels = torch.from_numpy(stretch_image(picture, self.image_size,
                                                mean=self.mean, std=self.std))
        batch = pixels.unsqueeze(0).to(self.device, dtype=self.dtype)
        prepared = time.perf_counter()
        with torch.no_grad():
            output = self.hf_model(pixel_values=batch)
            scores = self._probabilities(output.logits)[0].float().cpu().numpy()
            boxes = output.pred_boxes[0].float().cpu().numpy()
        inferred = time.perf_counter()
        result = postprocess_query(
            boxes, scores, image_size=(picture.height, picture.width),
            score_threshold=score_threshold, max_detections=self.max_detections,
            box_format="cxcywh", score_kind="probabilities",
        )
        done = time.perf_counter()
        return self._results(result, picture, image, {
            "preprocess_ms": (prepared - start) * 1e3,
            "inference_ms": (inferred - prepared) * 1e3,
            "postprocess_ms": (done - inferred) * 1e3,
        })

    def export_module(self) -> Any:
        """The :class:`~lofop.deploy.onnx_export.ExportModule` every exporter traces."""
        return _rtdetr_export_module(self)

    def export(
        self,
        path: str | Path | None = None,
        *,
        format: str | None = None,
        half: bool | None = None,
        int8: bool | None = None,
        dynamic: bool | None = None,
        config: Any = None,
        **kwargs: Any,
    ) -> Path:
        """Export through the :data:`~lofop.registries.EXPORTERS` registry.

        Same arguments as :meth:`lofop.Detector.export`. The graph takes the
        stretched ``[0, 1]`` image (normalization is inside) and returns
        query ``boxes`` (cxcywh, normalized) and class ``scores``; the file
        records that contract, so ``LOFOP("rtdetr.onnx")`` runs it torch-free.
        """
        from lofop.deploy.exporters import prepare_export

        exporter, cfg, target = prepare_export(
            path, format=format, half=half, int8=int8, dynamic=dynamic, config=config,
            default_image_size=self.image_size, nms_free_graph=True, **kwargs,
        )
        if cfg.image_size != self.image_size:
            raise LofopError("RT-DETR exports at the resolution it was trained for",
                             context={"image_size": self.image_size, "got": cfg.image_size})
        module = self.export_module()
        self.hf_model.cpu().float()
        try:
            return exporter.export(
                module, target, cfg, class_names=list(self.class_names),
                image_size=self.image_size, version=__version__, lofop_version=__version__,
                model_name=self.name,
            )
        finally:
            self.hf_model.to(self.device, dtype=self.dtype)

    def summary(self) -> str:
        parameters = sum(p.numel() for p in self.hf_model.parameters())
        text = (f"{self.name} (RT-DETR, transformers {type(self.hf_model).__name__}): "
                f"{parameters:,} parameters, {len(self.class_names)} classes, "
                f"input {self.image_size}x{self.image_size}, licence {self.spec.license}")
        print(text)
        return text


def _rtdetr_export_module(adapter: RTDETRModel) -> Any:
    import torch

    from lofop.deploy.onnx_export import ExportModule

    class RTDETRExportModule(ExportModule):
        """``[0, 1]`` image -> (query boxes, class probabilities)."""

        output_names = ("boxes", "scores")
        dynamic_axes = {"images": {0: "batch"}, "boxes": {0: "batch"}, "scores": {0: "batch"}}
        tolerance = 1e-3

        def __init__(self) -> None:
            super().__init__()
            self.model = adapter.hf_model
            mean = adapter.mean or (0.0, 0.0, 0.0)
            std = adapter.std or (1.0, 1.0, 1.0)
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        def contract(self) -> dict[str, Any]:
            return {
                "task": "detect", "output_format": "query", "box_format": "cxcywh",
                "score_kind": "probabilities", "preprocess": {"resize": "stretch"},
            }

        def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            output = self.model(pixel_values=(images - self.mean) / self.std)
            return output.pred_boxes, adapter._probabilities(output.logits)

    return RTDETRExportModule().eval()


# rfdetr format names for LOFOP's.
_RFDETR_FORMATS = {"onnx": "onnx", "tensorrt": "tensorrt", "openvino": "openvino",
                   "litert": "litert"}


class RFDETRModel(DetrModel):
    """RF-DETR (Apache-2.0) through the ``rfdetr`` package.

    Returned by ``LOFOP("rfdetr-small")`` and the other Apache-2.0 RF-DETR
    names; see :class:`DetrModel` for the arguments. ``rf_model`` accepts an
    already-built rfdetr model; ``**model_kwargs`` go to its constructor.
    """

    family = "rfdetr"

    def __init__(self, model: str = "rfdetr-small", *, rf_model: Any = None,
                 weights: str | Path | None = None, score_threshold: float = 0.25,
                 max_detections: int = 300, class_names: list[str] | None = None,
                 device: str | None = None, **model_kwargs: Any) -> None:
        super().__init__(model, weights=weights, score_threshold=score_threshold,
                         max_detections=max_detections, class_names=class_names, device=device)
        if self.spec.source in EXCLUDED_RFDETR_CLASSES:  # defence in depth
            raise ModelError(f"{self.spec.source} is not Apache-2.0 licensed")
        if rf_model is None:
            rfdetr = _require("rfdetr", "rfdetr")
            cls = getattr(rfdetr, self.spec.source, None)
            if cls is None:
                raise ModelError(
                    f"The installed rfdetr has no {self.spec.source}; upgrade it "
                    "(pip install -U rfdetr)",
                )
            if weights is not None:
                model_kwargs.setdefault("pretrain_weights", str(weights))
            if device is not None:
                model_kwargs.setdefault("device", str(device))
            rf_model = cls(**model_kwargs)
        model_class = type(rf_model).__name__
        licence = getattr(getattr(rf_model, "model_config", None), "license", _APACHE)
        if model_class in EXCLUDED_RFDETR_CLASSES or str(licence) != _APACHE:
            raise ModelError(
                f"{model_class} is licensed {licence!r}, not Apache-2.0; LOFOP loads "
                "Apache-2.0 models only, to stay safe for commercial use",
                context={"model": self.name},
            )
        self.rf_model = rf_model
        self.class_names = self._class_override or _rfdetr_class_names(rf_model)
        config = getattr(rf_model, "model_config", None)
        self.image_size = int(getattr(config, "resolution", 0) or 560)
        self.mean = tuple(getattr(config, "means", None) or IMAGENET_MEAN)
        self.std = tuple(getattr(config, "stds", None) or IMAGENET_STD)

    def _move(self, device: Any) -> None:
        # rfdetr places its weights lazily: it moves them to model.device
        # before the next prediction, and rebuilds any cached inference copy.
        context = getattr(self.rf_model, "model", None)
        if context is None or not hasattr(context, "device"):
            raise LofopError(
                "This rfdetr release does not expose its device; pass device= to "
                "LOFOP(...) instead", context={"model": self.name},
            )
        context.device = device
        if hasattr(context, "inference_model"):
            context.inference_model = None

    def half(self) -> RFDETRModel:
        """Not offered: rfdetr manages its own inference precision."""
        raise LofopError(
            f"half() is not offered for {self.name}: rfdetr manages its own inference "
            "precision; for FP16 deployment export it with half=True (TensorRT, OpenVINO)"
        )

    def float(self) -> RFDETRModel:
        """RF-DETR always runs at rfdetr's own precision; returns ``self``."""
        return self

    def _infer(self, image: Any, score_threshold: float) -> Results:
        numpy = _require("numpy", "numpy")
        start = time.perf_counter()
        picture = self._image(image)
        # rfdetr keeps scores strictly above its threshold; ask for one float32
        # step lower, then apply LOFOP's own rule (score >= threshold).
        cut = numpy.float32(score_threshold)
        below = float(numpy.nextafter(cut, numpy.float32(-numpy.inf)))
        try:
            found = self.rf_model.predict(picture, threshold=below, include_source_image=False)
        except TypeError:  # rfdetr releases without include_source_image
            found = self.rf_model.predict(picture, threshold=below)
        inferred = time.perf_counter()
        scores = numpy.asarray(found.confidence, dtype=numpy.float32).reshape(-1)
        order = numpy.argsort(-scores, kind="stable")
        order = order[scores[order] >= cut]
        if self.max_detections > 0:
            order = order[: self.max_detections]
        masks = getattr(found, "mask", None)
        result = Results(
            boxes=numpy.asarray(found.xyxy, dtype=numpy.float32).reshape(-1, 4)[order].tolist(),
            scores=scores[order].astype(float).tolist(),
            labels=numpy.asarray(found.class_id).reshape(-1)[order].astype(int).tolist(),
            masks=None if masks is None else numpy.asarray(masks, dtype=bool)[order],
        )
        done = time.perf_counter()
        # rfdetr runs pre-processing, inference and post-processing in one call.
        return self._results(result, picture, image, {
            "preprocess_ms": 0.0, "inference_ms": (inferred - start) * 1e3,
            "postprocess_ms": (done - inferred) * 1e3,
        })

    def export(
        self,
        path: str | Path | None = None,
        *,
        format: str | None = None,
        half: bool | None = None,
        int8: bool | None = None,
        dynamic: bool | None = None,
        config: Any = None,
        **kwargs: Any,
    ) -> Path:
        """Export with rfdetr's own exporters, then record LOFOP's contract.

        Formats: ``onnx`` (default), ``tensorrt``/``engine`` (``half``,
        ``int8`` with ``calibration_data``), ``openvino`` (``half``) and
        ``litert``/``tflite``. An ONNX export gets LOFOP's metadata, so
        ``LOFOP("rfdetr.onnx")`` runs it on the torch-free runtime.
        """
        from lofop.deploy.exporters import prepare_export

        exporter, cfg, target = prepare_export(
            path, format=format, half=half, int8=int8, dynamic=dynamic, config=config,
            default_image_size=self.image_size, nms_free_graph=True, **kwargs,
        )
        if exporter.format not in _RFDETR_FORMATS:
            raise LofopError(
                f"RF-DETR models export to {', '.join(sorted(_RFDETR_FORMATS))}",
                context={"format": exporter.format},
            )
        fmt = _RFDETR_FORMATS[exporter.format]
        options: dict[str, Any] = {
            "output_dir": str(target.parent), "format": fmt, "output_name": target.stem,
            "shape": (cfg.image_size, cfg.image_size), "dynamic_batch": cfg.dynamic,
            "opset_version": min(cfg.opset, 17) if fmt == "onnx" else 17, "verbose": False,
        }
        if fmt == "tensorrt":
            options["fp16"] = cfg.half
        if fmt == "openvino":
            options["openvino_precision"] = "float16" if cfg.half else "float32"
        if cfg.int8:
            options["quantization"] = "int8"
        options.update(cfg.extra)
        target.parent.mkdir(parents=True, exist_ok=True)
        written = Path(self.rf_model.export(**options) or target)
        if fmt == "onnx":
            from lofop.deploy.onnx_export import _write_metadata

            outputs = {"boxes": "dets", "scores": "labels"}
            if self.task == "segment":
                outputs["masks"] = "masks"
            _write_metadata(written, {
                "task": self.task, "output_format": "query", "box_format": "cxcywh",
                "score_kind": "logits", "outputs": outputs,
                "preprocess": {"resize": "stretch", "mean": list(self.mean),
                               "std": list(self.std)},
                "class_names": list(self.class_names), "image_size": cfg.image_size,
                "max_detections": self._num_select(),
                "version": __version__, "lofop_version": __version__, "model_name": self.name,
            })
        return written

    def _num_select(self) -> int:
        """Detections rfdetr itself keeps per image (its ``num_select``)."""
        config = getattr(self.rf_model, "model_config", None)
        value = getattr(config, "num_select", None)
        return int(value) if isinstance(value, int) and value > 0 else self.max_detections

    def summary(self) -> str:
        module = getattr(getattr(self.rf_model, "model", None), "model", None)
        parameters = sum(p.numel() for p in module.parameters()) if module is not None else None
        count = f"{parameters:,} parameters, " if parameters is not None else ""
        text = (f"{self.name} (RF-DETR {type(self.rf_model).__name__}): {count}"
                f"{len(self.class_names)} classes, input {self.image_size}x{self.image_size}, "
                f"licence {self.spec.license}")
        print(text)
        return text


def _rfdetr_class_names(rf_model: Any) -> list[str]:
    """Names indexed by the class ids rfdetr predicts (COCO ids keep their gaps)."""
    names = [str(n) for n in (getattr(rf_model, "class_names", None) or [])]
    try:
        from rfdetr.utilities.class_names import prediction_labels

        mapping = prediction_labels(rf_model).class_id_to_name
    except Exception:  # older rfdetr, or a stand-in model: ids index the names
        return names
    if not mapping:
        return names
    return [str(mapping.get(i, f"class_{i}")) for i in range(max(mapping) + 1)]
