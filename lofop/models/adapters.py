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
* **D-FINE** (``dfine-n|s|m|l|x``) loads its Apache-2.0 ``transformers``
  checkpoints through the same code path as RT-DETR (:class:`DFINEModel`): same training,
  evaluation, export and torch-free ONNX contract.
* **RF-DETR** (``rfdetr-nano|small|medium|large``, ``rfdetr-seg-nano|small|
  medium|large``) runs the ``rfdetr`` package; ``export`` uses rfdetr's own
  exporters and adds LOFOP's metadata so the file opens with ``LOFOP(...)``.
* **Grounding DINO** (``grounding-dino-tiny``, ``grounding-dino-base``) is
  an open-vocabulary detector: it finds whatever the text prompts name,
  zero-shot (``model.predict("site.jpg", text_prompts=["helmet", "vest"])``).
  Apache-2.0 code and weights, through ``transformers``.

**Licence guardrail.** Only permissively licensed models are offered:
Apache-2.0 or MIT (:data:`lofop.zoo.PERMISSIVE_LICENSES`). The rfdetr[plus]
models (``rfdetr-atto``, ``-femto``, ``-pico``, ``-xl``, ``-2xl``) are under
Roboflow's Platform Model License, and DEIMv2 (``deim-*``) under the
non-commercial DEIMv2 License; both are refused with a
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
from lofop.capabilities import check_training
from lofop.core.device import resolve_device
from lofop.core.exceptions import LofopError, ModelError, missing_dependency
from lofop.core.logging import get_logger
from lofop.deploy.postprocess import Results, as_pil_image, postprocess_query
from lofop.hub_revisions import hub_options
from lofop.version import __version__
from lofop.zoo import (
    EXCLUDED_RFDETR_CLASSES,
    PERMISSIVE_LICENSES,
    AdapterSpec,
    adapter_spec,
    is_permissive_license,
)

__all__ = ["DetrModel", "RTDETRModel", "DFINEModel", "RFDETRModel",
           "GroundingDINOModel", "adapter_class", "IMAGENET_MEAN", "IMAGENET_STD"]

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
    return {"rtdetr": RTDETRModel, "dfine": DFINEModel,
            "grounding-dino": GroundingDINOModel}.get(spec.family, RFDETRModel)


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
        self.device = resolve_device(device)
        self.dtype = torch.float32
        self.score_threshold = float(score_threshold)
        self.max_detections = int(max_detections)
        self.weights = weights
        self._class_override = list(class_names) if class_names else None
        self._stop_requested = False
        self._training = False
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

    # -- training and evaluation (see lofop.models.adapter_training) -------------------

    def train(
        self,
        data: Any = None,
        *,
        epochs: int = 50,
        batch_size: int = 8,
        batch: int | None = None,
        imgsz: int | None = None,
        lr: float = 1e-4,
        lr_backbone: float = 1e-5,
        weight_decay: float = 1e-4,
        workers: int = 4,
        device: Any = None,
        amp: bool = True,
        project: str | Path = "runs/detr",
        name: str | None = None,
        output_dir: str | Path | None = None,
        freeze_backbone: bool = False,
        patience: int = 0,
        eval_interval: int = 1,
        seed: int = 0,
        train_data: Any = None,
        val_data: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Fine-tune this pretrained DETR on your dataset::

            model = LOFOP("rfdetr-small")
            model.train(data="my_data.yaml", epochs=50, imgsz=640, batch=8)
            model.predict("photo.jpg")            # now detects your classes

        ``data`` is anything :meth:`lofop.Detector.train` takes (a dataset-hub
        name, a ``data:`` mapping or YAML in COCO / YOLO / VOC format);
        ``train_data`` / ``val_data`` pass :class:`~lofop.data.Dataset`
        objects instead. When your classes differ from the model's, its class
        heads are rebuilt for yours (the ``transformers`` families keep the
        rows of classes both share). ``batch`` is an alias of ``batch_size``.
        Training runs on CUDA with mixed precision (``amp``); CPU training
        needs an explicit ``device="cpu"``.

        Checkpoints go to ``output_dir`` (default ``project/name``): RT-DETR
        writes ``best/`` and ``last/`` folders that reload with
        ``LOFOP("rtdetr-l", weights=".../best")``; RF-DETR writes rfdetr's
        ``checkpoint_best_total.pth``, reloaded the same way. Afterwards this
        object holds the best weights. ``stop_training()`` ends the run after
        the current batch. RT-DETR also stops early after
        ``patience`` epochs without a better val mAP (``0`` = never);
        ``eval_interval=5`` evaluates every fifth epoch (and after the last)
        instead of every one. ``freeze_backbone`` trains only the encoder and
        decoder. Extra keywords go to rfdetr's trainer for RF-DETR, so
        ``resume="<output_dir>/last.ckpt"`` continues a run and
        ``devices=2, strategy="ddp"`` uses two GPUs; RT-DETR and D-FINE have
        neither (:mod:`lofop.capabilities`).

        Returns:
            The best :class:`~lofop.training.DetectionMetrics` on the val
            split, or ``None`` without one.
        """
        from lofop.models import adapter_training as training

        check_training(self.label, kwargs, device)
        self._stop_requested = False
        if batch is not None:
            batch_size = int(batch)
        if epochs < 1 or batch_size < 1 or eval_interval < 1:
            raise LofopError("epochs, batch_size and eval_interval must be at least 1",
                             context={"epochs": epochs, "batch_size": batch_size,
                                      "eval_interval": eval_interval})
        target = training.resolve_device(self, device)
        train, val = training.load_splits(data, train_data, val_data)
        run = name or f"{self.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        settings = training.DetrTrainSettings(
            epochs=int(epochs), batch_size=int(batch_size), lr=float(lr),
            lr_backbone=float(lr_backbone), weight_decay=float(weight_decay),
            workers=max(0, int(workers)), amp=bool(amp),
            output_dir=Path(output_dir) if output_dir else Path(project) / run,
            freeze_backbone=bool(freeze_backbone), patience=max(0, int(patience)),
            seed=int(seed), eval_interval=int(eval_interval),
        )
        self._training = True
        try:
            return self._train(train, val, settings, target, imgsz, **kwargs)
        finally:
            self._training = False

    def _train(self, train: Any, val: Any, settings: Any, device: Any, imgsz: int | None,
               **kwargs: Any) -> Any:
        raise NotImplementedError

    def stop_training(self) -> None:
        """Ask a running :meth:`train` to stop after the current batch."""
        self._stop_requested = True

    def evaluate(self, data: Any = None, *, split: str = "val", conf: float | None = None,
                 batch_size: int | None = None, verbose: bool = True,
                 protocol: str = "lofop", workers: int | None = None) -> Any:
        """Score this model with LOFOP's COCO-protocol evaluator::

            metrics = LOFOP("rtdetr-l").evaluate("coco128")
            print(metrics.map50_95, metrics.map50, metrics.precision, metrics.recall)

        ``data`` is a :class:`~lofop.data.Dataset`, a dataset-hub name or a
        ``data:`` mapping / YAML; ``split`` picks the split (``"val"``).
        Predicted classes are matched to the dataset's by name, so a COCO
        model scores on any dataset using COCO class names, and the numbers
        compare directly with a native LOFOP model's ``evaluate``. ``conf``
        is the lowest score kept (default 0.05, as for native models).
        ``protocol="coco"`` scores by the official COCO protocol instead
        (scores from 0.001, the best 100 detections per image, AP by object
        size; pycocotools when it is installed). ``workers`` processes read
        the image files (default: up to 4 for 64 images or more, where that
        is safe).
        ``batch_size`` is accepted for a uniform signature across model
        families; adapters score one image at a time.

        Returns:
            :class:`~lofop.training.DetectionMetrics`.
        """
        from lofop.data import Dataset
        from lofop.models.adapter_training import evaluate_adapter

        if data is None:
            raise LofopError("evaluate() needs data= (a Dataset, hub name or data: YAML)")
        if not isinstance(data, Dataset):
            from lofop.sdk import _load_split

            data = _load_split(data, split)
        return evaluate_adapter(self, data, conf=conf, verbose=verbose, protocol=protocol,
                                workers=workers)

    def fuse(self) -> DetrModel:
        """No-op: DETR models have no Conv+BN pairs LOFOP folds."""
        return self

    # -- device and precision (see LOFOP.to and friends) --------------------------

    def _move(self, device: Any) -> None:
        """Place the wrapped model's weights on ``device``."""
        raise NotImplementedError

    def to(self, device: Any) -> DetrModel:
        """Move the model to ``device``; returns ``self`` for chaining."""
        target = resolve_device(device)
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

    def _image(self, source: Any) -> Any:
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
    already-loaded ``transformers`` objects instead of downloading. The
    published models load at the commit LOFOP was tested with
    (:mod:`lofop.hub_revisions`); ``revision`` picks another one.
    """

    family = "rtdetr"
    label = "RT-DETR"
    model_types: tuple[str, ...] = ("rt_detr", "rt_detr_v2")
    default_model = "rtdetr-l"

    def __init__(self, model: str | None = None, *, hf_model: Any = None,
                 processor: Any = None, revision: str | None = None, **kwargs: Any) -> None:
        model = model or self.default_model
        super().__init__(model, **kwargs)
        source = str(self.weights or self.spec.source)
        version = hub_options(source, revision)
        if hf_model is None:
            transformers = _require("transformers", "transformers")
            hf_model = transformers.AutoModelForObjectDetection.from_pretrained(
                source, **version)
            if processor is None:
                try:
                    processor = transformers.AutoImageProcessor.from_pretrained(source, **version)
                except Exception:  # processor config is optional; defaults below match
                    processor = None
        model_type = getattr(getattr(hf_model, "config", None), "model_type", None)
        if model_type not in self.model_types:
            raise ModelError(
                f"The {self.label} adapter loads {self.label} checkpoints only",
                context={"model_type": model_type, "source": source,
                         "expected": list(self.model_types)},
            )
        self.hf_model = hf_model.to(self.device).eval()
        self.processor = processor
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

    def _train(self, train: Any, val: Any, settings: Any, device: Any, imgsz: int | None,
               **kwargs: Any) -> Any:
        from lofop.models.adapter_training import train_rtdetr

        kwargs = {k: v for k, v in kwargs.items() if k not in ("resume", "devices")}
        if kwargs:  # those two are off, or check_training() had refused them
            raise LofopError(
                f"Unknown train() option(s) for {self.label}: {', '.join(sorted(kwargs))}")
        if imgsz is not None:
            if int(imgsz) % 32:
                raise LofopError(f"imgsz must be a multiple of 32 for {self.label}",
                                 context={"imgsz": imgsz})
            self.image_size = int(imgsz)
        return train_rtdetr(self, train, val, settings, device)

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

    def compile(self, **kwargs: Any) -> RTDETRModel:
        """Compile the transformers model with ``torch.compile``; returns ``self``.

        ``kwargs`` go to ``torch.compile``; the first prediction afterwards
        compiles. Only prediction runs the compiled model (it shares the
        weights): training and export keep the ordinary forward, and a model
        that :meth:`train` rebuilt for new classes predicts uncompiled until
        compiled again.
        """
        torch = _require("torch", "PyTorch")
        self._compiled = (self.hf_model, torch.compile(self.hf_model, **kwargs))
        return self

    def _forward(self) -> Any:
        """The model prediction calls: the compiled one when it is current."""
        compiled = getattr(self, "_compiled", None)
        return compiled[1] if compiled and compiled[0] is self.hf_model else self.hf_model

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
            output = self._forward()(pixel_values=batch)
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
            raise LofopError(f"{self.label} exports at the resolution it was trained for",
                             context={"image_size": self.image_size, "got": cfg.image_size})
        self.hf_model.cpu().float()
        try:
            module = self.export_module()
            return exporter.export(
                module, target, cfg, class_names=list(self.class_names),
                image_size=self.image_size, version=__version__, lofop_version=__version__,
                model_name=self.name,
            )
        finally:
            self.hf_model.to(self.device, dtype=self.dtype)

    def summary(self) -> str:
        parameters = sum(p.numel() for p in self.hf_model.parameters())
        text = (f"{self.name} ({self.label}, transformers {type(self.hf_model).__name__}): "
                f"{parameters:,} parameters, {len(self.class_names)} classes, "
                f"input {self.image_size}x{self.image_size}, licence {self.spec.license}")
        print(text)
        return text


class DFINEModel(RTDETRModel):
    """D-FINE (Apache-2.0) through ``transformers``.

    Returned by ``LOFOP("dfine-n")`` ... ``LOFOP("dfine-x")``. Same
    arguments, training, evaluation and export as :class:`RTDETRModel`:
    D-FINE keeps RT-DETR's query outputs and adds fine-grained box
    refinement inside the decoder.
    """

    family = "dfine"
    label = "D-FINE"
    model_types = ("d_fine",)
    default_model = "dfine-s"


def _rtdetr_export_module(adapter: RTDETRModel) -> Any:
    import torch

    from lofop.deploy.onnx_export import ExportModule

    class RTDETRExportModule(ExportModule):
        """``[0, 1]`` image -> (query boxes, class probabilities)."""

        output_names = ("boxes", "scores")
        dynamic_axes = {"images": {0: "batch"}, "boxes": {0: "batch"}, "scores": {0: "batch"}}
        tolerance = 1e-3
        verify_attempts = 5  # transformers' own top-k flips on near-tied queries

        def __init__(self) -> None:
            super().__init__()
            self.model = adapter.hf_model
            mean = adapter.mean or (0.0, 0.0, 0.0)
            std = adapter.std or (1.0, 1.0, 1.0)
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
            self._embeddings = _fixed_position_embeddings(self.model, adapter.image_size)
            for index, (_, embedding) in enumerate(self._embeddings):
                self.register_buffer(f"position_{index}", embedding, persistent=False)

        def contract(self) -> dict[str, Any]:
            return {
                "task": "detect", "output_format": "query", "box_format": "cxcywh",
                "score_kind": "probabilities", "preprocess": {"resize": "stretch"},
            }

        def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # The graph's spatial size is fixed, so each sine position
            # embedding is a constant: the graph carries it as a float32
            # tensor instead of the float64 arithmetic transformers computes
            # it with, which ONNX Runtime before 1.24 cannot run (Cos, Sin).
            originals = []
            for index, (module, _) in enumerate(self._embeddings):
                constant = getattr(self, f"position_{index}")
                originals.append((module, module.__dict__.get("forward")))
                module.forward = lambda *args, constant=constant, **kwargs: constant
            try:
                output = self.model(pixel_values=(images - self.mean) / self.std)
            finally:
                for module, original in originals:
                    if original is None:
                        del module.forward
                    else:
                        module.forward = original
            return output.pred_boxes, adapter._probabilities(output.logits)

    return RTDETRExportModule().eval()


def _fixed_position_embeddings(model: Any, image_size: int) -> list[tuple[Any, Any]]:
    """Each sine position-embedding module of ``model`` with its output at
    ``image_size``, as float32: one eager pass on a blank image records them."""
    import torch

    modules = [m for m in model.modules()
               if type(m).__name__.endswith("SinePositionEmbedding")]
    if not modules:
        return []
    recorded: dict[int, Any] = {}
    hooks = [m.register_forward_hook(
        lambda module, args, output: recorded.setdefault(id(module), output))
        for m in modules]
    parameter = next(model.parameters())
    was_training = model.training
    try:
        model.eval()
        with torch.no_grad():
            model(pixel_values=torch.zeros(1, 3, image_size, image_size,
                                           device=parameter.device, dtype=parameter.dtype))
    finally:
        model.train(was_training)
        for hook in hooks:
            hook.remove()
    return [(m, recorded[id(m)].detach().float().cpu()) for m in modules if id(m) in recorded]


# rfdetr format names for LOFOP's.
_RFDETR_FORMATS = {"onnx": "onnx", "openvino": "openvino", "litert": "litert"}
# Formats LOFOP writes from rfdetr's network itself.
_TRACED_FORMATS = ("torch_export", "torchscript")


class RFDETRModel(DetrModel):
    """RF-DETR (Apache-2.0) through the ``rfdetr`` package.

    Returned by ``LOFOP("rfdetr-small")`` and the other Apache-2.0 RF-DETR
    names; see :class:`DetrModel` for the arguments. ``rf_model`` accepts an
    already-built rfdetr model; ``**model_kwargs`` go to its constructor.
    """

    family = "rfdetr"
    label = "RF-DETR"

    def __init__(self, model: str = "rfdetr-small", *, rf_model: Any = None,
                 weights: str | Path | None = None, score_threshold: float = 0.25,
                 max_detections: int = 300, class_names: list[str] | None = None,
                 device: str | None = None, **model_kwargs: Any) -> None:
        super().__init__(model, weights=weights, score_threshold=score_threshold,
                         max_detections=max_detections, class_names=class_names, device=device)
        if self.spec.source in EXCLUDED_RFDETR_CLASSES:  # defence in depth
            raise ModelError(f"{self.spec.source} is not Apache-2.0 or MIT licensed")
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
        if model_class in EXCLUDED_RFDETR_CLASSES or not is_permissive_license(licence):
            raise ModelError(
                f"{model_class} is licensed {licence!r}, not Apache-2.0 or MIT; LOFOP "
                "loads permissively licensed models only, to stay safe for commercial use",
                context={"model": self.name, "allowed": sorted(PERMISSIVE_LICENSES)},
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

    def stop_training(self) -> None:
        """Ask a running :meth:`train` to stop after the current batch.

        rfdetr then validates, writes its checkpoints and ``train`` returns;
        continue with ``train(..., resume="<output_dir>/last.ckpt")``.

        Raises:
            LofopError: If this installation gives LOFOP no way to reach
                rfdetr's trainer (rfdetr before 1.6), so the run goes on.
        """
        from lofop.models.adapter_training import rfdetr_unfollowed

        reason = rfdetr_unfollowed() if self._training else None
        if reason is not None:
            raise LofopError(
                f"LOFOP cannot stop this {self.name} run: {reason}. Interrupt the process "
                "(Ctrl+C) to end it; its checkpoints are in the output folder",
                context={"model": self.name},
            )
        super().stop_training()

    def _train(self, train: Any, val: Any, settings: Any, device: Any, imgsz: int | None,
               **kwargs: Any) -> Any:
        from lofop.models.adapter_training import train_rfdetr

        if imgsz is not None:
            kwargs.setdefault("resolution", int(imgsz))
        metrics = train_rfdetr(self, train, val, settings, device, **kwargs)
        config = getattr(self.rf_model, "model_config", None)
        self.image_size = int(getattr(config, "resolution", 0) or self.image_size)
        return metrics

    def half(self) -> RFDETRModel:
        """Not offered: rfdetr manages its own inference precision."""
        raise LofopError(
            f"half() is not offered for {self.name}: rfdetr manages its own inference "
            "precision; for FP16 deployment export it with half=True (OpenVINO)"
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

        Formats: ``onnx`` (default), ``openvino`` (``half``) and
        ``litert``/``tflite``. An ONNX export gets LOFOP's metadata, so
        ``LOFOP("rfdetr.onnx")`` runs it on the torch-free runtime.
        ``torch_export`` and ``torchscript`` take rfdetr's network through
        LOFOP's exporters, with the same contract in the archive
        (``lofop.json``).
        """
        from lofop.deploy.exporters import has_torchscript, prepare_export

        exporter, cfg, target = prepare_export(
            path, format=format, half=half, int8=int8, dynamic=dynamic, config=config,
            default_image_size=self.image_size, nms_free_graph=True, **kwargs,
        )
        if exporter.format in _TRACED_FORMATS:
            return exporter.export(
                _rfdetr_export_module(self, cfg.image_size), target, cfg,
                class_names=list(self.class_names), image_size=cfg.image_size,
                max_detections=self._num_select(), version=__version__,
                lofop_version=__version__, model_name=self.name,
            )
        if exporter.format not in _RFDETR_FORMATS:
            raise LofopError(
                "RF-DETR models export to "
                f"{', '.join([*_RFDETR_FORMATS, *_TRACED_FORMATS])}",
                context={"format": exporter.format},
            )
        fmt = _RFDETR_FORMATS[exporter.format]
        options: dict[str, Any] = {
            "output_dir": str(target.parent), "format": fmt, "output_name": target.stem,
            "shape": (cfg.image_size, cfg.image_size), "dynamic_batch": cfg.dynamic,
            "opset_version": min(cfg.opset, 17) if fmt == "onnx" else 17, "verbose": False,
        }
        if fmt == "openvino":
            options["openvino_precision"] = "float16" if cfg.half else "float32"
        options.update(cfg.extra)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            written = Path(self.rf_model.export(**options) or target)
        except Exception as exc:
            if fmt != "openvino" or has_torchscript() or cfg.extra:
                raise
            logger.info("rfdetr's OpenVINO export needs torch.jit.trace (%s); going through ONNX",
                        type(exc).__name__)
            written = self._openvino_from_onnx(target, options, half=cfg.half)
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

    def _openvino_from_onnx(self, target: Path, options: dict[str, Any], half: bool) -> Path:
        """An OpenVINO file made from rfdetr's ONNX export: the same inputs and outputs."""
        import openvino

        from lofop.deploy.exporters import intermediate_onnx

        target = target.with_suffix(".xml")
        with intermediate_onnx(target) as path:
            onnx_options = {k: v for k, v in options.items() if k != "openvino_precision"}
            written = self.rf_model.export(**{**onnx_options, "format": "onnx",
                                              "output_dir": str(path.parent),
                                              "output_name": path.stem})
            openvino.save_model(openvino.convert_model(str(written or path)), str(target),
                                compress_to_fp16=half)
        return target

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


def _rfdetr_export_module(adapter: RFDETRModel, image_size: int) -> Any:
    """rfdetr's network as an ExportModule: ``[0, 1]`` image -> query outputs."""
    import copy

    import torch

    from lofop.deploy.onnx_export import ExportModule

    context = getattr(adapter.rf_model, "model", None)
    network = getattr(context, "model", None)
    if not isinstance(network, torch.nn.Module):
        raise LofopError("This rfdetr model exposes no network to trace",
                         context={"model": adapter.name})
    network = copy.deepcopy(network).cpu().float().eval()
    if hasattr(network, "export"):
        network.export()  # rfdetr's export mode: tuple outputs, no auxiliary heads
    segment = adapter.task == "segment"

    class RFDETRExportModule(ExportModule):
        """``[0, 1]`` image -> (query boxes cxcywh, class logits[, masks])."""

        output_names = ("dets", "labels", "masks") if segment else ("dets", "labels")
        tolerance = 1e-3

        def __init__(self) -> None:
            super().__init__()
            self.model = network
            self.register_buffer("mean", torch.tensor(adapter.mean).view(1, 3, 1, 1),
                                 persistent=False)
            self.register_buffer("std", torch.tensor(adapter.std).view(1, 3, 1, 1),
                                 persistent=False)

        def contract(self) -> dict[str, Any]:
            outputs = {"boxes": "dets", "scores": "labels"}
            if segment:
                outputs["masks"] = "masks"
            return {"task": adapter.task, "output_format": "query", "box_format": "cxcywh",
                    "score_kind": "logits", "outputs": outputs,
                    "preprocess": {"resize": "stretch", "mean": list(adapter.mean),
                                   "std": list(adapter.std)}}

        def example(self, size: int) -> torch.Tensor:
            return torch.rand(1, 3, image_size, image_size)

        def forward(self, images: torch.Tensor) -> Any:
            output = self.model((images - self.mean) / self.std)
            if isinstance(output, dict):
                ordered = [output["pred_boxes"], output["pred_logits"]]
                if segment and "pred_masks" in output:
                    ordered.append(output["pred_masks"])
                return tuple(ordered)
            return tuple(output)

    return RFDETRExportModule().eval()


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


class GroundingDINOModel(DetrModel):
    """Grounding DINO (Apache-2.0): open-vocabulary detection from text prompts.

    Returned by ``LOFOP("grounding-dino-tiny")`` and
    ``LOFOP("grounding-dino-base")``. It detects whatever the prompts name,
    with no training::

        model = LOFOP("grounding-dino-tiny")
        [result] = model.predict("site.jpg", text_prompts=["helmet", "safety vest"])
        print(result.names)              # e.g. ["helmet", "helmet", "safety vest"]

    The prompts become the class names, in order, and stay the model's
    vocabulary until new prompts replace them; ``text_prompts=`` here sets
    the first ones. Each (query, prompt) score is the highest probability
    the model gives any of the prompt's tokens, and the top
    ``max_detections`` pairs above the threshold are kept -- a query never
    needs NMS. ``hf_model`` / ``processor`` accept already-loaded
    ``transformers`` objects; ``weights`` a hub id or local directory.

    :meth:`evaluate` prompts with the dataset's class names. Grounding DINO
    is used zero-shot: :meth:`train` and :meth:`export` are not offered
    (the graph takes text as well as pixels).
    """

    family = "grounding-dino"
    label = "Grounding DINO"
    model_types: tuple[str, ...] = ("grounding-dino",)
    default_model = "grounding-dino-tiny"

    def __init__(self, model: str | None = None, *, hf_model: Any = None,
                 processor: Any = None, text_prompts: str | list[str] | None = None,
                 revision: str | None = None, **kwargs: Any) -> None:
        model = model or self.default_model
        super().__init__(model, **kwargs)
        source = str(self.weights or self.spec.source)
        version = hub_options(source, revision)
        if hf_model is None or processor is None:
            transformers = _require("transformers", "transformers")
            if hf_model is None:
                hf_model = transformers.AutoModelForZeroShotObjectDetection.from_pretrained(
                    source, **version)
            if processor is None:
                processor = transformers.AutoProcessor.from_pretrained(source, **version)
        model_type = getattr(getattr(hf_model, "config", None), "model_type", None)
        if model_type not in self.model_types:
            raise ModelError(
                f"The {self.label} adapter loads {self.label} checkpoints only",
                context={"model_type": model_type, "source": source,
                         "expected": list(self.model_types)},
            )
        self.hf_model = hf_model.to(self.device).eval()
        self.processor = processor
        self.max_text_len = int(getattr(hf_model.config, "max_text_len", 256))
        size = getattr(getattr(processor, "image_processor", None), "size", None) or {}
        size = size if isinstance(size, dict) else dict(size)
        self.image_size = int(size.get("shortest_edge") or size.get("height") or 800)
        self.class_names: list[str] = []
        self._text: dict[str, Any] | None = None
        self._spans: Any = None
        if self._class_override:
            self._set_text_prompts(self._class_override)
        if text_prompts is not None:
            self._set_text_prompts(text_prompts)

    @property
    def text_prompts(self) -> list[str]:
        """The phrases the model currently detects (its class names)."""
        return list(self.class_names)

    def _set_text_prompts(self, prompts: str | Any) -> None:
        """Tokenize ``prompts`` once and record which tokens belong to each."""
        torch = _require("torch", "PyTorch")
        phrases = _prompt_phrases(prompts)
        caption = " ".join(f"{phrase.lower()}." for phrase in phrases)
        tokenizer = self.processor.tokenizer
        encoded = tokenizer(caption, return_tensors="pt")
        ids = encoded["input_ids"][0].tolist()
        if len(ids) > self.max_text_len:
            raise LofopError(
                f"The text prompts are {len(ids)} tokens; {self.label} reads at most "
                f"{self.max_text_len}. Use fewer or shorter prompts",
                context={"prompts": len(phrases)},
            )
        dot = tokenizer.convert_tokens_to_ids(".")
        special = {getattr(tokenizer, f"{name}_token_id", None) for name in ("cls", "sep", "pad")}
        spans = torch.zeros(len(phrases), self.max_text_len, dtype=torch.bool)
        phrase = 0
        for position, token in enumerate(ids):
            if token == dot:
                phrase += 1
            elif token not in special and phrase < len(phrases):
                spans[phrase, position] = True
        if phrase != len(phrases) or not bool(spans.any(dim=1).all()):
            raise LofopError(
                "Could not split the text prompts into phrases; each prompt needs at "
                "least one word the tokenizer knows",
                context={"prompts": phrases},
            )
        self._text = {key: value for key, value in encoded.items()
                      if key in ("input_ids", "attention_mask", "token_type_ids")}
        self._spans = spans
        self.class_names = phrases

    def _move(self, device: Any) -> None:
        self.hf_model.to(device)

    def half(self) -> GroundingDINOModel:
        """Run the transformers model in FP16; inputs are cast to match."""
        self.hf_model.half()
        self.dtype = _require("torch", "PyTorch").float16
        return self

    def float(self) -> GroundingDINOModel:
        """Run in FP32, the default precision."""
        self.hf_model.float()
        self.dtype = _require("torch", "PyTorch").float32
        return self

    def eval(self) -> GroundingDINOModel:
        """Put the transformers model in inference mode; returns ``self``."""
        self.hf_model.eval()
        return self

    def _infer(self, image: Any, score_threshold: float) -> Results:
        import torch

        if self._text is None:
            raise LofopError(
                f"{self.name} detects what text prompts name: pass "
                "predict(..., text_prompts=['helmet', 'vest'])",
            )
        start = time.perf_counter()
        picture = self._image(image)
        pixels = self.processor.image_processor(images=picture, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in self._text.items()}
        inputs["pixel_values"] = pixels["pixel_values"].to(self.device, dtype=self.dtype)
        if "pixel_mask" in pixels:
            inputs["pixel_mask"] = pixels["pixel_mask"].to(self.device)
        prepared = time.perf_counter()
        with torch.no_grad():
            output = self.hf_model(**inputs)
            probabilities = output.logits[0].float().sigmoid()           # (Q, T)
            spans = self._spans[:, :probabilities.shape[-1]].to(probabilities.device)
            scores = torch.where(spans[None], probabilities[:, None, :],
                                 probabilities.new_zeros(())).amax(dim=-1)  # (Q, C)
            scores = scores.cpu().numpy()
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

    def evaluate(self, data: Any = None, *, split: str = "val", conf: float | None = None,
                 batch_size: int | None = None, verbose: bool = True,
                 protocol: str = "lofop", workers: int | None = None) -> Any:
        """Score zero-shot on ``data``, prompting with its class names.

        Same arguments and result as :meth:`DetrModel.evaluate`. The
        dataset's class names become the text prompts (and stay the model's
        vocabulary afterwards).
        """
        from lofop.data import Dataset
        from lofop.models.adapter_training import dataset_class_names, evaluate_adapter

        if data is None:
            raise LofopError("evaluate() needs data= (a Dataset, hub name or data: YAML)")
        if not isinstance(data, Dataset):
            from lofop.sdk import _load_split

            data = _load_split(data, split)
        self._set_text_prompts(dataset_class_names(data))
        return evaluate_adapter(self, data, conf=conf, verbose=verbose, protocol=protocol,
                                workers=workers)

    def train(self, data: Any = None, **kwargs: Any) -> Any:
        raise LofopError(
            f"{self.label} runs zero-shot from text prompts; LOFOP does not fine-tune it. "
            "Name the classes with predict(..., text_prompts=[...]), or train a LOFOP "
            "detector (LOFOP('lofop-s'), LOFOP('lf-detr-s')) on your data",
        )

    def export(self, path: str | Path | None = None, **kwargs: Any) -> Path:
        raise LofopError(
            f"{self.label} takes text as well as pixels, so it has no fixed-class "
            "export graph; run it with LOFOP(...) in Python. To deploy, train a LOFOP "
            "detector on the classes and export that",
        )

    def summary(self) -> str:
        parameters = sum(p.numel() for p in self.hf_model.parameters())
        prompts = ", ".join(self.class_names) if self.class_names else "none yet"
        text = (f"{self.name} ({self.label}, transformers {type(self.hf_model).__name__}): "
                f"{parameters:,} parameters, open-vocabulary (prompts: {prompts}), "
                f"licence {self.spec.license}")
        print(text)
        return text


def _prompt_phrases(prompts: Any) -> list[str]:
    """``prompts`` as a list of distinct phrases.

    A string holds one phrase, or several separated by ``"."``
    (``"helmet. safety vest"``); a list holds one phrase per item.
    """
    items = prompts.split(".") if isinstance(prompts, str) else list(prompts)
    phrases: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise LofopError("text_prompts takes strings", context={"got": repr(item)})
        phrase = " ".join(item.replace(".", " ").split())
        if phrase and phrase not in phrases:
            phrases.append(phrase)
    if not phrases:
        raise LofopError("text_prompts is empty: name at least one thing to detect")
    return phrases
