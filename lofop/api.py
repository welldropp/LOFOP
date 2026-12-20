"""``LOFOP``: one entry point for every LOFOP model, trained or exported.

``LOFOP(...)`` opens whatever it is given and returns a model with the same
inference interface either way:

* a variant name (``"lofop-s"``), a config YAML, a ``.pt`` checkpoint or a
  built model module opens it in **PyTorch** (:class:`lofop.Detector`; the
  RT-DETR / RF-DETR / D-FINE / DEIMv2 and OCR names open their own PyTorch
  adapters) -- train, evaluate, export, predict, track, and move or speed it
  up with ``.to(device)``, ``.cuda()``, ``.cpu()``, ``.half()``, ``.float()``,
  ``.compile()`` and ``.eval()``. This is the default path;
* only an exported ``.onnx`` file opens an :class:`OnnxModel` on the
  torch-free runtime (:mod:`lofop.runtime`) -- predict and track, with no
  PyTorch installed.

Both are subclasses of :class:`LOFOP`, share this module's ``predict`` /
``track`` implementation, and return :class:`~lofop.deploy.postprocess.Results`::

    from lofop import LOFOP

    model = LOFOP("runs/train/best.pt")          # or "model.onnx", or "s"
    for result in model.predict("photos/", stream=True, conf={"person": 0.5}):
        print(result.names, result.scores, result.speed)
        result.save(f"out/{len(result)}.jpg")

This module is torch-free: it imports :mod:`lofop.sdk` only when a PyTorch
model is requested.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Union

from lofop.core.events import EventBus
from lofop.core.exceptions import EventError, LofopError
from lofop.deploy.postprocess import Results, write_new_image
from lofop.runtime.sources import iter_sources

__all__ = ["LOFOP", "ModelEvents", "OnnxModel", "PREDICT_EVENTS"]

# Per-class thresholds: a class name or index mapped to its minimum score.
ConfSpec = Union[float, Mapping[Union[str, int], float], None]
# Classes to keep: one class name or index, or several.
ClassSpec = Union[str, int, Iterable[Union[str, int]], None]

# Events every model emits on its EventBus while predicting (training adds
# the Trainer's: train.start, train.epoch_end, checkpoint.saved, ...).
PREDICT_EVENTS = ("predict.start", "predict.result", "predict.end")

_TORCH_ONLY = "needs a PyTorch model; this one runs an exported file on the torch-free runtime"
_DEVICE_HINT = (
    "an exported model picks its device when it is opened: "
    "LOFOP(path, device='cuda') or providers=[...]"
)
_PRECISION_HINT = (
    "an exported model's precision is fixed at export: "
    "export it with half=True (TensorRT, OpenVINO) for FP16"
)


class LOFOP:
    """Open a LOFOP model -- PyTorch or exported -- behind one interface.

    Args:
        model: A variant name, model config YAML, ``.pt`` checkpoint, or an
            exported ``.onnx`` file. See :class:`lofop.Detector` and
            :class:`OnnxModel` for the options each accepts.
        **kwargs: Passed to the model class chosen for ``model``.

    ``LOFOP(...)`` returns an instance of :class:`lofop.Detector` or
    :class:`OnnxModel`; both are instances of ``LOFOP``.
    """

    class_names: list[str]
    events: EventBus

    def __new__(cls, *args: Any, **kwargs: Any) -> LOFOP:
        if cls is not LOFOP:
            return super().__new__(cls)
        model = args[0] if args else kwargs.get("model", "lofop-s")
        return super().__new__(_model_class(model))

    # -- subclass contract -------------------------------------------------------

    def _infer(self, image: Any, score_threshold: float) -> Results:
        """Run the model on one image; ``score_threshold`` is the decode cut."""
        raise NotImplementedError

    @property
    def default_conf(self) -> float:
        """The confidence threshold used when ``predict`` is given none."""
        raise NotImplementedError

    def _init_events(self) -> None:
        self.events = ModelEvents()

    # -- inference ---------------------------------------------------------------

    def predict(
        self,
        source: Any,
        *,
        conf: ConfSpec = None,
        score_threshold: float | None = None,
        stream: bool = False,
        save: bool = False,
        save_dir: str | Path = "runs/predict",
        show: bool = False,
        classes: ClassSpec = None,
        vid_stride: int = 1,
        show_labels: bool = True,
        show_conf: bool = True,
        text_prompts: str | Sequence[str] | None = None,
    ) -> list[Results] | Iterator[Results]:
        """Detect objects; boxes come back in each image's own pixels.

        Args:
            source: An image path, directory, glob pattern, video file or
                stream URL, PIL image, array or tensor (a 4-D batch counts as
                its images), or a list/iterator of these. See
                :func:`lofop.runtime.sources.iter_sources`.
            conf: Confidence threshold: one float for every class, or a
                mapping from class name (or index) to threshold, e.g.
                ``{"person": 0.5, "car": 0.3}``; classes left out use
                ``score_threshold`` (or the model's default).
            score_threshold: The single threshold, as in earlier releases;
                with a ``conf`` mapping it is the default for unlisted classes.
            stream: Return a generator that runs one image at a time (memory
                stays flat over long videos and large folders) instead of a
                list.
            save: Draw each result on its image and write it under
                ``save_dir``; the path is set as ``result.save_path``. Files
                are named after the source and never overwrite existing ones.
            save_dir: Output directory, created when missing.
            show: Draw each result in a live OpenCV window; press ``q`` or
                ``Esc`` (or close the window) to stop -- the results so far
                are returned. Needs OpenCV's GUI build
                (``pip install opencv-python``) and a display.
            classes: Keep only these classes: a class name or index, or a
                list of them (``classes=["person", "car"]``, ``classes=0``).
            vid_stride: Run on every n-th frame of video files, streams and
                cameras (images are never skipped).
            show_labels: Put class names in drawn captions.
            show_conf: Put scores in drawn captions.
            text_prompts: Open-vocabulary models only (``grounding-dino-tiny``,
                ``grounding-dino-base``): the things to detect, as a phrase or
                a list of phrases (``["helmet", "safety vest"]``). They become
                the result's class names, in order, and stay the model's
                vocabulary for later calls until new prompts replace them.
                Fixed-class models refuse prompts.

        Returns:
            A list with one :class:`~lofop.deploy.postprocess.Results` per
            image -- or, with ``stream=True``, a generator of them.

        A real-time loop over a camera::

            for result in model.predict(0, stream=True, show=True, classes="person"):
                print(len(result), result.speed)
        """
        if text_prompts is not None:
            self._set_text_prompts(text_prompts)
        base, per_class, default = self._resolve_conf(conf, score_threshold)
        keep = self._resolve_classes(classes)
        if int(vid_stride) < 1:
            raise LofopError("vid_stride must be at least 1", context={"got": vid_stride})
        results = self._stream(
            source, base, per_class, default,
            save_dir=Path(save_dir) if save else None,
            show=show, keep=keep, vid_stride=int(vid_stride),
            show_labels=show_labels, show_conf=show_conf,
        )
        return results if stream else list(results)

    __call__ = predict

    def _set_text_prompts(self, prompts: str | Sequence[str]) -> None:
        """Use ``prompts`` as the classes to detect (open-vocabulary models)."""
        raise LofopError(
            "text_prompts needs an open-vocabulary model; this model detects a fixed "
            "set of classes. Use LOFOP('grounding-dino-tiny') or "
            "LOFOP('grounding-dino-base') for text-prompted detection",
            context={"model": type(self).__name__},
        )

    def _stream(
        self,
        source: Any,
        base: float,
        per_class: dict[int, float] | None,
        default: float,
        *,
        save_dir: Path | None,
        show: bool = False,
        keep: frozenset[int] | None = None,
        vid_stride: int = 1,
        show_labels: bool,
        show_conf: bool,
    ) -> Iterator[Results]:
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
        viewer = _open_viewer() if show else None
        self.events.emit("predict.start", model=self)
        count = 0
        try:
            for index, (image, name) in enumerate(iter_sources(source, vid_stride=vid_stride)):
                result = self._infer(image, base)
                if name is not None and result.source is None:
                    result = replace(result, source=name)
                if per_class:
                    result = result.filter_by_class(per_class, default)
                if keep is not None:
                    result = _keep_classes(result, keep)
                if save_dir is not None:
                    path = _save_rendered(
                        result, image, name, index, save_dir,
                        show_labels=show_labels, show_conf=show_conf,
                    )
                    result = replace(result, save_path=path)
                carry_on = viewer is None or viewer.show(_render(
                    result, image, show_labels=show_labels, show_conf=show_conf))
                self.events.emit("predict.result", result=result, index=index)
                count += 1
                yield result
                if not carry_on:
                    break
        finally:
            if viewer is not None:
                viewer.close()
        self.events.emit("predict.end", count=count)

    def _resolve_conf(
        self, conf: ConfSpec, score_threshold: float | None
    ) -> tuple[float, dict[int, float] | None, float]:
        """``(decode threshold, per-class thresholds, default threshold)``."""
        if conf is not None and not isinstance(conf, Mapping):
            if score_threshold is not None:
                raise LofopError("Pass conf or score_threshold, not both")
            score_threshold = conf
            conf = None
        default = self.default_conf if score_threshold is None else float(score_threshold)
        _check_threshold("conf", default)
        if not conf:
            return default, None, default
        per_class: dict[int, float] = {}
        for key, value in conf.items():
            label = self._class_index(key)
            _check_threshold(f"conf[{key!r}]", float(value))
            per_class[label] = float(value)
        # Decode at the lowest threshold any class needs, then filter: greedy
        # class-aware NMS never lets a low-scoring box suppress a higher one,
        # so this equals decoding each class at its own threshold.
        return min(default, *per_class.values()), per_class, default

    def _class_index(self, key: str | int, argument: str = "conf") -> int:
        names = list(self.class_names or [])
        if isinstance(key, int) and not isinstance(key, bool):
            return key
        if key in names:
            return names.index(key)
        raise LofopError(
            f"Unknown class {key!r} in {argument}",
            context={"classes": names or "this model has no class names; use indices"},
        )

    def _resolve_classes(self, classes: ClassSpec) -> frozenset[int] | None:
        """The class indices ``classes`` names, or ``None`` to keep every class."""
        if classes is None:
            return None
        items = [classes] if isinstance(classes, (str, int)) else list(classes)
        if not items:
            raise LofopError("classes is empty: name at least one class, or pass None")
        return frozenset(self._class_index(item, "classes") for item in items)

    def track(
        self,
        source: Any,
        *,
        conf: ConfSpec = None,
        score_threshold: float | None = 0.1,
        strong_threshold: float = 0.5,
        weak_threshold: float = 0.1,
        max_cost: float = 0.8,
        grace_frames: int = 30,
        confirm_after: int = 3,
        class_aware: bool = True,
        tracker: Any = None,
        show: bool = False,
        classes: ClassSpec = None,
        vid_stride: int = 1,
    ) -> Iterator[Results]:
        """Detect and track objects across a sequence of frames.

        Runs :meth:`predict` frame by frame and feeds each result to
        :class:`~lofop.tracking.LofopTracker`, which assigns persistent
        identities using a Kalman motion model and IoU association on
        LOFOP's native kernel.

        Args:
            source: Frames: a video file or stream (needs OpenCV), a folder
                or list of images, or any iterable of decoded frames.
            conf: Optional per-class (or single) threshold, as in
                :meth:`predict`; overrides ``score_threshold``.
            score_threshold: Detection threshold for the underlying model.
                Defaults below ``strong_threshold`` on purpose: the tracker's
                weak tier needs the low-confidence tail to sustain tracks
                through occlusion, and discards it otherwise.
            strong_threshold: Detections at or above this can open new tracks.
            weak_threshold: Detections above this but below
                ``strong_threshold`` may only continue existing tracks.
            max_cost: Association ceiling as ``1 - IoU``.
            grace_frames: Frames a track survives unmatched before ending.
            confirm_after: Matching frames before a new track is reported.
            class_aware: Forbid associations across different classes.
            tracker: Optional preconfigured tracker; when given, the tuning
                arguments above are ignored.
            show: Draw each tracked frame in a live OpenCV window; ``q`` or
                ``Esc`` stops (see :meth:`predict`).
            classes: Track only these classes (names or indices).
            vid_stride: Track every n-th frame. Motion between kept frames
                is larger, so raise ``max_cost`` for big strides.

        Yields:
            One :class:`~lofop.deploy.postprocess.Results` per frame with
            ``tracker_ids`` populated, holding the confirmed tracks.

        Requires the tracking extra (``pip install "lofop[tracking]"``).
        """
        from lofop.tracking.supervision_bridge import tracks_to_detections
        from lofop.tracking.tracker import LofopTracker

        engine = tracker or LofopTracker(
            strong_threshold=strong_threshold,
            weak_threshold=weak_threshold,
            max_cost=max_cost,
            grace_frames=grace_frames,
            confirm_after=confirm_after,
            class_aware=class_aware,
        )
        options = {"stream": True, "classes": classes, "vid_stride": vid_stride}
        if isinstance(conf, Mapping):
            frames = self.predict(source, conf=conf, score_threshold=score_threshold, **options)
        else:
            threshold = conf if conf is not None else score_threshold
            frames = self.predict(source, score_threshold=threshold, **options)
        viewer = _open_viewer() if show else None
        try:
            for result in frames:
                tracks = engine.update(result.boxes, result.scores, result.labels)
                tracked = replace(
                    tracks_to_detections(tracks),
                    class_names=result.class_names, orig_shape=result.orig_shape,
                    speed=result.speed, orig_img=result.orig_img, source=result.source,
                )
                carry_on = viewer is None or viewer.show(
                    _render(tracked, None, show_labels=True, show_conf=True))
                yield tracked
                if not carry_on:
                    break
        finally:
            if viewer is not None:
                viewer.close()
            frames.close()

    # -- events --------------------------------------------------------------------

    def add_callback(self, event: str, callback: Callable[[Any], Any]) -> Callable[[Any], Any]:
        """Call ``callback(event)`` whenever this model emits ``event``.

        Prediction emits :data:`PREDICT_EVENTS`; training emits the
        :class:`~lofop.training.Trainer` events (``train.start``,
        ``train.epoch_end``, ``checkpoint.saved``, ``eval.end``,
        ``train.end``, ...). The handler receives an
        :class:`~lofop.core.events.Event`; ``event["result"]``,
        ``event["epoch"]`` and so on hold the payload. Returns ``callback``.
        """
        if not callable(callback):
            raise LofopError("add_callback needs a callable", context={"event": event})
        self.events.subscribe(event, callback)
        return callback

    # -- naming ----------------------------------------------------------------------

    @property
    def names(self) -> dict[int, str]:
        """Class names by index (empty when the model has none)."""
        return dict(enumerate(self.class_names or []))

    # -- PyTorch-only operations ---------------------------------------------------

    def train(self, *args: Any, **kwargs: Any) -> Any:
        """Train the model (PyTorch models only)."""
        raise LofopError(f"train() {_TORCH_ONLY}")

    def evaluate(self, *args: Any, **kwargs: Any) -> Any:
        """Evaluate on a dataset (PyTorch models only)."""
        raise LofopError(f"evaluate() {_TORCH_ONLY}")

    def export(self, *args: Any, **kwargs: Any) -> Path:
        """Export to a deployment format (PyTorch models only)."""
        raise LofopError(f"export() {_TORCH_ONLY}")

    def fuse(self) -> LOFOP:
        """Fold BatchNorm into convolutions (PyTorch models only)."""
        raise LofopError(f"fuse() {_TORCH_ONLY}")

    def summary(self, *args: Any, **kwargs: Any) -> str:
        """Print and return a summary of the model."""
        raise NotImplementedError

    # -- device and precision (PyTorch models) ----------------------------------------
    #
    # Each returns ``self`` so calls chain: ``LOFOP("lofop-s").cuda().half().eval()``.
    # PyTorch models override them; an exported model explains what to do instead.

    def to(self, device: Any) -> LOFOP:
        """Move the model to ``device`` (``"cpu"``, ``"cuda"``, ``"cuda:1"``, ...)."""
        raise LofopError(f"to() {_TORCH_ONLY}; {_DEVICE_HINT}", context={"device": str(device)})

    def cuda(self, index: int | None = None) -> LOFOP:
        """Move the model to a CUDA GPU (``index`` picks one; default: the current)."""
        raise LofopError(f"cuda() {_TORCH_ONLY}; {_DEVICE_HINT}")

    def cpu(self) -> LOFOP:
        """Move the model to the CPU."""
        raise LofopError(f"cpu() {_TORCH_ONLY}; {_DEVICE_HINT}")

    def half(self) -> LOFOP:
        """Run in FP16: half the memory, and faster on GPUs with FP16 units."""
        raise LofopError(f"half() {_TORCH_ONLY}; {_PRECISION_HINT}")

    def float(self) -> LOFOP:
        """Run in FP32 (the default precision)."""
        raise LofopError(f"float() {_TORCH_ONLY}; {_PRECISION_HINT}")

    def compile(self, **kwargs: Any) -> LOFOP:
        """Compile the network with ``torch.compile`` for faster repeated inference.

        PyTorch models only; ``kwargs`` go to ``torch.compile``. An exported
        model is already optimized by its runtime.
        """
        raise LofopError(
            f"compile() is not offered for {type(self).__name__}: it compiles the "
            "PyTorch detection models (LOFOP-Detect with its segmentation and pose "
            "variants, LF-DETR, RT-DETR, D-FINE, DEIMv2); an exported model is "
            "optimized by its runtime (ONNX Runtime graph optimizations, TensorRT)"
        )

    def eval(self) -> LOFOP:
        """Put the model in inference mode (BatchNorm statistics frozen, no dropout).

        Models are already in inference mode after loading, training and
        export; this is for chaining and for models you modified by hand.
        """
        raise LofopError(f"eval() {_TORCH_ONLY}; exported models always run in inference mode")


class ModelEvents(EventBus):
    """A model's own event bus that also forwards every event to a parent bus.

    Callbacks added with :meth:`LOFOP.add_callback` live here, so they fire
    only for their model; everything emitted is then delivered to the
    framework bus (:data:`lofop.registries.EVENTS` by default) as well, so
    framework-wide subscribers -- run tracking, TensorBoard -- keep seeing
    every model's training.
    """

    def __init__(self, parent: EventBus | None = None) -> None:
        super().__init__()
        if parent is None:
            from lofop.registries import EVENTS

            parent = EVENTS
        self.parent = parent

    def emit(
        self, topic: str, *, raise_errors: bool = False, **payload: Any
    ) -> list[tuple[str, Exception]]:
        failures = super().emit(topic, **payload)
        failures += self.parent.emit(topic, **payload)
        if failures and raise_errors:
            raise EventError(
                f"{len(failures)} handler(s) failed for topic {topic!r}",
                failures=failures, context={"topic": topic},
            )
        return failures

    def listeners(self, topic: str) -> list:
        """This bus's subscribers for ``topic``, then the parent bus's."""
        return super().listeners(topic) + self.parent.listeners(topic)


class OnnxModel(LOFOP):
    """An exported ``.onnx`` LOFOP model, run on the torch-free runtime.

    Returned by ``LOFOP("model.onnx")``. Wraps :class:`lofop.runtime.Detector`
    -- the same letterbox, decode and NMS kernels as the C++ SDK -- behind
    the :class:`LOFOP` interface.

    Args:
        model: Path to the ``.onnx`` file.
        score_threshold: Default confidence threshold.
        nms_iou: IoU threshold for class-aware NMS.
        max_detections: Cap on detections per image (default: the export's
            own, else 300).
        class_names: Class names; defaults to those the export stored.
        image_size: Input side; read from the graph when fixed.
        device: ``"cpu"`` or ``"cuda"``; picks ONNX Runtime providers.
        providers: Explicit ONNX Runtime providers (overrides ``device``).
        nms_mode: ``"greedy"`` (default) or ``"soft"``.
        **runtime_kwargs: Further :class:`lofop.runtime.Detector` options.
    """

    def __init__(
        self,
        model: str | Path,
        *,
        score_threshold: float = 0.25,
        nms_iou: float = 0.6,
        max_detections: int | None = None,
        class_names: list[str] | None = None,
        image_size: int | None = None,
        device: str | None = None,
        providers: list[str] | None = None,
        nms_mode: str | None = None,
        **runtime_kwargs: Any,
    ) -> None:
        from lofop.runtime.detector import Detector as RuntimeDetector
        from lofop.weights import resolve_weights

        model = resolve_weights(model) or model  # "lofop-n.onnx": cache, then hub
        if nms_mode not in (None, "greedy", "soft"):
            raise LofopError(
                "Exported models support nms_mode 'greedy' or 'soft'",
                context={"got": nms_mode},
            )
        if providers is None and device is not None:
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if str(device).startswith("cuda") else ["CPUExecutionProvider"]
            )
        self.runtime = RuntimeDetector(
            model, score_threshold=score_threshold, nms_iou=nms_iou,
            max_detections=max_detections, class_names=class_names,
            image_size=image_size, providers=providers,
            soft_nms=nms_mode == "soft", **runtime_kwargs,
        )
        self.model_path = self.runtime.model_path
        self.class_names = self.runtime.class_names or []
        self._init_events()

    @property
    def default_conf(self) -> float:
        return self.runtime.score_threshold

    @property
    def image_size(self) -> int:
        """Input side length the model runs at."""
        return self.runtime.image_size

    def _infer(self, image: Any, score_threshold: float) -> Results:
        return self.runtime.predict_results(image, score_threshold=score_threshold)

    def summary(self, *, ascii: bool | None = None) -> str:
        """Print and return the graph's inputs, outputs and parameters, laid out like Keras 3.

        Torch-free. One row per graph input and output, with the batch axis
        written ``None``; the footer counts the stored weights (constants in
        an exported graph, so none are trainable) and their size at FP16 and
        INT8. ``ascii`` as in :meth:`lofop.Detector.summary`.
        """
        from lofop.core.table import format_bytes, render_summary_table, stream_supports_unicode

        session = self.runtime._session
        rows = [
            [f"{value.name} ({kind})", _onnx_shape(value.shape), "0"]
            for kind, values in (("Input", session.get_inputs()),
                                 ("Output", session.get_outputs()))
            for value in values
        ]
        parameters, opset, weight_bytes = _onnx_parameters(self.model_path)
        providers = list(self.runtime.providers)
        device = "cuda" if any("CUDA" in p or "Tensorrt" in p for p in providers) else "cpu"
        size = self.image_size
        title = (f'Model: "{self.model_path.name}" ({self.runtime.task}, input: (1, 3, {size}, '
                 f'{size}), device: {device}, graph: {self.runtime.output_format})')
        file_size = format_bytes(self.model_path.stat().st_size)
        if parameters is None:
            footer = [f"Total params: unknown (install onnx to count them) | file {file_size}"]
        else:
            footer = [
                f"Total params: {parameters:,} ({format_bytes(weight_bytes)})",
                "Trainable params: 0 (0.00 B)",
                f"Non-trainable params: {parameters:,} ({format_bytes(weight_bytes)})",
                f"Compute: not measured for ONNX graphs | Edge Size: "
                f"{format_bytes(parameters * 2)} (FP16) / {format_bytes(parameters)} (INT8)",
            ]
        classes = len(self.class_names) or "unknown"
        footer.append(f"Classes: {classes} | Opset: {opset or 'unknown'} | File: {file_size} | "
                      f"Providers: {', '.join(providers)}")
        plain = (not stream_supports_unicode()) if ascii is None else ascii
        text = render_summary_table(title, rows, footer, ascii=plain)
        print(text)
        return text

    def __repr__(self) -> str:
        return (
            f"OnnxModel(model={self.model_path.name!r}, classes={len(self.class_names)}, "
            f"image_size={self.image_size}, providers={self.runtime.providers})"
        )


# Export formats that run in their own runtime, not through LOFOP(...).
_RUNTIME_ONLY_SUFFIXES = {
    ".xml": "OpenVINO (openvino.Core().read_model)",
    ".tflite": "LiteRT (ai_edge_litert.interpreter.Interpreter)",
    ".torchscript": "LibTorch / torch.jit.load",
}


def _model_class(model: Any) -> type[LOFOP]:
    """The LOFOP subclass that opens ``model``.

    Only name checks run here: an existing ``.onnx`` file opens on the
    torch-free runtime without importing torch, and the RT-DETR / RF-DETR
    adapters (and their libraries) load only when one of them is named.
    """
    from lofop.zoo import adapter_spec, is_adapter_name

    if isinstance(model, (str, Path)):
        path = Path(str(model))
        suffix = path.suffix.lower()
        if suffix == ".onnx":
            # An OCR export is a detector with its recognizer beside it.
            if path.with_name(f"{path.stem}.rec.onnx").is_file():
                from lofop.ocr import OCROnnxModel, is_ocr_onnx

                if is_ocr_onnx(path):
                    return OCROnnxModel
            # A variant name ("lofop-n.onnx") resolves to hub weights there.
            return OnnxModel
        if suffix == ".pt" and path.is_file():
            from lofop.ocr import is_ocr_checkpoint

            if is_ocr_checkpoint(path):
                from lofop.models.ocr import LofopOCRModel

                return LofopOCRModel
        if suffix in (".engine", ".plan", ".trt"):
            raise LofopError(
                "Running TensorRT engines from Python is not supported yet; "
                "load the .onnx export (ONNX Runtime's TensorRT provider gives "
                "TensorRT speed: providers=['TensorrtExecutionProvider', "
                "'CUDAExecutionProvider'])",
                context={"model": str(model)},
            )
        if suffix in _RUNTIME_ONLY_SUFFIXES:
            runtime = _RUNTIME_ONLY_SUFFIXES[suffix]
            raise LofopError(
                f"LOFOP(...) opens .pt checkpoints and .onnx exports; a {suffix} file runs "
                f"in {runtime}. Open the .onnx export of the same model with LOFOP(...), or "
                f"load this file with {runtime}",
                context={"model": str(model)},
            )
        from lofop.ocr import is_ocr_name, ocr_class

        if is_ocr_name(str(model)):
            return ocr_class(str(model))
        if is_adapter_name(str(model)):
            spec = adapter_spec(str(model))  # licence guardrail, before any import
            from lofop.models.adapters import adapter_class

            return adapter_class(spec)
    from lofop.sdk import Detector

    return Detector


def _check_threshold(name: str, value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise LofopError(f"{name} must be in [0, 1]", context={"got": value})


def _open_viewer() -> Any:
    from lofop.runtime.display import Viewer

    return Viewer("LOFOP")


def _keep_classes(result: Results, keep: frozenset[int]) -> Results:
    """``result`` restricted to detections whose label is in ``keep``."""
    indices = [i for i, label in enumerate(result.labels) if int(label) in keep]
    return result if len(indices) == len(result) else result.select(indices)


def _render(result: Results, image: Any, *, show_labels: bool, show_conf: bool) -> Any:
    """``result`` drawn on its own image (or on ``image`` when it holds none)."""
    return result.plot(
        image if result.orig_img is None else None,
        show_labels=show_labels, show_conf=show_conf,
    )


def _save_rendered(
    result: Results,
    image: Any,
    name: str | None,
    index: int,
    directory: Path,
    *,
    show_labels: bool,
    show_conf: bool,
) -> Path:
    """Draw ``result`` on its image and write it without overwriting anything."""
    rendered = _render(result, image, show_labels=show_labels, show_conf=show_conf)
    label = name or getattr(image, "filename", "") or ""
    stem = Path(label).stem if label else f"image_{index}"
    suffix = ".jpg" if Path(str(label)).suffix.lower() in (".jpg", ".jpeg") else ".png"
    return write_new_image(rendered, directory, stem, suffix)


def _onnx_parameters(path: Path) -> tuple[int | None, int | None, int]:
    """Weight count, opset and weight bytes of an ONNX file; ``(None, None, 0)`` without onnx."""
    try:
        import onnx
        from onnx import helper
    except ModuleNotFoundError:
        return None, None, 0
    proto = onnx.load(str(path), load_external_data=False)
    total = 0
    size = 0
    for tensor in proto.graph.initializer:
        count = 1
        for dim in tensor.dims:
            count *= dim
        total += count
        try:
            size += count * helper.tensor_dtype_to_np_dtype(tensor.data_type).itemsize
        except (KeyError, TypeError, ValueError):
            size += count * 4
    opset = max((entry.version for entry in proto.opset_import if entry.domain in ("", "ai.onnx")),
                default=None)
    return total, opset, size


def _onnx_shape(shape: Any) -> str:
    """``[1, 3, 640, 640]`` or ``["batch", 3, ...]`` -> ``"(None, 3, 640, 640)"``."""
    dims = [str(d) if isinstance(d, int) else (d or "?") for d in shape]
    if dims and (dims[0] == "1" or not dims[0].isdigit()):
        dims[0] = "None"
    return "(" + ", ".join(dims) + ("," if len(dims) == 1 else "") + ")"
