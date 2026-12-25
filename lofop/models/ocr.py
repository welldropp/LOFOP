"""PyTorch OCR models behind ``LOFOP(...)``: native LofopOCR, docTR and TrOCR.

See :mod:`lofop.ocr` for the shared interface, the model list and the data
format; the torch-free PP-OCR adapter and exported models live there too.

* :class:`LofopOCRModel` -- ``lofop-ocr-n`` / ``lofop-ocr-s``
  (:class:`~lofop.models.ocr_net.LofopOCR`): train, evaluate, predict and
  export (ONNX, OpenVINO, TorchScript, LiteRT) with LOFOP's own
  code. Checkpoints (``best.pt``) reopen with ``LOFOP("best.pt")``.
* :class:`DocTRModel` -- ``doctr-mobile`` / ``doctr-resnet50`` through the
  optional ``python-doctr`` (Apache-2.0).
* :class:`TrOCRModel` -- ``trocr-small`` / ``trocr-base`` through
  ``transformers`` (MIT). TrOCR reads one text line per image; give it a
  ``detector=`` (any OCR model) to read whole pages.
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from lofop.capabilities import check_training
from lofop.core.device import resolve_device
from lofop.core.exceptions import LofopError, ModelError, missing_dependency
from lofop.core.logging import get_logger
from lofop.hub_revisions import hub_options
from lofop.ocr import (
    CHECKPOINT_MARKER,
    IGNORE_TEXT,
    OCRModel,
    ocr_contract,
    ocr_spec,
    onnx_pair_to_openvino,
    write_onnx_metadata,
)
from lofop.runtime.ocr import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    DetectionSettings,
    OCREngine,
    RecognitionSettings,
)
from lofop.version import __version__

__all__ = ["DocTRModel", "LofopOCRModel", "TrOCRModel", "OCR_CONFIG_DIR"]

logger = get_logger(__name__)

OCR_CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "ocr"
_LINE_MEAN = (0.5, 0.5, 0.5)
_LINE_STD = (0.5, 0.5, 0.5)
_EXPORT_FORMATS = ("onnx", "openvino", "litert", "torch_export", "torchscript")


def _resolve_device(model: Any, device: Any) -> torch.device:
    from lofop.models.adapter_training import resolve_device

    return resolve_device(model, device)


# -- native LofopOCR -----------------------------------------------------------------


class _TorchEngine(OCREngine):
    """The shared OCR pipeline around a :class:`LofopOCR` network."""

    def __init__(self, owner: LofopOCRModel) -> None:
        self.owner = owner
        network = owner.network
        self.detection = DetectionSettings(limit_side_len=network.image_size, limit_type="max",
                                           mean=IMAGENET_MEAN, std=IMAGENET_STD)
        self.recognition = RecognitionSettings(
            charset=["<blank>", *network.charset], blank=0, height=network.line_height,
            max_width=network.max_line_width, min_width=network.line_height,
            mean=_LINE_MEAN, std=_LINE_STD, output="logits", batch_size=16,
        )
        self.text_score = owner.text_score

    @torch.no_grad()
    def detect_map(self, tensor: Any) -> Any:
        network = self.owner.network
        images = torch.from_numpy(tensor).to(self.owner.device)
        return network.detect(images)["probability"][0, 0].float().cpu().numpy()

    @torch.no_grad()
    def recognize(self, batch: Any) -> Any:
        lines = torch.from_numpy(batch).to(self.owner.device)
        return self.owner.network.recognize(lines).float().cpu().numpy()


class LofopOCRModel(OCRModel):
    """LOFOP's own OCR model (see :mod:`lofop.models.ocr_net`).

    Args:
        model: ``"lofop-ocr-n"``, ``"lofop-ocr-s"``, an OCR config YAML, or a
            checkpoint saved by :meth:`train` / :meth:`save`.
        weights: A checkpoint whose weights (and charset) to load.
        device: ``"cpu"``, ``"cuda"``...; CUDA when available by default.
        text_score: Lines read with lower confidence are dropped.
        charset: Override the symbols the recognizer reads (new model only).
        image_size: Override the detector's input size (longest side).
    """

    def __init__(self, model: str | Path = "lofop-ocr-n", *, weights: str | Path | None = None,
                 device: str | None = None, text_score: float = 0.5,
                 score_threshold: float | None = None, charset: str | list[str] | None = None,
                 image_size: int | None = None) -> None:
        import lofop.models  # noqa: F401  (registers the OCR network)
        from lofop.core.config import Config
        from lofop.registries import HUB

        checkpoint = None
        source = Path(str(model))
        if source.suffix.lower() == ".pt":
            checkpoint = _load_checkpoint(source)
            spec, self.name = checkpoint["config"], str(checkpoint.get("name", source.stem))
        else:
            if source.suffix.lower() in (".yaml", ".yml"):
                path, self.name = source, source.stem
            else:
                self.name = ocr_spec(str(model)).name
                path = OCR_CONFIG_DIR / f"{self.name}.yaml"
            spec = Config.load(path).model.to_dict()
        if weights is not None:
            checkpoint = _load_checkpoint(Path(weights))
        spec = dict(spec)
        if checkpoint is not None:
            spec["charset"] = list(checkpoint["charset"])
        elif charset is not None:
            spec["charset"] = list(charset)
        if image_size is not None:
            spec["image_size"] = int(image_size)
        self.config = spec
        self.network = HUB.build(spec)
        if checkpoint is not None:
            self.network.load_state_dict(checkpoint["state_dict"])
        self.device = resolve_device(device)
        self.network.to(self.device).eval()
        self._setup(score_threshold if score_threshold is not None else text_score)
        self.engine = _TorchEngine(self)

    # -- device -----------------------------------------------------------------------

    def to(self, device: Any) -> LofopOCRModel:
        target = resolve_device(device)
        self.network.to(target)
        self.device = target
        return self

    def cuda(self, index: int | None = None) -> LofopOCRModel:
        return self.to("cuda" if index is None else f"cuda:{int(index)}")

    def cpu(self) -> LofopOCRModel:
        return self.to("cpu")

    def eval(self) -> LofopOCRModel:
        self.network.eval()
        return self

    @property
    def charset(self) -> list[str]:
        return list(self.network.charset)

    # -- checkpoints ------------------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write a checkpoint that ``LOFOP(path)`` reopens."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        config = dict(self.config)
        config["charset"] = list(self.network.charset)
        torch.save({
            "format": CHECKPOINT_MARKER, "task": "ocr", "name": self.name, "config": config,
            "charset": list(self.network.charset), "state_dict": self.network.state_dict(),
            "lofop_version": __version__,
        }, target)
        return target

    def summary(self, *args: Any, **kwargs: Any) -> str:
        detector = sum(p.numel() for n, p in self.network.named_parameters()
                       if not n.startswith("recognizer."))
        recognizer = sum(p.numel() for p in self.network.recognizer.parameters())
        text = (f"{self.name} (LofopOCR): detector {detector:,} + recognizer {recognizer:,} "
                f"parameters, {len(self.network.charset)} symbols, detector input "
                f"{self.network.image_size}, line height {self.network.line_height}")
        print(text)
        return text

    # -- training ---------------------------------------------------------------------

    def train(
        self,
        data: Any = None,
        *,
        epochs: int = 100,
        imgsz: int | None = None,
        batch: int | None = None,
        batch_size: int = 8,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        workers: int = 4,
        device: Any = None,
        amp: bool = True,
        project: str | Path = "runs/ocr",
        name: str | None = None,
        output_dir: str | Path | None = None,
        patience: int = 0,
        seed: int = 0,
        train_data: Any = None,
        val_data: Any = None,
        max_lines: int = 64,
        freeze_detector: bool = False,
        freeze_recognizer: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Train detector and recognizer together on an OCR dataset::

            ocr = LOFOP("lofop-ocr-n")
            ocr.train(data="receipts.yaml", epochs=100, imgsz=640, batch=8)

        ``data`` is a dataset-hub name or ``data:`` YAML / mapping, or pass
        :class:`~lofop.data.Dataset` objects as ``train_data`` /
        ``val_data``; boxes carry their text in ``attributes["text"]``. Each
        batch trains the detector on whole images (DB loss) and the
        recognizer on up to ``max_lines`` of their line crops (CTC loss).
        Symbols the model does not know yet are added to its charset.
        Runs on CUDA with mixed precision; CPU needs ``device="cpu"``.

        Checkpoints ``best.pt`` / ``last.pt`` go to ``output_dir`` (default
        ``project/name``); afterwards this object holds the best weights.

        Returns:
            The best :class:`~lofop.training.ocr_metrics.OCRMetrics` on the
            val split, or ``None`` without one.
        """
        from lofop.models.adapter_training import load_splits

        check_training("LOFOP-OCR", kwargs, device)
        unknown = sorted(set(kwargs) - {"resume", "devices"})
        if unknown:
            raise LofopError(f"Unknown train() option(s) for {self.name}: {', '.join(unknown)}")
        batch_size = int(batch if batch is not None else batch_size)
        if epochs < 1 or batch_size < 1:
            raise LofopError("epochs and batch must be at least 1",
                             context={"epochs": epochs, "batch": batch_size})
        target = _resolve_device(self, device)
        train, val = load_splits(data, train_data, val_data)
        if imgsz is not None:
            if int(imgsz) % 32:
                raise LofopError("imgsz must be a multiple of 32", context={"imgsz": imgsz})
            self.network.image_size = int(imgsz)
            self.config["image_size"] = int(imgsz)
        symbols = sorted({c for s in train.samples for a in s.annotations
                          if isinstance(a.attributes.get("text"), str) and not a.is_crowd
                          and a.attributes["text"] != IGNORE_TEXT for c in a.attributes["text"]})
        added = self.network.extend_charset(symbols)
        if added:
            logger.info("%s: added %d symbols to the charset", self.name, added)
        run = name or f"{self.name}-{time.strftime('%Y%m%d-%H%M%S')}"
        output = Path(output_dir) if output_dir else Path(project) / run
        self._stop_requested = False
        try:
            return _train_lofop_ocr(
                self, train, val, epochs=int(epochs), batch_size=batch_size, lr=float(lr),
                weight_decay=float(weight_decay), workers=max(0, int(workers)), device=target,
                amp=bool(amp), output=output, patience=max(0, int(patience)), seed=int(seed),
                max_lines=max(1, int(max_lines)), freeze_detector=freeze_detector,
                freeze_recognizer=freeze_recognizer,
            )
        finally:
            self.network.eval()
            self.engine = _TorchEngine(self)

    # -- export -----------------------------------------------------------------------

    def export(
        self,
        path: str | Path | None = None,
        *,
        format: str | None = None,
        half: bool | None = None,
        int8: bool | None = None,
        dynamic: bool | None = None,
        image_size: int | None = None,
        opset: int = 17,
        verify: bool = True,
        **kwargs: Any,
    ) -> Path:
        """Export the detector and the recognizer as a pair.

        Formats: ``onnx`` (default; dynamic image and line sizes),
        ``openvino`` (``half``), ``torch_export``, ``torchscript`` and ``litert`` / ``tflite``
        (fixed sizes). The recognizer is written beside the detector as
        ``<name>.rec.<suffix>``; the detector's metadata (or
        ``<name>.lofop.json`` where the format has no metadata slot) records
        the OCR contract, so ``LOFOP("<name>.onnx")`` reads text with no
        torch import.
        """
        return export_lofop_ocr(self, path, format=format, half=bool(half), int8=bool(int8),
                                dynamic=dynamic, image_size=image_size, opset=opset,
                                verify=verify, **kwargs)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ModelError("OCR checkpoint not found", context={"path": str(path)})
    # weights_only=True: a checkpoint holds tensors and plain data only, so a
    # crafted file cannot run code while it is read.
    try:
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception as exc:  # pickle.UnpicklingError and friends
        raise ModelError(
            "Refused to load the OCR checkpoint: it holds objects other than tensors "
            "and plain data, so it is not a LOFOP OCR checkpoint",
            context={"path": str(path), "reason": str(exc).splitlines()[0][:200]},
        ) from exc
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != CHECKPOINT_MARKER:
        raise ModelError("Not a LOFOP OCR checkpoint", context={"path": str(path)})
    return checkpoint


# -- training data -------------------------------------------------------------------


class _OCRTrainData:
    """Images with DB maps, plus their line crops and labels."""

    def __init__(self, dataset: Any, network: Any, augment: bool) -> None:
        self.dataset = dataset
        self.samples = list(dataset.samples)
        self.size = network.image_size
        self.height = network.line_height
        self.max_width = network.max_line_width
        self.lookup = {c: i + 1 for i, c in enumerate(network.charset)}
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        import cv2
        import numpy as np

        from lofop.models.ocr_net import db_targets
        from lofop.runtime.ocr import as_array
        from lofop.training.ocr_metrics import line_crop

        sample = self.samples[index]
        image = as_array(str(self.dataset.image_path(sample)))
        height, width = image.shape[:2]
        sx, sy = width / max(sample.width, 1), height / max(sample.height, 1)
        polygons, ignore, lines, labels = [], [], [], []
        for annotation in sample.annotations:
            text = annotation.attributes.get("text")
            x1, y1, x2, y2 = (float(v) for v in annotation.bbox)
            if annotation.segmentation and len(annotation.segmentation[0]) >= 6:
                polygon = np.asarray(annotation.segmentation[0], np.float32).reshape(-1, 2)
            else:
                polygon = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            polygon = polygon * [sx, sy]
            unreadable = (annotation.is_crowd or not isinstance(text, str) or not text
                          or text == IGNORE_TEXT)
            polygons.append(polygon)
            ignore.append(unreadable)
            if unreadable:
                continue
            encoded = [self.lookup[c] for c in text if c in self.lookup]
            if not encoded:
                continue
            box = [float(polygon[:, 0].min()), float(polygon[:, 1].min()),
                   float(polygon[:, 0].max()), float(polygon[:, 1].max())]
            if self.augment:  # jitter the crop like an imperfect detector would
                pad_x, pad_y = 0.08 * (box[2] - box[0]), 0.15 * (box[3] - box[1])
                box = [box[0] + random.uniform(-pad_x, pad_x / 2),
                       box[1] + random.uniform(-pad_y, pad_y / 2),
                       box[2] + random.uniform(-pad_x / 2, pad_x),
                       box[3] + random.uniform(-pad_y / 2, pad_y)]
            box = [min(max(box[0], 0.0), width - 2), min(max(box[1], 0.0), height - 2),
                   min(max(box[2], box[0] + 1), width - 1), min(max(box[3], box[1] + 1),
                                                                height - 1)]
            crop = line_crop(image, box, None)
            line_width = max(self.height, min(self.max_width, int(math.ceil(
                self.height * crop.shape[1] / max(crop.shape[0], 1)))))
            line = cv2.resize(crop, (line_width, self.height), interpolation=cv2.INTER_LINEAR)
            line = (line.astype(np.float32) / 255.0 - 0.5) / 0.5
            lines.append(torch.from_numpy(line.transpose(2, 0, 1).copy()))
            labels.append(encoded)
        scale = self.size / max(height, width)
        if self.augment:
            scale *= random.uniform(0.75, 1.0)
        new_w, new_h = max(1, int(round(width * scale))), max(1, int(round(height * scale)))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.size, self.size, 3), np.float32)
        pixels = resized.astype(np.float32) / 255.0
        canvas[:new_h, :new_w] = (pixels - np.float32(IMAGENET_MEAN)) / np.float32(IMAGENET_STD)
        maps = db_targets([p * scale for p in polygons], ignore, self.size, self.size)
        maps[1, new_h:, :] = 0.0  # padding is not background evidence
        maps[1, :, new_w:] = 0.0
        return {"image": torch.from_numpy(canvas.transpose(2, 0, 1).copy()),
                "maps": torch.from_numpy(maps), "lines": lines, "labels": labels}


def _collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    lines = [line for item in items for line in item["lines"]]
    labels = [label for item in items for label in item["labels"]]
    batch: dict[str, Any] = {"images": torch.stack([item["image"] for item in items]),
                             "maps": torch.stack([item["maps"] for item in items])}
    if lines:
        width = max(line.shape[-1] for line in lines)
        padded = torch.zeros(len(lines), 3, lines[0].shape[1], width)
        for index, line in enumerate(lines):
            padded[index, :, :, : line.shape[-1]] = line
        batch["lines"] = padded
        batch["labels"] = torch.tensor([s for label in labels for s in label], dtype=torch.long)
        batch["lengths"] = torch.tensor([len(label) for label in labels], dtype=torch.long)
    return batch


def _fitness(metrics: Any) -> float:
    return (metrics.map50_95 + metrics.word_accuracy + metrics.e2e_f1) / 3.0


def _train_lofop_ocr(model: LofopOCRModel, train: Any, val: Any, *, epochs: int,
                     batch_size: int, lr: float, weight_decay: float, workers: int,
                     device: torch.device, amp: bool, output: Path, patience: int, seed: int,
                     max_lines: int, freeze_detector: bool, freeze_recognizer: bool) -> Any:
    from lofop.training.ocr_metrics import evaluate_ocr

    random.seed(seed)
    torch.manual_seed(seed)
    network = model.network.to(device)
    model.device = device
    for name, parameter in network.named_parameters():
        is_rec = name.startswith("recognizer.")
        parameter.requires_grad = not ((is_rec and freeze_recognizer)
                                       or (not is_rec and freeze_detector))
    cuda = device.type == "cuda"
    loader = torch.utils.data.DataLoader(
        _OCRTrainData(train, network, augment=True), batch_size=batch_size, shuffle=True,
        drop_last=len(train.samples) > batch_size, num_workers=workers, collate_fn=_collate,
        pin_memory=cuda, persistent_workers=workers > 0,
        **({"prefetch_factor": 2} if workers > 0 else {}),
    )
    parameters = [p for p in network.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)
    total = max(1, epochs * len(loader))
    warmup = min(300, max(1, total // 20))

    def schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    use_amp = amp and cuda
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    output.mkdir(parents=True, exist_ok=True)
    model.events.emit("train.start", epochs=epochs, device=str(device))
    best_value, best_metrics, stale, metrics = float("-inf"), None, 0, None
    for epoch in range(epochs):
        network.train()
        running, count, started = 0.0, 0, time.perf_counter()
        for index, batch in enumerate(loader):
            if model._stop_requested:
                break
            images = batch["images"].to(device, non_blocking=True)
            maps = batch["maps"].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                losses = {} if freeze_detector else network.detection_loss(images, maps)
                loss = losses.get("total", images.new_zeros(()))
                if "lines" in batch and not freeze_recognizer:
                    lines, labels, lengths = _subset(batch, max_lines)
                    rec = network.recognition_loss(lines.to(device), labels.to(device),
                                                   lengths.to(device))
                    losses["recognition"] = rec.detach()
                    loss = loss + rec
            if not loss.requires_grad:
                continue
            if not torch.isfinite(loss):
                raise LofopError("The OCR training loss became NaN/inf; lower lr=",
                                 context={"epoch": epoch, "batch": index})
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item()
            count += 1
            if model.events.listeners("train.batch_end"):
                model.events.emit("train.batch_end", epoch=epoch, batch=index,
                                  batches=len(loader), loss=loss.item(),
                                  losses={k: float(v) for k, v in losses.items()})
        network.eval()
        model.engine = _TorchEngine(model)
        epoch_loss = running / max(count, 1)
        metrics = evaluate_ocr(model, val, text_score=model.text_score, verbose=False) \
            if val is not None else None
        model.save(output / "last.pt")
        value = _fitness(metrics) if metrics is not None else -epoch_loss
        if value > best_value:
            best_value, best_metrics, stale = value, metrics, 0
            model.save(output / "best.pt")
            model.events.emit("checkpoint.saved", path=str(output / "best.pt"), epoch=epoch)
        else:
            stale += 1
        model.events.emit("train.epoch_end", epoch=epoch, loss=epoch_loss,
                          metrics=metrics.__dict__ if metrics else None)
        logger.info("epoch %d/%d  loss %.4f  %s(%.0fs)", epoch + 1, epochs, epoch_loss,
                    f"box mAP50 {metrics.map50:.3f}  word acc {metrics.word_accuracy:.3f}  "
                    f"CER {metrics.char_error_rate:.3f}  e2e F1 {metrics.e2e_f1:.3f}  "
                    if metrics else "", time.perf_counter() - started)
        if model._stop_requested:
            model.events.emit("train.stopped", epoch=epoch)
            break
        if patience and stale >= patience:
            model.events.emit("train.early_stop", epoch=epoch, best=best_value)
            break
    best_path = output / "best.pt"
    if best_path.is_file():
        network.load_state_dict(_load_checkpoint(best_path)["state_dict"])
    model.events.emit("train.end", metrics=best_metrics.__dict__ if best_metrics else None)
    logger.info("Saved %s and %s; reopen with LOFOP(%r)", best_path, output / "last.pt",
                str(best_path))
    return best_metrics if best_metrics is not None else metrics


def _subset(batch: dict[str, Any], limit: int) -> tuple[Any, Any, Any]:
    """At most ``limit`` lines of the batch (random when there are more)."""
    lines, labels, lengths = batch["lines"], batch["labels"], batch["lengths"]
    if lines.shape[0] <= limit:
        return lines, labels, lengths
    keep = sorted(random.sample(range(lines.shape[0]), limit))
    offsets = torch.cumsum(lengths, 0) - lengths
    picked = torch.cat([labels[offsets[i]: offsets[i] + lengths[i]] for i in keep])
    return lines[keep], picked, lengths[keep]


# -- export --------------------------------------------------------------------------


class _DetectorGraph(nn.Module):
    """Normalized image -> text probability map."""

    def __init__(self, network: Any) -> None:
        super().__init__()
        self.network = network

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network.detect(images)["probability"]


class _RecognizerGraph(nn.Module):
    """Normalized line -> per-column class probabilities."""

    def __init__(self, network: Any) -> None:
        super().__init__()
        self.recognizer = network.recognizer

    def forward(self, lines: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.recognizer(lines), dim=-1)


def _contract(model: LofopOCRModel, rec_file: str, *, fixed: tuple[int, int] | None = None
              ) -> dict[str, Any]:
    engine = _TorchEngine(model)
    recognition = engine.recognition
    recognition.output = "probabilities"
    detection = engine.detection
    if fixed is not None:  # fixed-shape engines: pad every line to the full width
        detection.limit_type = "fixed"
        detection.limit_side_len = fixed[0]
        recognition.min_width = recognition.max_width = fixed[1]
    return ocr_contract(model.name, rec_file, detection, recognition, model.text_score)


def export_lofop_ocr(model: LofopOCRModel, path: str | Path | None, *, format: str | None,
                     half: bool, int8: bool, dynamic: bool | None, image_size: int | None,
                     opset: int, verify: bool, **_: Any) -> Path:
    """Export ``model``'s detector and recognizer; see :meth:`LofopOCRModel.export`."""
    from lofop.deploy.exporters import (
        get_exporter,
        intermediate_onnx,
        require_torchscript,
        save_torch_export,
        save_torchscript,
    )

    fmt = get_exporter(format or (Path(path).suffix.lstrip(".") if path and Path(path).suffix
                                  else "onnx")).format
    if fmt not in _EXPORT_FORMATS:
        raise LofopError(f"OCR models export to {', '.join(_EXPORT_FORMATS)}",
                         context={"format": fmt})
    if fmt == "torchscript":
        require_torchscript()
    if int8:
        raise LofopError("INT8 OCR export is not offered yet; use half=True (OpenVINO)")
    suffix = {"onnx": ".onnx", "openvino": ".xml", "torchscript": ".torchscript",
              "torch_export": ".pt2",
              "litert": ".tflite"}[fmt]
    target = Path(path) if path else Path("runs/export") / f"{model.name}{suffix}"
    target = target.with_suffix(suffix)
    target.parent.mkdir(parents=True, exist_ok=True)
    network = model.network
    size = int(image_size or network.image_size)
    if size % 32:
        raise LofopError("image_size must be a multiple of 32", context={"image_size": size})
    height, width = network.line_height, network.max_line_width
    original = next(network.parameters()).device
    network.cpu().eval()
    detector, recognizer = _DetectorGraph(network).eval(), _RecognizerGraph(network).eval()
    outputs = contextlib.ExitStack()  # the scratch folder of an OpenVINO export
    try:
        if fmt in ("onnx", "openvino"):
            onnx_det = outputs.enter_context(
                intermediate_onnx(target, keep=fmt == "onnx"))
            onnx_rec = onnx_det.with_name(f"{onnx_det.stem}.rec.onnx")
            _onnx(detector, onnx_det, torch.rand(1, 3, size, size), opset, verify,
                  axes={0: "batch", 2: "height", 3: "width"},
                  probes=[torch.rand(1, 3, size, size), torch.rand(1, 3, size - 64, size + 32)])
            _onnx(recognizer, onnx_rec, torch.rand(1, 3, height, width // 2), opset, verify,
                  axes={0: "batch", 3: "width"},
                  probes=[torch.rand(2, 3, height, width // 2), torch.rand(1, 3, height, width)])
            contract = _contract(model, onnx_rec.name)
            write_onnx_metadata(onnx_det, contract)
            if fmt == "openvino":
                return onnx_pair_to_openvino(onnx_det, onnx_rec, target, contract, half=half)
            logger.info("Exported %s to %s (+ %s)", model.name, onnx_det, onnx_rec.name)
            return onnx_det
        rec_target = target.with_name(f"{target.stem}.rec{suffix}")
        contract = _contract(model, rec_target.name, fixed=(size, width))
        det_example, rec_example = torch.rand(1, 3, size, size), torch.rand(1, 3, height, width)
        if fmt in ("torch_export", "torchscript"):
            save = save_torch_export if fmt == "torch_export" else save_torchscript
            for graph, example, file in ((detector, det_example, target),
                                         (recognizer, rec_example, rec_target)):
                save(graph, example, file, contract)
                if verify:
                    _verify_file(graph, file, fmt, torch.rand_like(example))
        else:  # litert
            try:
                converter = __import__("litert_torch")
            except ModuleNotFoundError:
                try:
                    converter = __import__("ai_edge_torch")
                except ModuleNotFoundError as exc:
                    raise missing_dependency("litert-torch", "litert",
                                             feature="litert export") from exc
            for graph, example, file in ((detector, det_example, target),
                                         (recognizer, rec_example, rec_target)):
                converter.convert(graph, (example,)).export(str(file))
        target.with_name(f"{target.stem}.lofop.json").write_text(json.dumps(contract, indent=2),
                                                                encoding="utf-8")
        logger.info("Exported %s to %s (+ %s)", model.name, target, rec_target.name)
        return target
    finally:
        outputs.close()
        network.to(original)


def _verify_file(graph: nn.Module, path: Path, fmt: str, probe: torch.Tensor) -> None:
    """Compare a reloaded PyTorch export with the graph it came from."""
    loaded = (torch.export.load(str(path)).module() if fmt == "torch_export"
              else torch.jit.load(str(path)))
    with torch.no_grad():
        difference = float((graph(probe) - loaded(probe)).abs().max())
    if difference > 1e-3:
        raise LofopError(f"{fmt} outputs diverge from torch",
                         context={"file": path.name, "max_diff": difference})


def _onnx(graph: nn.Module, path: Path, example: torch.Tensor, opset: int, verify: bool, *,
          axes: dict[int, str] | None, probes: list[torch.Tensor]) -> None:
    """Export ``graph`` with dynamic ``axes`` and check it against torch on ``probes``."""
    import warnings

    graph.eval()  # a wrapper left in training mode would put the wrapped model back in it
    name_in, name_out = "images", "output"
    dynamic = {name_in: axes, name_out: {k: v for k, v in axes.items() if k in (0, 2, 3)}} \
        if axes else None
    if dynamic and 2 not in axes:  # recognizer: the sequence follows the width
        dynamic[name_out] = {0: "batch", 1: "steps"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(graph, (example,), str(path), opset_version=opset, dynamo=False,
                          input_names=[name_in], output_names=[name_out],
                          dynamic_axes=dynamic)
    if not verify or not probes:
        return
    import onnxruntime

    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for probe in probes:
        with torch.no_grad():
            expected = graph(probe).numpy()
        actual = session.run(None, {name_in: probe.numpy()})[0]
        same_shape = expected.shape == actual.shape
        diff = float(abs(expected - actual).max()) if same_shape else float("inf")
        if not diff <= 1e-3:  # also refuses NaN
            raise LofopError("The exported OCR graph diverges from PyTorch",
                             context={"file": str(path), "max_diff": diff})


# -- docTR ---------------------------------------------------------------------------

_DOCTR_ARCHS = {
    "doctr-mobile": ("db_mobilenet_v3_large", "crnn_mobilenet_v3_small"),
    "doctr-resnet50": ("db_resnet50", "crnn_vgg16_bn"),
}


class DocTRModel(OCRModel):
    """docTR (Apache-2.0) document OCR through the optional ``python-doctr``.

    Args:
        model: ``"doctr-mobile"`` or ``"doctr-resnet50"``.
        pretrained: Load docTR's published weights.
        device: ``"cpu"`` / ``"cuda"``.
        text_score: Words read with lower confidence are dropped.
        predictor: An already-built ``doctr.models.ocr_predictor`` (tests,
            custom architectures).
    """

    def __init__(self, model: str = "doctr-mobile", *, pretrained: bool = True,
                 device: str | None = None, text_score: float = 0.5,
                 score_threshold: float | None = None, predictor: Any = None) -> None:
        self.spec = ocr_spec(model)
        self.name = self.spec.name
        self.device = resolve_device(device)
        if predictor is None:
            try:
                from doctr.models import detection, ocr_predictor, recognition
            except ModuleNotFoundError as exc:
                raise missing_dependency("python-doctr", "ocr",
                                         feature=f"LOFOP({self.name!r})") from exc
            det_name, reco_name = _DOCTR_ARCHS[self.name]
            det_arch: Any = det_name
            reco_arch: Any = reco_name
            if not pretrained:  # untrained, with no backbone download either
                det_arch = getattr(detection, det_name)(pretrained=False,
                                                        pretrained_backbone=False)
                reco_arch = getattr(recognition, reco_name)(pretrained=False,
                                                            pretrained_backbone=False)
            predictor = ocr_predictor(det_arch=det_arch, reco_arch=reco_arch,
                                      pretrained=pretrained)
        self.predictor = predictor
        if hasattr(predictor, "to"):
            predictor.to(self.device)
        self._setup(score_threshold if score_threshold is not None else text_score)

    def read(self, image: Any, text_score: float) -> dict[str, Any]:
        from lofop.runtime.ocr import as_array

        start = time.perf_counter()
        pixels = as_array(image)
        height, width = pixels.shape[:2]
        document = self.predictor([pixels])
        boxes, scores, texts = [], [], []
        for page in document.pages:
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        (x1, y1), (x2, y2) = word.geometry[0], word.geometry[-1]
                        score = float(word.confidence)
                        if score < text_score or not word.value:
                            continue
                        boxes.append([float(x1) * width, float(y1) * height,
                                      float(x2) * width, float(y2) * height])
                        scores.append(score)
                        texts.append(str(word.value))
        return {"boxes": boxes, "scores": scores, "texts": texts, "image": pixels,
                "speed": {"preprocess_ms": 0.0,
                          "inference_ms": (time.perf_counter() - start) * 1e3,
                          "postprocess_ms": 0.0}}

    def read_crops(self, crops: list[Any]) -> tuple[list[str], list[float]]:
        if not crops:
            return [], []
        recognizer = self.predictor.reco_predictor
        found = recognizer(list(crops))
        return [str(text) for text, _ in found], [float(score) for _, score in found]

    def train(self, *args: Any, **kwargs: Any) -> Any:
        raise LofopError(
            f"train() is not offered for {self.name}: docTR trains through its own "
            "reference scripts (references/detection and references/recognition in the "
            "docTR repository). Train LOFOP('lofop-ocr-n') or LOFOP('trocr-small') here"
        )

    def export(self, path: str | Path | None = None, *, format: str | None = None,
               image_size: int = 1024, opset: int = 17, verify: bool = True,
               **kwargs: Any) -> Path:
        """Export docTR's detector and recognizer in LOFOP's OCR contract.

        ``onnx`` (default) or ``openvino``: the DB detector and the CRNN
        recognizer are traced from docTR's PyTorch modules, so
        ``LOFOP("<path>.onnx")`` runs them torch-free.
        """
        fmt = (format or "onnx").lower()
        if fmt not in ("onnx", "openvino"):
            raise LofopError(f"{self.name} exports to onnx or openvino",
                             context={"format": fmt})
        from lofop.deploy.exporters import intermediate_onnx

        target = (Path(path) if path else Path("runs/export") / f"{self.name}.onnx")
        target.parent.mkdir(parents=True, exist_ok=True)
        with intermediate_onnx(target, keep=fmt == "onnx") as onnx_det:
            contract = self._export_onnx_pair(onnx_det, image_size=image_size, opset=opset,
                                              verify=verify)
            if fmt == "openvino":
                return onnx_pair_to_openvino(
                    onnx_det, onnx_det.with_name(f"{onnx_det.stem}.rec.onnx"),
                    target.with_suffix(".xml"), contract)
            return onnx_det

    def _export_onnx_pair(self, onnx_det: Path, *, image_size: int, opset: int,
                          verify: bool) -> dict[str, Any]:
        """Write the detector and recognizer graphs; return their contract."""
        onnx_rec = onnx_det.with_name(f"{onnx_det.stem}.rec.onnx")
        det_model = self.predictor.det_predictor.model.cpu().eval()
        rec_model = self.predictor.reco_predictor.model.cpu().eval()
        det_pre = self.predictor.det_predictor.pre_processor
        rec_pre = self.predictor.reco_predictor.pre_processor
        det_graph, rec_graph = _DocTRDetector(det_model), _DocTRRecognizer(rec_model)
        rec_height, rec_width = (int(v) for v in rec_pre.resize.size) \
            if hasattr(rec_pre, "resize") else (32, 128)
        _onnx(det_graph, onnx_det, torch.rand(1, 3, image_size, image_size), opset, verify,
              axes={0: "batch", 2: "height", 3: "width"},
              probes=[torch.rand(1, 3, image_size, image_size)])
        _onnx(rec_graph, onnx_rec, torch.rand(1, 3, rec_height, rec_width), opset, verify,
              axes={0: "batch", 3: "width"}, probes=[torch.rand(2, 3, rec_height, rec_width)])
        vocab = list(rec_model.vocab)
        detection = DetectionSettings(
            limit_side_len=image_size, limit_type="max",
            mean=tuple(float(v) for v in det_pre.normalize.mean),
            std=tuple(float(v) for v in det_pre.normalize.std),
            box_thresh=float(getattr(det_model.postprocessor, "box_thresh", 0.1)),
            thresh=float(getattr(det_model.postprocessor, "bin_thresh", 0.3)),
        )
        recognition = RecognitionSettings(
            charset=[*vocab, "<blank>"], blank=len(vocab), height=rec_height,
            max_width=rec_width * 4, min_width=rec_width,
            mean=tuple(float(v) for v in rec_pre.normalize.mean),
            std=tuple(float(v) for v in rec_pre.normalize.std),
        )
        contract = ocr_contract(self.name, onnx_rec.name, detection, recognition,
                                self.text_score)
        write_onnx_metadata(onnx_det, contract)
        return contract

    def summary(self, *args: Any, **kwargs: Any) -> str:
        text = f"{self.name} (docTR {' + '.join(_DOCTR_ARCHS[self.name])}, Apache-2.0)"
        print(text)
        return text


class _DocTRDetector(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        out = self.model(images, return_model_output=True)["out_map"]
        return out if out.shape[1] == 1 else out[:, :1]


class _DocTRRecognizer(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, lines: torch.Tensor) -> torch.Tensor:
        logits = self.model(lines, return_model_output=True)["out_map"]
        return F.softmax(logits, dim=-1)


# -- TrOCR ---------------------------------------------------------------------------


class TrOCRModel(OCRModel):
    """TrOCR (MIT) line recognition through ``transformers``.

    TrOCR reads one text line per image. On its own, each image is one line
    (its box is the whole image); with ``detector=`` (an OCR model or name,
    e.g. ``"rapidocr"``) the detector finds the lines and TrOCR reads them.

    Args:
        model: ``"trocr-small"`` or ``"trocr-base"``.
        weights: A Hugging Face id or local folder (a fine-tuned model).
        detector: Optional OCR model whose boxes TrOCR reads.
        device: ``"cpu"`` / ``"cuda"``.
        revision: Version of the hub model (a branch or commit id); the
            published ones default to the commit LOFOP was tested with.
        hf_model / processor: Already-loaded ``transformers`` objects.
        max_new_tokens: Longest line read.
    """

    def __init__(self, model: str = "trocr-small", *, weights: str | Path | None = None,
                 detector: Any = None, device: str | None = None, text_score: float = 0.0,
                 score_threshold: float | None = None, hf_model: Any = None,
                 processor: Any = None, max_new_tokens: int = 64,
                 revision: str | None = None) -> None:
        self.spec = ocr_spec(model)
        self.name = self.spec.name
        self.source = str(weights or self.spec.source)
        if hf_model is None or processor is None:
            try:
                import transformers
            except ModuleNotFoundError as exc:
                raise missing_dependency("transformers", "models",
                                         feature=f"LOFOP({self.name!r})") from exc
            version = hub_options(self.source, revision)
            hf_model = hf_model or transformers.VisionEncoderDecoderModel.from_pretrained(
                self.source, **version)
            processor = processor or transformers.TrOCRProcessor.from_pretrained(
                self.source, **version)
        self.hf_model, self.processor = hf_model, processor
        self.device = resolve_device(device)
        self.hf_model.to(self.device).eval()
        self.max_new_tokens = int(max_new_tokens)
        if isinstance(detector, str):
            from lofop import LOFOP

            detector = LOFOP(detector)
        self.detector = detector
        self._setup(score_threshold if score_threshold is not None else text_score)

    def _pixels(self, crops: list[Any]) -> torch.Tensor:
        return self.processor(images=list(crops), return_tensors="pt").pixel_values

    @torch.no_grad()
    def read_crops(self, crops: list[Any]) -> tuple[list[str], list[float]]:
        if not crops:
            return [], []
        pixels = self._pixels(crops).to(self.device)
        generated = self.hf_model.generate(pixels, max_new_tokens=self.max_new_tokens,
                                           output_scores=True, return_dict_in_generate=True)
        texts = self.processor.batch_decode(generated.sequences, skip_special_tokens=True)
        scores = []
        if getattr(generated, "scores", None):
            steps = torch.stack([s.float().softmax(-1).max(-1).values
                                 for s in generated.scores], dim=1)
            scores = steps.mean(dim=1).tolist()
        else:
            scores = [1.0] * len(texts)
        return [t.strip() for t in texts], [float(s) for s in scores]

    def read(self, image: Any, text_score: float) -> dict[str, Any]:
        from lofop.runtime.ocr import as_array
        from lofop.training.ocr_metrics import line_crop

        start = time.perf_counter()
        pixels = as_array(image)
        height, width = pixels.shape[:2]
        if self.detector is not None:
            boxes = list(self.detector.read(pixels, 0.0)["boxes"])
        else:
            boxes = [[0.0, 0.0, float(width), float(height)]]
        crops = [line_crop(pixels, box, None) for box in boxes]
        detected = time.perf_counter()
        texts, scores = self.read_crops(crops)
        keep = [i for i, s in enumerate(scores) if texts[i] and s >= text_score]
        return {"boxes": [boxes[i] for i in keep], "scores": [scores[i] for i in keep],
                "texts": [texts[i] for i in keep], "image": pixels,
                "speed": {"preprocess_ms": (detected - start) * 1e3,
                          "inference_ms": (time.perf_counter() - detected) * 1e3,
                          "postprocess_ms": 0.0}}

    def train(self, data: Any = None, *, epochs: int = 10, imgsz: int | None = None,
              batch: int | None = None, batch_size: int = 16, lr: float = 5e-5,
              weight_decay: float = 1e-4, device: Any = None, amp: bool = True,
              project: str | Path = "runs/trocr", name: str | None = None,
              output_dir: str | Path | None = None, train_data: Any = None,
              val_data: Any = None, seed: int = 0, **kwargs: Any) -> Any:
        """Fine-tune on the text lines of an OCR dataset (crops of its boxes).

        Saves ``best/`` and ``last/`` folders (``save_pretrained``) that
        reopen with ``LOFOP("trocr-small", weights=".../best")``. CUDA with
        mixed precision by default; CPU needs ``device="cpu"``.

        Returns:
            The best :class:`~lofop.training.ocr_metrics.OCRMetrics` on the
            val split (recognition scores), or ``None`` without one.
        """
        from lofop.models.adapter_training import load_splits
        from lofop.runtime.ocr import as_array
        from lofop.training.ocr_metrics import evaluate_ocr, line_crop, ocr_samples

        check_training("TrOCR", kwargs, device)
        ignored = sorted(set(kwargs) - {"resume", "devices", "workers"})
        if ignored:
            logger.warning("%s: train() has no option %s here; ignored", self.name,
                           ", ".join(ignored))
        batch_size = int(batch if batch is not None else batch_size)
        target = _resolve_device(self, device)
        train, val = load_splits(data, train_data, val_data)
        random.seed(seed)
        torch.manual_seed(seed)
        pairs = []
        for path, boxes, polygons, texts in ocr_samples(train):
            image = as_array(str(path))
            pairs += [(line_crop(image, b, p), t) for b, p, t in zip(boxes, polygons, texts)]
        if not pairs:
            raise LofopError("The training data has no text lines (attributes['text'])")
        tokenizer = self.processor.tokenizer
        config = self.hf_model.config
        if config.decoder_start_token_id is None:
            config.decoder_start_token_id = tokenizer.cls_token_id or tokenizer.bos_token_id
        if config.pad_token_id is None:
            config.pad_token_id = tokenizer.pad_token_id
        self.hf_model.to(target).train()
        self.device = target
        optimizer = torch.optim.AdamW(self.hf_model.parameters(), lr=lr,
                                      weight_decay=weight_decay)
        use_amp = amp and target.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        output = Path(output_dir) if output_dir else Path(project) / (
            name or f"{self.name}-{time.strftime('%Y%m%d-%H%M%S')}")
        output.mkdir(parents=True, exist_ok=True)
        self._stop_requested = False
        self.events.emit("train.start", epochs=epochs, device=str(target))
        best_value, best_metrics, metrics = float("-inf"), None, None
        for epoch in range(int(epochs)):
            random.shuffle(pairs)
            self.hf_model.train()
            running = count = 0
            for start in range(0, len(pairs), batch_size):
                if self._stop_requested:
                    break
                chunk = pairs[start:start + batch_size]
                pixels = self._pixels([c for c, _ in chunk]).to(target)
                labels = tokenizer([t for _, t in chunk], padding=True, return_tensors="pt",
                                   max_length=self.max_new_tokens, truncation=True).input_ids
                labels[labels == tokenizer.pad_token_id] = -100
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = self.hf_model(pixel_values=pixels, labels=labels.to(target)).loss
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.hf_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                running += loss.item()
                count += 1
            self.hf_model.eval()
            metrics = evaluate_ocr(self, val, text_score=self.text_score, verbose=False) \
                if val is not None else None
            self.hf_model.save_pretrained(str(output / "last"))
            self.processor.save_pretrained(str(output / "last"))
            value = metrics.word_accuracy - metrics.char_error_rate if metrics else \
                -running / max(count, 1)
            if value > best_value:
                best_value, best_metrics = value, metrics
                self.hf_model.save_pretrained(str(output / "best"))
                self.processor.save_pretrained(str(output / "best"))
                self.events.emit("checkpoint.saved", path=str(output / "best"), epoch=epoch)
            self.events.emit("train.epoch_end", epoch=epoch, loss=running / max(count, 1),
                             metrics=metrics.__dict__ if metrics else None)
            if self._stop_requested:
                self.events.emit("train.stopped", epoch=epoch)
                break
        self.events.emit("train.end", metrics=best_metrics.__dict__ if best_metrics else None)
        return best_metrics if best_metrics is not None else metrics

    def export(self, *args: Any, **kwargs: Any) -> Path:
        raise LofopError(
            f"export() is not offered for {self.name}: TrOCR decodes autoregressively "
            "(one token per decoder pass), which needs a generation loop outside the "
            "graph. Export a CTC model instead -- LOFOP('lofop-ocr-n').export() or "
            "LOFOP('rapidocr').export() -- or use Hugging Face Optimum for TrOCR"
        )

    def summary(self, *args: Any, **kwargs: Any) -> str:
        parameters = sum(p.numel() for p in self.hf_model.parameters())
        text = f"{self.name} (TrOCR, {parameters:,} parameters, licence {self.spec.license})"
        print(text)
        return text
