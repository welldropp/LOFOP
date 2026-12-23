"""Cross-runtime evaluation: numerical parity, accuracy, latency and memory.

Every model runs on four inference backends -- PyTorch (eager), ONNX Runtime,
OpenVINO and LiteRT -- behind *one* pre/post-processing path: the torch-free
``lofop.runtime.Detector``. Only the graph execution is swapped, so any
difference measured here comes from the backend, not from a re-implemented
letterbox, decoder or NMS. The PyTorch backend runs the same export module
the exporters trace, eagerly, and is the reference.

Per model the script:

1. exports the ONNX graph (with LOFOP's decoding contract in its metadata),
   converts it to OpenVINO IR, and exports LiteRT (``.tflite``) where the
   converter supports the model (a failure is recorded, never hidden);
2. **raw parity** -- on the same preprocessed input, the largest
   ``|ref - x| / max(1, |ref|)`` over every graph output;
3. **detection parity** -- detections of each backend matched one to one to
   the reference (same label, box IoU >= ``--match-iou``): match rate,
   largest box-coordinate difference in source-image pixels, largest
   confidence difference;
4. **framework parity** -- the model's own ``predict()`` (its PyTorch
   training-side path) against the ONNX Runtime path;
5. **C++ parity** (letterboxed LOFOP graphs only) -- the C++17 SDK's
   ``lofop_parity_dump`` against the Python runtime on the same images;
6. **accuracy** -- COCO mAP with pycocotools on the first ``--map-images``
   images of a COCO subset, per backend (pretrained checkpoints only);
7. **licence guardrail** -- every excluded model name is refused in a fresh
   process that imports no model library, and a model reporting each of
   several licences is loaded or refused by the licence it reports;
8. **latency** -- median pre / inference / post milliseconds per image
   after warm-up, all backends pinned to ``--threads`` threads;
9. **memory** -- peak resident set size (``VmHWM``) of a fresh process that
   loads one backend and runs 20 images, and whether that process ever
   imported ``torch``.

Example (CPU)::

    python benchmarks/run_jrtip_eval.py \\
        --coco-images path/to/val500 --coco-json path/to/val500.json \\
        --native-weights runs/cs --cpp-dump build/lofop_parity_dump \\
        --output runs/jrtip

Outputs ``results.json`` plus ``table_parity.tex``, ``table_latency.tex`` and
``table_accuracy.tex`` in ``--output``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ADAPTERS = ["rtdetr-r18", "rtdetr-v2-s", "dfine-n", "dfine-s", "rfdetr-nano"]
NATIVE = ["lofop-n", "lofop-s", "lf-detr-n"]
ENGINES = ["pytorch", "onnxruntime", "openvino", "openvino-default", "litert"]
#: Hugging Face RT-DETR / D-FINE checkpoints name six COCO classes the VOC way.
SYNONYMS = {"motorbike": "motorcycle", "aeroplane": "airplane", "sofa": "couch",
            "pottedplant": "potted plant", "diningtable": "dining table", "tvmonitor": "tv"}


# -- graph sessions: one interface, four backends ------------------------------

class _Input:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class _Output:
    def __init__(self, name):
        self.name = name


class _Meta:
    def __init__(self, mapping):
        self.custom_metadata_map = mapping


class GraphInfo:
    """Input, outputs and metadata of an ONNX file, read without a runtime."""

    def __init__(self, path: Path) -> None:
        import onnx

        proto = onnx.load(str(path), load_external_data=False)
        initializers = {t.name for t in proto.graph.initializer}
        graph_input = next(i for i in proto.graph.input if i.name not in initializers)
        dims = graph_input.type.tensor_type.shape.dim
        self.input = _Input(graph_input.name,
                            [d.dim_value if d.HasField("dim_value") else d.dim_param for d in dims])
        self.outputs = [o.name for o in proto.graph.output]
        self.metadata = {p.key: p.value for p in proto.metadata_props}
        del proto


class Session:
    """What ``lofop.runtime.Detector`` needs from a session, over any backend."""

    engine = "base"

    def __init__(self, info: GraphInfo) -> None:
        self.info = info

    def get_inputs(self):
        return [self.info.input]

    def get_outputs(self):
        return [_Output(name) for name in self.info.outputs]

    def get_modelmeta(self):
        return _Meta(self.info.metadata)

    def get_providers(self):
        return [self.engine]

    def run_all(self, batch):
        """Every graph output, in the ONNX output order."""
        raise NotImplementedError

    def run(self, names, feeds):
        batch = next(iter(feeds.values()))
        by_name = dict(zip(self.info.outputs, self.run_all(batch)))
        return [by_name[name] for name in names]


class OrtSession(Session):
    engine = "onnxruntime"

    def __init__(self, info, path, threads):
        super().__init__(info)
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(str(path), options,
                                                    providers=["CPUExecutionProvider"])

    def run_all(self, batch):
        return self.session.run(self.info.outputs, {self.info.input.name: batch})


class OpenVinoSession(Session):
    engine = "openvino"

    def __init__(self, info, path, threads, precision):
        super().__init__(info)
        import openvino

        config = {"INFERENCE_NUM_THREADS": threads}
        if precision:
            config["INFERENCE_PRECISION_HINT"] = precision
        self.compiled = openvino.Core().compile_model(str(path), "CPU", config)
        self.request = self.compiled.create_infer_request()
        try:
            self.precision = str(self.compiled.get_property("INFERENCE_PRECISION_HINT"))
        except RuntimeError:
            self.precision = None
        names = []
        for port in self.compiled.outputs:
            try:
                names.append(port.get_any_name())
            except RuntimeError:
                names.append(None)
        self.order = ([names.index(n) for n in info.outputs]
                      if all(n in names for n in info.outputs)
                      else list(range(len(info.outputs))))

    def run_all(self, batch):
        result = self.request.infer({0: batch})
        values = [result[port] for port in self.compiled.outputs]
        return [values[i] for i in self.order]


class LiteRtSession(Session):
    engine = "litert"

    def __init__(self, info, path, threads, shapes):
        super().__init__(info)
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter = Interpreter(model_path=str(path), num_threads=threads)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        details = self.interpreter.get_output_details()
        # Map each ONNX output to the LiteRT output of the same element count,
        # in order (converters may rename outputs).
        used, self.order = set(), []
        for shape in shapes:
            size = 1
            for d in shape:
                size *= int(d)
            index = next(i for i, d in enumerate(details)
                         if i not in used and int(_prod(d["shape"])) == size)
            used.add(index)
            self.order.append((details[index]["index"], shape))

    def run_all(self, batch):
        import numpy as np

        x = batch
        if tuple(self.input["shape"]) != tuple(batch.shape):
            x = np.transpose(batch, (0, 2, 3, 1))
        self.interpreter.set_tensor(self.input["index"], x.astype(self.input["dtype"]))
        self.interpreter.invoke()
        return [self.interpreter.get_tensor(i).reshape(shape) for i, shape in self.order]


class TorchSession(Session):
    engine = "pytorch"

    def __init__(self, info, module, threads):
        super().__init__(info)
        import torch

        torch.set_num_threads(threads)
        self.module = module.eval()
        names = list(getattr(module, "output_names", ()) or ())
        self.order = ([names.index(n) for n in info.outputs]
                      if names and all(n in names for n in info.outputs)
                      else list(range(len(info.outputs))))

    def run_all(self, batch):
        import torch

        with torch.inference_mode():
            outputs = self.module(torch.from_numpy(batch))
        if not isinstance(outputs, (tuple, list)):
            outputs = (outputs,)
        values = [o.detach().float().cpu().numpy() for o in outputs]
        return [values[i] for i in self.order]


def _prod(shape):
    value = 1
    for d in shape:
        value *= int(d)
    return value


def runtime_detector(path: Path, session: Session, **kwargs):
    """``lofop.runtime.Detector`` (LOFOP's own pre/post) over ``session``."""
    from lofop.runtime import Detector

    class EngineDetector(Detector):
        def _open_session(self, providers):
            return session

    return EngineDetector(path, **kwargs)


def model_input(detector, image):
    """The exact float32 batch ``detector`` feeds its graph for ``image``."""
    import numpy as np

    from lofop.ops.preprocess import letterbox

    size = detector.image_size
    if detector.preprocess.get("resize", "letterbox") == "letterbox":
        tensor, _ = letterbox(image.pixels, image.width, image.height, channels=image.channels,
                              size=size, pad_value=detector.pad_value)
    else:
        tensor = detector._stretch(image)
    flat = tensor if isinstance(tensor, np.ndarray) else np.frombuffer(tensor, dtype=np.float32)
    return np.ascontiguousarray(flat.reshape(1, 3, size, size), dtype=np.float32)


# -- models ---------------------------------------------------------------------

def load_model(name: str, args):
    """``(model, export module, image size, weights description)``."""
    import torch

    from lofop.deploy.onnx_export import as_export_module

    torch.manual_seed(args.seed)
    if name in ADAPTERS or name.split("-")[0] in ("rtdetr", "dfine", "rfdetr"):
        from lofop import LOFOP

        model = LOFOP(name, device="cpu")
        renamed = [SYNONYMS.get(n, n) for n in model.class_names]
        if renamed != list(model.class_names):
            model = LOFOP(name, device="cpu", class_names=renamed)
        if hasattr(model, "export_module"):
            module = model.export_module()
        else:  # RF-DETR
            from lofop.models.adapters import _rfdetr_export_module

            module = _rfdetr_export_module(model, model.image_size)
            # rfdetr's ONNX graph takes an already normalized image (its
            # contract tells the runtime to apply mean/std); this module
            # normalizes inside, so make that step the identity here.
            module.mean.zero_()
            module.std.fill_(1.0)
        return model, module, int(model.image_size), "pretrained (COCO)"
    from lofop import Detector

    weights = Path(args.native_weights) / f"{name}.pt" if args.native_weights else None
    if weights is not None and weights.is_file():
        detector = Detector.load(weights, image_size=args.native_imgsz, device="cpu")
        source = "coco128 sanity run"
    else:
        detector = Detector(name, image_size=args.native_imgsz, device="cpu")
        source = f"untrained (seed {args.seed})"
    return detector, as_export_module(detector.model.eval()), args.native_imgsz, source


def export_all(name, model, workdir: Path, log: dict) -> dict:
    """ONNX, OpenVINO IR and LiteRT files for ``model``; failures recorded."""
    files: dict[str, Path | None] = {}
    t = time.perf_counter()
    onnx_path = Path(model.export(workdir / f"{name}.onnx"))
    log["export_s"] = {"onnx": time.perf_counter() - t}
    files["onnx"] = onnx_path
    try:
        import openvino

        t = time.perf_counter()
        ir = workdir / f"{name}.xml"
        openvino.save_model(openvino.convert_model(str(onnx_path)), str(ir),
                            compress_to_fp16=False)
        log["export_s"]["openvino"] = time.perf_counter() - t
        files["openvino"] = ir
    except Exception as error:  # noqa: BLE001 -- recorded, not raised
        files["openvino"] = None
        log.setdefault("errors", {})["openvino"] = f"{type(error).__name__}: {error}"[:300]
    try:
        t = time.perf_counter()
        files["litert"] = Path(model.export(workdir / f"{name}.tflite", format="litert"))
        log["export_s"]["litert"] = time.perf_counter() - t
    except Exception as error:  # noqa: BLE001
        files["litert"] = None
        log.setdefault("errors", {})["litert"] = f"{type(error).__name__}: {error}"[:300]
    log["files_mb"] = {k: _size_mb(v) for k, v in files.items() if v is not None}
    return files


def _size_mb(path: Path) -> float:
    """Size of one exported model: the file plus its weight sidecar, if any."""
    parts = [path, path.with_suffix(".bin") if path.suffix == ".xml" else None,
             Path(str(path) + ".data") if path.suffix == ".onnx" else None]
    return sum(p.stat().st_size for p in parts if p is not None and p.is_file()) / 1e6


def make_sessions(files, module, info, args, shapes):
    sessions, errors = {}, {}
    builders = {
        "pytorch": lambda: TorchSession(info, module, args.threads),
        "onnxruntime": lambda: OrtSession(info, files["onnx"], args.threads),
        "openvino": lambda: OpenVinoSession(info, files["openvino"], args.threads, "f32"),
        "openvino-default": lambda: OpenVinoSession(info, files["openvino"], args.threads, None),
        "litert": lambda: LiteRtSession(info, files["litert"], args.threads, shapes),
    }
    for engine in args.engines:
        if engine in ("openvino", "openvino-default") and files.get("openvino") is None:
            continue  # the export error is already recorded
        if engine == "litert" and files.get("litert") is None:
            continue
        try:
            sessions[engine] = builders[engine]()
        except Exception as error:  # noqa: BLE001
            errors[f"session:{engine}"] = f"{type(error).__name__}: {error}"[:300]
    return sessions, errors


# -- metrics ----------------------------------------------------------------------

def raw_difference(want, got, slots=None) -> float:
    """Largest ``|want - got| / max(1, |want|)`` over every output; with
    ``slots``, only over those query slots (axis 1) of the outputs."""
    import numpy as np

    worst = 0.0
    for a, b in zip(want, got):
        a = np.asarray(a, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32).reshape(a.shape)
        if slots is not None:
            a, b = a[:, slots], b[:, slots]
        if a.size:
            worst = max(worst, float((np.abs(a - b) / np.maximum(1.0, np.abs(a))).max()))
    return worst


def confident_slots(detector, outputs, conf):
    """Query slots whose reference class score reaches ``conf``.

    A query graph ranks its slots by encoder scores; slots far below any
    usable threshold may be ordered differently by two backends from
    rounding alone, so their elementwise difference measures nothing a
    caller can observe. Dense graphs return ``None`` (every location)."""
    import numpy as np

    if detector.output_format != "query":
        return None
    by_name = dict(zip(detector._all_outputs, outputs))
    scores = np.asarray(by_name[detector._outputs["scores"]], dtype=np.float32)
    scores = scores.reshape(1, -1, scores.shape[-1])
    if str(detector.metadata.get("score_kind", "logits")) == "logits":
        scores = 1.0 / (1.0 + np.exp(-scores))
    return np.flatnonzero(scores[0].max(axis=-1) >= conf)


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(want, got, iou: float) -> dict:
    """Greedy one-to-one match by label and IoU; box / score gaps of the pairs.

    Boxes that overlap equally well (to 1e-4) are told apart by their score."""
    used, pairs = set(), []
    for i, (box, label) in enumerate(zip(want["boxes"], want["labels"])):
        best, best_key = None, (0.0, 0.0)
        for j, (other, other_label) in enumerate(zip(got["boxes"], got["labels"])):
            if j in used or int(other_label) != int(label):
                continue
            overlap = _iou(box, other)
            key = (round(overlap, 4), -abs(float(want["scores"][i]) - float(got["scores"][j])))
            if overlap >= iou and (best is None or key > best_key):
                best, best_key = j, key
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    dbox = max((abs(float(a) - float(b)) for i, j in pairs
                for a, b in zip(want["boxes"][i], got["boxes"][j])), default=0.0)
    dconf = max((abs(float(want["scores"][i]) - float(got["scores"][j])) for i, j in pairs),
                default=0.0)
    return {"matched": len(pairs), "total": max(len(want["boxes"]), len(got["boxes"])),
            "dbox": dbox, "dconf": dconf}


def _merge(stats: list[dict]) -> dict:
    matched = sum(s["matched"] for s in stats)
    total = sum(s["total"] for s in stats)
    return {"matched": matched, "total": total,
            "match_rate": matched / total if total else 1.0,
            "dbox_px": max((s["dbox"] for s in stats), default=0.0),
            "dconf": max((s["dconf"] for s in stats), default=0.0)}


def _as_dict(result) -> dict:
    return {"boxes": [list(map(float, b)) for b in result.boxes],
            "scores": [float(s) for s in result.scores],
            "labels": [int(v) for v in result.labels]}


def coco_map(detector, paths, infos, gt_path, conf) -> dict:
    """pycocotools mAP of ``detector`` on these images (classes matched by name)."""
    import contextlib
    import io

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(str(gt_path))
    by_name = {c["name"]: c["id"] for c in gt.dataset["categories"]}
    names = detector.class_names or []
    results = []
    for path, info in zip(paths, infos):
        res = detector.predict_results(str(path), score_threshold=conf)
        for box, label, score in zip(res.boxes, res.labels, res.scores):
            name = names[int(label)] if 0 <= int(label) < len(names) else None
            if name not in by_name:
                continue
            x1, y1, x2, y2 = (float(v) for v in box)
            results.append({"image_id": info["id"], "category_id": by_name[name],
                            "bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(score)})
    if not results:
        return {"map50_95": 0.0, "map50": 0.0, "detections": 0}
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(results), "bbox")
        ev.params.imgIds = [info["id"] for info in infos]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {"map50_95": float(ev.stats[0]), "map50": float(ev.stats[1]),
            "detections": len(results)}


def latency(detector, images, warmup: int, runs: int, conf: float) -> dict:
    for i in range(warmup):
        detector.predict_results(images[i % len(images)], score_threshold=conf)
    stages = {"preprocess_ms": [], "inference_ms": [], "postprocess_ms": [], "total_ms": []}
    for i in range(runs):
        start = time.perf_counter()
        res = detector.predict_results(images[i % len(images)], score_threshold=conf)
        stages["total_ms"].append((time.perf_counter() - start) * 1e3)
        for key in ("preprocess_ms", "inference_ms", "postprocess_ms"):
            stages[key].append(float(res.speed[key]))
    out = {key: statistics.median(values) for key, values in stages.items()}
    q = statistics.quantiles(stages["total_ms"], n=4)
    out.update(q1_ms=q[0], q3_ms=q[2], fps=1000.0 / out["total_ms"])
    return out


def cpp_parity(dump: str, onnx_path, runtime, images, workdir, conf, iou) -> dict:
    """The C++ SDK against the Python runtime (letterboxed graphs only)."""
    from PIL import Image

    stats = []
    for index, path in enumerate(images):
        ppm = workdir / f"cpp_{index}.ppm"
        Image.open(path).convert("RGB").save(ppm)
        done = subprocess.run([dump, str(onnx_path), str(ppm), str(conf), "300"],
                              capture_output=True, text=True, check=False)
        if done.returncode != 0:
            return {"error": done.stderr.strip()[-300:]}
        rows = {"boxes": [], "scores": [], "labels": []}
        for line in done.stdout.splitlines():
            label, score, *box = line.split("\t", 1)[0].split()
            rows["boxes"].append([float(v) for v in box])
            rows["scores"].append(float(score))
            rows["labels"].append(int(label))
        want = _as_dict(runtime.predict_results(str(ppm), score_threshold=conf))
        stats.append(match(want, rows, iou))
    return _merge(stats)


# -- one model ----------------------------------------------------------------------

def evaluate_model(name: str, args, coco, workdir: Path) -> dict:
    import numpy as np

    from lofop.runtime.detector import to_runtime_image

    row: dict = {"model": name}
    model, module, size, source = load_model(name, args)
    row.update(image_size=size, weights=source,
               params=sum(p.numel() for p in module.parameters()))
    files = export_all(name, model, workdir, row)
    info = GraphInfo(files["onnx"])
    row["contract"] = {k[len("lofop."):]: json.loads(v) for k, v in info.metadata.items()
                       if k.startswith("lofop.") and k[len("lofop."):] in
                       ("task", "output_format", "preprocess", "box_format", "score_kind",
                        "nms_free", "max_detections")}

    parity_paths = coco["paths"][: args.parity_images]
    images = [to_runtime_image(str(p)) for p in parity_paths]
    reference = OrtSession(info, files["onnx"], args.threads)
    shapes = [np.asarray(o).shape for o in
              reference.run_all(model_input(runtime_detector(files["onnx"], reference),
                                            images[0]))]
    sessions, errors = make_sessions(files, module, info, args, shapes)
    row.setdefault("errors", {}).update(errors)
    row["openvino_precision"] = {e: getattr(s, "precision", None) for e, s in sessions.items()
                                 if e.startswith("openvino")}
    detectors = {engine: runtime_detector(files["onnx"], session,
                                          score_threshold=args.conf)
                 for engine, session in sessions.items()}

    # Raw and detection parity against the eager PyTorch backend.
    ref = detectors["pytorch"]
    batches = [model_input(ref, image) for image in images]
    ref_raw = [sessions["pytorch"].run_all(b) for b in batches]
    ref_det = [_as_dict(ref.predict_results(img, score_threshold=args.conf)) for img in images]
    row["parity"] = {}
    for engine, detector in detectors.items():
        if engine == "pytorch":
            continue
        got = [sessions[engine].run_all(b) for b in batches]
        raw = max(raw_difference(want, out) for want, out in zip(ref_raw, got))
        raw_conf = max(raw_difference(want, out, confident_slots(ref, want, args.conf))
                       for want, out in zip(ref_raw, got))
        det = _merge([match(want, _as_dict(detector.predict_results(img,
                                                                    score_threshold=args.conf)),
                            args.match_iou) for want, img in zip(ref_det, images)])
        row["parity"][engine] = {"raw": raw, "raw_confident": raw_conf, **det}
        print(f"   {engine:17s} raw {raw:.2e} (conf {raw_conf:.2e})  "
              f"match {det['matched']}/{det['total']}  "
              f"dbox {det['dbox_px']:.2e}px  dconf {det['dconf']:.2e}", flush=True)

    # The framework's own PyTorch predict() against the ONNX Runtime path.
    ort = detectors["onnxruntime"]
    stats = []
    for path, img in zip(parity_paths, images):
        mine = model.predict(str(path), conf=args.conf)[0]
        stats.append(match(_as_dict(mine), _as_dict(ort.predict_results(
            img, score_threshold=args.conf)), args.match_iou))
    row["framework_vs_onnxruntime"] = _merge(stats)

    if args.cpp_dump and row["contract"].get("preprocess", {}).get("resize") == "letterbox":
        row["cpp_vs_python"] = cpp_parity(args.cpp_dump, files["onnx"], ort, parity_paths,
                                          workdir, args.conf, args.match_iou)

    if row["weights"].startswith("pretrained") and args.map_images:
        row["map"] = {}
        for engine, detector in detectors.items():
            row["map"][engine] = coco_map(detector, coco["paths"][: args.map_images],
                                          coco["infos"][: args.map_images], coco["json"],
                                          args.map_conf)
            print(f"   mAP {engine:17s} {row['map'][engine]['map50_95']:.4f}", flush=True)

    lat_images = [to_runtime_image(str(p)) for p in coco["paths"][: args.latency_images]]
    row["latency"] = {}
    for engine, detector in detectors.items():
        row["latency"][engine] = latency(detector, lat_images, args.warmup, args.runs, args.conf)
        print(f"   latency {engine:17s} {row['latency'][engine]['total_ms']:.1f} ms", flush=True)
    row["framework_latency"] = _framework_latency(model, coco["paths"][: args.latency_images],
                                                  args)

    if args.memory:
        row["memory"] = {engine: _memory_probe(name, engine, files, args)
                         for engine in sessions}
    return row


def _framework_latency(model, paths, args) -> dict:
    from PIL import Image

    pil = [Image.open(p).convert("RGB") for p in paths]
    for i in range(args.warmup):
        model.predict(pil[i % len(pil)], conf=args.conf)
    samples = []
    for i in range(args.runs):
        start = time.perf_counter()
        model.predict(pil[i % len(pil)], conf=args.conf)
        samples.append((time.perf_counter() - start) * 1e3)
    return {"total_ms": statistics.median(samples)}


# -- memory probe (fresh process per backend) ---------------------------------------

def _memory_probe(name, engine, files, args) -> dict:
    command = [sys.executable, str(Path(__file__).resolve()), "--probe", name, engine,
               "--threads", str(args.threads), "--native-imgsz", str(args.native_imgsz),
               "--coco-images", args.coco_images, "--coco-json", args.coco_json,
               "--probe-files", json.dumps({k: str(v) for k, v in files.items() if v})]
    if args.native_weights:
        command += ["--native-weights", args.native_weights]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    if done.returncode != 0 or not lines:
        return {"error": done.stderr.strip()[-300:]}
    return json.loads(lines[-1])


def _peak_rss_mb() -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024.0
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_probe(args) -> int:
    name, engine = args.probe
    files = {k: Path(v) for k, v in json.loads(args.probe_files).items()}
    paths = sorted(Path(args.coco_images).glob("*.jpg"))[:20]
    from lofop.runtime.detector import to_runtime_image

    info = GraphInfo(files["onnx"])
    if engine == "pytorch":
        args.seed = 0
        _, module, _, _ = load_model(name, args)
        session: Session = TorchSession(info, module, args.threads)
    elif engine == "onnxruntime":
        session = OrtSession(info, files["onnx"], args.threads)
    elif engine.startswith("openvino"):
        session = OpenVinoSession(info, files["openvino"], args.threads,
                                  "f32" if engine == "openvino" else None)
    else:
        ort = OrtSession(info, files["onnx"], args.threads)  # output shapes only
        det = runtime_detector(files["onnx"], ort)
        shapes = [o.shape for o in ort.run_all(model_input(det, to_runtime_image(str(paths[0]))))]
        del det, ort
        session = LiteRtSession(info, files["litert"], args.threads, shapes)
    detector = runtime_detector(files["onnx"], session)
    for path in paths:
        detector.predict_results(str(path))
    print(json.dumps({"peak_rss_mb": _peak_rss_mb(), "torch_imported": "torch" in sys.modules}))
    return 0


# -- licence guardrail ----------------------------------------------------------------

_GUARDRAIL_SCRIPT = r"""
import json, sys, time
from lofop import LOFOP
from lofop.core.exceptions import ModelError
from lofop.zoo import ADAPTER_MODELS, EXCLUDED_MODELS, adapter_spec
refused, times = [], []
for name in sorted(EXCLUDED_MODELS):
    start = time.perf_counter()
    try:
        LOFOP(name)
    except ModelError:
        refused.append(name)
    times.append((time.perf_counter() - start) * 1e3)
offered = [n for n in ADAPTER_MODELS if adapter_spec(n).license in ("Apache-2.0", "MIT")]
heavy = [m for m in ("torch", "transformers", "rfdetr") if m in sys.modules]
print(json.dumps({"excluded": len(EXCLUDED_MODELS), "refused": len(refused),
                  "max_ms": max(times), "median_ms": sorted(times)[len(times) // 2],
                  "heavy_modules_imported": heavy, "adapters_offered": len(ADAPTER_MODELS),
                  "adapters_permissive": len(offered)}))
"""


class _StandIn:
    """An object with rfdetr's model interface that reports a chosen licence."""

    def __init__(self, licence: str) -> None:
        import types

        self.model_config = types.SimpleNamespace(license=licence, resolution=64,
                                                  num_select=7, means=None, stds=None)
        self.class_names = ["person", "car"]


def guardrail_check() -> dict:
    """Name-level refusals (in a fresh process, so module imports can be seen)
    and the licence-level check on a model reporting each licence."""
    done = subprocess.run([sys.executable, "-c", _GUARDRAIL_SCRIPT], capture_output=True,
                          text=True, check=False, cwd=str(REPO_ROOT))
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("{")]
    names = json.loads(lines[-1]) if lines else {"error": done.stderr[-300:]}

    from lofop import LOFOP
    from lofop.core.exceptions import ModelError

    verdicts = {}
    for licence in ("Apache-2.0", "MIT", "MIT License", "AGPL-3.0", "GPL-3.0", "PML-1.0",
                    "DINOv3 License", "CC-BY-NC-4.0", ""):
        try:
            LOFOP("rfdetr-nano", rf_model=_StandIn(licence), device="cpu")
            verdicts[licence or "(none)"] = "loaded"
        except ModelError:
            verdicts[licence or "(none)"] = "refused"
    plus = type("RFDETRPico", (_StandIn,), {})("MIT")
    try:
        LOFOP("rfdetr-nano", rf_model=plus, device="cpu")
        verdicts["class RFDETRPico reporting MIT"] = "loaded"
    except ModelError:
        verdicts["class RFDETRPico reporting MIT"] = "refused"
    return {"names": names, "reported_licence": verdicts}


# -- tables -------------------------------------------------------------------------

def _sci(value) -> str:
    if value is None:
        return "--"
    if value == 0:
        return "0"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"${mantissa}{{\\times}}10^{{{int(exponent)}}}$"


def write_tables(rows: list[dict], output: Path) -> None:
    label = {"onnxruntime": "ORT", "openvino": "OV (f32)", "openvino-default": "OV (default)",
             "litert": "LiteRT", "pytorch": "PyTorch"}
    lines = []
    for r in rows:
        for engine, p in r.get("parity", {}).items():
            lines.append(f"{r['model']} & {label[engine]} & {_sci(p['raw_confident'])} & "
                         f"{p['matched']}/{p['total']} & {_sci(p['dbox_px'])} & "
                         f"{_sci(p['dconf'])} \\\\")
        cpp = r.get("cpp_vs_python")
        if cpp and "error" not in cpp:
            lines.append(f"{r['model']} & C++ SDK$^\\dagger$ & -- & {cpp['matched']}/{cpp['total']}"
                         f" & {_sci(cpp['dbox_px'])} & {_sci(cpp['dconf'])} \\\\")
    (output / "table_parity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = []
    for r in rows:
        for engine, t in r.get("latency", {}).items():
            mem = r.get("memory", {}).get(engine, {})
            rss = f"{mem['peak_rss_mb']:.0f}" if "peak_rss_mb" in mem else "--"
            lines.append(f"{r['model']} & {label[engine]} & {t['preprocess_ms']:.1f} & "
                         f"{t['inference_ms']:.1f} & {t['postprocess_ms']:.2f} & "
                         f"{t['total_ms']:.1f} & {t['fps']:.1f} & {rss} \\\\")
    (output / "table_latency.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = []
    for r in rows:
        if "map" in r:
            cells = " & ".join(f"{r['map'][e]['map50_95']:.3f}" if e in r["map"] else "--"
                               for e in ENGINES)
            lines.append(f"{r['model']} & {cells} \\\\")
    (output / "table_accuracy.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def machine() -> dict:
    import onnxruntime

    info = {"python": platform.python_version(), "platform": platform.platform(),
            "cpu": _cpu_name(), "cores": os.cpu_count(), "onnxruntime": onnxruntime.__version__}
    for module in ("torch", "openvino", "ai_edge_litert", "lofop"):
        try:
            info[module] = __import__(module).__version__
        except Exception:  # noqa: BLE001
            info[module] = None
    return info


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--adapters", nargs="*", default=ADAPTERS)
    parser.add_argument("--native", nargs="*", default=NATIVE)
    parser.add_argument("--native-weights", default=None,
                        help="directory of <model>.pt for the native models")
    parser.add_argument("--native-imgsz", type=int, default=320)
    parser.add_argument("--engines", nargs="*", default=ENGINES)
    parser.add_argument("--coco-images", default=None)
    parser.add_argument("--coco-json", default=None)
    parser.add_argument("--parity-images", type=int, default=20)
    parser.add_argument("--map-images", type=int, default=100)
    parser.add_argument("--map-conf", type=float, default=0.05)
    parser.add_argument("--latency-images", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpp-dump", default=None, help="path to lofop_parity_dump")
    parser.add_argument("--memory", action="store_true", help="peak RSS per backend")
    parser.add_argument("--output", default="runs/jrtip")
    parser.add_argument("--guardrail-only", action="store_true",
                        help="run only the licence-guardrail check")
    parser.add_argument("--probe", nargs=2, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--probe-files", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.probe:
        return run_probe(args)
    if args.guardrail_only:
        result = guardrail_check()
        Path(args.output).mkdir(parents=True, exist_ok=True)
        (Path(args.output) / "guardrail.json").write_text(json.dumps(result, indent=2),
                                                          encoding="utf-8")
        print(json.dumps(result, indent=2))
        return 0

    if not (args.coco_images and args.coco_json):
        parser.error("--coco-images and --coco-json are required")
    if "pytorch" not in args.engines or "onnxruntime" not in args.engines:
        parser.error("--engines must include pytorch (the reference) and onnxruntime")
    gt = json.loads(Path(args.coco_json).read_text(encoding="utf-8"))
    infos = sorted(gt["images"], key=lambda i: i["id"])
    coco = {"json": Path(args.coco_json), "infos": infos,
            "paths": [Path(args.coco_images) / i["file_name"] for i in infos]}
    output = Path(args.output)
    workdir = output / "exports"
    workdir.mkdir(parents=True, exist_ok=True)
    results = {"machine": machine(), "settings": {k: v for k, v in vars(args).items()
                                                  if not k.startswith("probe")},
               "guardrail": guardrail_check(), "models": []}
    for name in [*args.adapters, *args.native]:
        print(f"== {name}", flush=True)
        t = time.perf_counter()
        try:
            row = evaluate_model(name, args, coco, workdir)
        except Exception as error:  # noqa: BLE001 -- one model failing is a result too
            traceback.print_exc()
            row = {"model": name, "error": f"{type(error).__name__}: {error}"[:500]}
        row["wall_s"] = time.perf_counter() - t
        results["models"].append(row)
        (output / "results.json").write_text(json.dumps(results, indent=2, default=str),
                                             encoding="utf-8")
        write_tables([r for r in results["models"] if "error" not in r], output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
