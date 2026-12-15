"""Deployment parity gate (C7): fuse(), ONNX Runtime, OpenVINO and TFLite agree with PyTorch.

For each model (untrained, or with the weights ``benchmarks/core_sanity.py``
saved) and a few real letterboxed images, the gate compares the raw graph
outputs of:

* ``fuse()`` -- batch-norms (and RepConv branches) folded -- against the
  unfused PyTorch model;
* the ONNX export of the fused model, run by ONNX Runtime and by OpenVINO,
  against the unfused PyTorch model;
* the LiteRT (TFLite) export, run by the LiteRT interpreter, when
  ``litert-torch`` is installed (``pip install "lofop[litert]"``).

Raw differences are absolute for values up to 1 and relative above
(``lofop.deploy.onnx_export.scaled_difference``). It then compares
*detections*: ``predict`` in PyTorch against ``predict`` on the ONNX file
through the torch-free runtime, matched one to one by label and box IoU
(and mask IoU for segmentation). A model passes when every raw difference is
at most ``--tolerance`` and at least ``--min-match`` of the detections match.

Untrained models score nearly every location the same, so ranking among
near-ties can differ between runtimes; pass ``--weights`` (a directory of
``<model>.pt``) for a meaningful detection match::

    python benchmarks/core_sanity.py --images 16 --epochs 25 --device cpu --output runs/cs
    python benchmarks/parity_gate.py --weights runs/cs --images 8
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CORE_MODELS = ["lofop-n", "lofop-n-v21", "lofop-s", "lofop-s-v21", "lofop-seg",
               "lofop-seg-v21", "lf-detr-n", "lf-detr-n-v21"]


def _images(data: str, count: int):
    import numpy as np
    from PIL import Image

    from lofop.sdk import _load_split

    split = _load_split(data, "val")
    return [np.asarray(Image.open(split.image_path(sample)).convert("RGB"))
            for sample in split.samples[:count]]


def _tensor(image, size: int):
    import numpy as np
    import torch

    from lofop.ops.preprocess import letterbox

    height, width = image.shape[:2]
    flat, _ = letterbox(np.ascontiguousarray(image), width, height, size=size)
    return torch.frombuffer(bytearray(flat), dtype=torch.float32).reshape(1, 3, size, size)


def _raw_diff(wrapper, example, actual) -> float:
    import torch

    from lofop.deploy.onnx_export import scaled_difference

    with torch.inference_mode():
        expected = wrapper.reference(example, list(actual))
    return max(float(scaled_difference(want, torch.as_tensor(got)))
               if want.numel() else 0.0 for want, got in zip(expected, actual))


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_detections(want, got, *, iou: float = 0.9) -> tuple[int, int, float | None]:
    """``(matched, total, mean mask IoU)``: greedy one-to-one, same label, box IoU >= iou."""
    import numpy as np

    used, matched, mask_ious = set(), 0, []
    want_boxes, got_boxes = np.asarray(want.boxes), np.asarray(got.boxes)
    for i in range(len(want_boxes)):
        best, best_iou = None, iou
        for j in range(len(got_boxes)):
            if j in used or int(got.labels[j]) != int(want.labels[i]):
                continue
            overlap = _iou(want_boxes[i], got_boxes[j])
            if overlap >= best_iou:
                best, best_iou = j, overlap
        if best is None:
            continue
        used.add(best)
        matched += 1
        if want.masks is not None and got.masks is not None:
            a, b = np.asarray(want.masks[i]), np.asarray(got.masks[best])
            union = np.logical_or(a, b).sum()
            mask_ious.append(float(np.logical_and(a, b).sum() / union) if union else 1.0)
    total = max(len(want_boxes), len(got_boxes))
    return matched, total, (sum(mask_ious) / len(mask_ious)) if mask_ious else None


def _openvino_outputs(path: Path, example):
    import openvino

    # f32: OpenVINO's CPU plugin defaults to bfloat16 where the CPU supports
    # it, which is a precision choice, not an export fault (measured ~1e-2
    # on LF-DETR's query scores here, against ~2e-7 at f32).
    compiled = openvino.Core().compile_model(str(path), "CPU",
                                             {"INFERENCE_PRECISION_HINT": "f32"})
    result = compiled({0: example.numpy()})
    return [result[output] for output in compiled.outputs]


def _tflite_outputs(path: Path, example):
    from ai_edge_litert.interpreter import Interpreter

    interpreter = Interpreter(str(path))
    runner = interpreter.get_signature_runner()
    result = runner(args_0=example.numpy())
    return [result[f"output_{index}"] for index in range(len(result))]


def gate_model(name: str, args, images, workdir: Path) -> dict:
    import torch

    from lofop import LOFOP, Detector
    from lofop.deploy.onnx_export import as_export_module

    weights = Path(args.weights) / f"{name}.pt" if args.weights else None
    if weights is not None and weights.is_file():
        detector = Detector.load(weights, image_size=args.imgsz, device="cpu")
        source = "trained"
    else:
        torch.manual_seed(args.seed)
        detector = Detector(name, image_size=args.imgsz, device="cpu")
        source = "untrained"
    model = detector.model.eval()
    examples = [_tensor(image, args.imgsz) for image in images]
    reference = as_export_module(model)
    fused_detector = copy.deepcopy(detector).fuse()
    fused_wrapper = as_export_module(fused_detector.model)

    fuse_diff = 0.0
    for example in examples:
        with torch.inference_mode():
            actual = [t.numpy() for t in fused_wrapper(example)]
        fuse_diff = max(fuse_diff, _raw_diff(reference, example, actual))

    # The gate measures every backend itself against --tolerance, so the
    # exporter's own stricter check (1e-4) is skipped here.
    onnx_path = fused_detector.export(workdir / f"{name}.onnx", verify=False)
    import onnxruntime

    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_diff = max(_raw_diff(reference, ex, session.run(None, {"images": ex.numpy()}))
                   for ex in examples)
    try:
        ov_diff: float | str = max(_raw_diff(reference, ex, _openvino_outputs(onnx_path, ex))
                                   for ex in examples)
    except ImportError:
        ov_diff = "skipped (no openvino)"

    tflite: float | str
    try:
        tflite_path = fused_detector.export(workdir / f"{name}.tflite", format="litert")
        tflite = max(_raw_diff(reference, ex, _tflite_outputs(tflite_path, ex))
                     for ex in examples)
    except ImportError:
        tflite = "skipped (pip install litert-torch)"

    rate, matched, total, mask_iou = _detection_rate(detector, LOFOP(str(onnx_path)), images, args)
    numeric = [d for d in (fuse_diff, ort_diff, ov_diff, tflite) if isinstance(d, float)]
    passed = max(numeric) <= args.tolerance and rate >= args.min_match
    return {"model": name, "weights": source, "fuse_diff": fuse_diff, "ort_diff": ort_diff,
            "openvino_diff": ov_diff, "tflite_diff": tflite, "det_match": rate,
            "matched": matched, "detections": total, "mask_iou": mask_iou,
            "passed": bool(passed)}


def _detection_rate(detector, runtime, images, args):
    matched = total = 0
    mask_ious = []
    for image in images:
        want = detector.predict(image, conf=args.conf)[0]
        got = runtime.predict(image, conf=args.conf)[0]
        m, t, mask_iou = match_detections(want, got, iou=args.match_iou)
        matched, total = matched + m, total + t
        if mask_iou is not None:
            mask_ious.append(mask_iou)
    rate = matched / total if total else 1.0
    return rate, matched, total, (sum(mask_ious) / len(mask_ious)) if mask_ious else None


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.2e}" if value < 0.01 else f"{value:.3f}"
    return "-" if value is None else str(value)


def table(rows: list[dict]) -> str:
    lines = ["| model | weights | fuse() max diff | ONNX Runtime max diff | OpenVINO max diff "
             "| TFLite max diff | detections matched (ORT) | mask IoU | verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['weights']} | {_fmt(r['fuse_diff'])} | {_fmt(r['ort_diff'])} "
            f"| {_fmt(r['openvino_diff'])} | {_fmt(r['tflite_diff'])} "
            f"| {r['matched']}/{r['detections']} ({r['det_match']:.1%}) "
            f"| {_fmt(r['mask_iou'])} | {'pass' if r['passed'] else 'FAIL'} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="*", default=CORE_MODELS)
    parser.add_argument("--weights", default=None, help="directory of <model>.pt to load")
    parser.add_argument("--data", default="coco128", help="images to test on (val split)")
    parser.add_argument("--images", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--match-iou", type=float, default=0.9)
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--min-match", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="runs/parity_gate")
    args = parser.parse_args(argv)

    images = _images(args.data, args.images)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in args.models:
            print(f"== {name}", flush=True)
            rows.append(gate_model(name, args, images, Path(tmp)))
            print(table(rows[-1:]), flush=True)
    (output / "parity_gate.json").write_text(json.dumps(rows, indent=2, default=str),
                                             encoding="utf-8")
    text = table(rows)
    (output / "parity_gate.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
