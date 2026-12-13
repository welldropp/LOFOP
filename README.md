# LOFOP

[![ci](https://github.com/tedo001/LOFOP/actions/workflows/ci.yml/badge.svg)](https://github.com/tedo001/LOFOP/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/lofop.svg)](https://pypi.org/project/lofop/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

**LOFOP** is a modular, enterprise-grade computer vision framework built on PyTorch, with its own
original detector: **LOFOP-Detect**. It is an independent design and implementation that follows
modern computer-vision engineering practices while remaining self-contained.

> **Status:** published on [PyPI](https://pypi.org/project/lofop/) (`pip install lofop`).
> Core engine, data subsystem (with visualization), three-tier native ops (Python /
> C++ / optional CUDA), the LOFOP-Detect family (detection + segmentation + pose
> variants), training engine (schedulers, early stopping, strong augmentation), full
> CLI, Python SDK, LF-DETR (native NMS-free transformers), RT-DETR / RF-DETR adapters,
> verified ONNX (fixed + dynamic shapes) / TensorRT / OpenVINO / LiteRT / TorchScript export,
> a torch-free Python runtime and a C++17 SDK that return the same detections.
> 1,016 tests (GPU-only TensorRT checks skip without the hardware) with a coverage-gated CI. See
> [`docs/architecture.md`](docs/architecture.md) for the subsystem map and
> [`CHANGELOG.md`](CHANGELOG.md) for release history.

📖 **New here?** Read the [Operator's Manual](MANUAL.md) for installing, training, exporting
and troubleshooting — or the **[SDK Book](SDK_BOOK.md)** for the complete Python API, from
your first detection through tracking, NMS-free models, deployment and extending LOFOP.

## Unreleased (since 1.3.0)

- **Real-time inference**: `predict(source, show=True, classes=["person"], vid_stride=2)`
  on images, folders, videos, webcams (`0`) and RTSP streams; `track()` takes the same
  options. Also `Results.show()` and `Results.save_crop()`.
- **Torch-style device and precision**: `LOFOP("lofop-s").cuda().half().eval()`, plus
  `to()`, `cpu()` and `float()`.
- **`lofop predict`** takes any model (a variant name, `.pt` or `.onnx`) and any source,
  with `--conf`, `--classes`, `--vid-stride`, `--save`, `--save-dir` and `--show`.
- **The C++ SDK refuses graphs it cannot decode** (RT-DETR / RF-DETR) with a clear error,
  rather than returning no boxes.
- The quality benchmark scores at the evaluation threshold again.

## What's new in 1.3.0

- **LF-DETR** (`lf-detr-n`, `-s`, `-ex`): LOFOP's own NMS-free transformer family
  (LumenNet backbone, LumenEncoder neck, LumenHead decoder with encoder-side query
  selection). Its ONNX graph carries `output_format: query`, so the PyTorch model, the
  torch-free runtime and the C++ SDK all decode it with **no NMS** and agree on the result.
- **One `LOFOP(...)` entry point** for variant names, configs, `.pt` checkpoints and
  exported `.onnx` files. Task-aware names (`lofop-n/s/m/ex`, `lofop-seg`, `lofop-pos`),
  with the earlier `lofop-detect-*` names still accepted.
- **More export targets**: OpenVINO, LiteRT/TFLite and TorchScript join ONNX and
  TensorRT, for detection, segmentation and pose. Segmentation and pose ONNX graphs
  decode in the torch-free runtime too.
- **RT-DETR and RF-DETR adapters** (Apache-2.0, via `transformers` and `rfdetr`). The
  non-Apache `rfdetr[plus]` weights are refused with a `ModelError`.
- **One confidence rule everywhere**: every path (PyTorch, `lofop.runtime`, C++, the
  native and CUDA kernels) now defaults to **0.25** and keeps a score **at or above**
  the threshold (`>=`). The PyTorch dense models used 0.05 before, so they returned more
  boxes than their own exports. Evaluation still scores at 0.05 (`EVAL_SCORE_THRESHOLD`),
  so reported mAP is unchanged.
- **Zero-config C++ SDK**: it reads the `class_names` and `image_size` an export stores,
  so detections carry their names and dynamic-shape graphs run at their trained size
  with no side files (`lofop_detector_class_name` in the C ABI).
- **Faster query-model training**: the rectangular assignment solver matches 3 objects to
  300 queries in under a millisecond, down from about 0.3 s.
- Python 3.10-3.13 in CI. One version, `1.3.0`, across the package, the C++ SDK and the
  docs. Full list: [`CHANGELOG.md`](CHANGELOG.md).

## What works today

- **Datasets** — COCO, YOLO, and VOC support through one canonical model: any-to-any conversion,
  validation (degenerate/out-of-bounds boxes, missing files, dangling categories), statistics,
  and torch-free visualization (`lofop dataset show` / `lofop.data.draw_boxes`).
- **LOFOP-Detect** — an original anchor-free detector (RidgeNet backbone, DeltaFusion neck with
  attention only on the cheap stride-32 level, ApexHead with an IoU-quality branch, dynamic top-k
  label assignment). Variants are pure config: `mb-n` 0.9M, `mb-s` 3.5M, `n` 1.8M, `s` 5.1M, `m` 11.0M, `ex` 21.7M
  params (v2: RidgeNetV2/SwiftNetV2, DeltaFusionV2, CIoU + DFL); the 1.2 models stay as `*-v1`.
  Design + trade-offs: [`docs/lofop-detect.md`](docs/lofop-detect.md).
- **Instance segmentation** — `lofop-detect-{n,s,ex}-seg`: a prototype-based mask branch
  (StencilHead) on the same detector; trains from COCO polygons through the same SDK/CLI and
  attaches per-detection masks at inference.
- **Pose estimation** — `lofop-detect-{n,s,ex}-pose`: an offset-based keypoint branch
  (VertexHead, `num_keypoints` configurable); trains from COCO keypoints and attaches
  per-detection `(x, y, visibility)` skeletons.
- **LF-DETR, native NMS-free transformers** — `lf-detr-{n,s,ex}`: a hybrid
  convolution/attention backbone (LumenNet), a transformer encoder neck (LumenEncoder) and
  a decoder with encoder-side query selection (LumenHead), trained with one-to-one
  matching, so inference emits one box per object and runs **no suppression pass at
  all**. Exports to ONNX, TensorRT, OpenVINO, LiteRT and TorchScript; PyTorch, the
  torch-free runtime and the C++ SDK return the same detections.
- **Slate-head NMS-free variants** — `lofop-{q-n,q-s,mbq-n}`: 100 learned query slots
  (SlateHead) on the dense family's backbone; lighter than LF-DETR, also exportable.
- **Edge backbone** — `backbone/SwiftNet`: inverted residuals with squeeze-excite on the
  deepest stages and ReLU6 for clean INT8 quantisation. Variants `mb-n`, `mb-s`, `mbq-n`.
- **Tracking** — `Detector.track(frames)` assigns persistent identities using an original
  constant-velocity Kalman filter over `[cx, cy, w, h]` and IoU association running on
  LOFOP's native kernel. Confidence-tiered: low-confidence detections sustain tracks
  through occlusion but never create them. Opt-in: `pip install "lofop[tracking]"`.
- **supervision bridge** — `detections.to_supervision()` hands LOFOP output to the
  supervision ecosystem through its public API; nothing is vendored.
- **Python SDK** — `from lofop import LOFOP`: one entry point that opens a variant name,
  config, self-describing `.pt` checkpoint, or exported `.onnx` file (torch-free), with the
  same `predict()` (streaming, folders, videos, per-class `conf`) and `track()` either way,
  returning one `Results` type. Build, train (`TrainConfig` or flat keywords), evaluate, and
  export through a pluggable `EXPORTERS` registry. Full reference: [`docs/sdk.md`](docs/sdk.md).
- **Training** — AMP, EMA weights, config-driven LR schedulers (`warmup_cosine`,
  `warmup_linear`, `constant`, `step`), early stopping, an optional TensorBoard hook,
  gradient clipping, atomic checkpointing with resume, an opt-in strong-augmentation recipe
  (2x2 mosaic + color jitter, original tensor-native ops), and a COCO-protocol evaluator
  (mAP@50, mAP@50:95, precision, recall, F1, per-class precision/recall, confusion matrix).
- **Three-tier native ops** — IoU, class-aware NMS, Soft-NMS, and dense decode with a
  verified-identical Python fallback (a compiler is never required), a C++ fast path (20-200x;
  g++/clang on Linux/macOS, MinGW/clang/MSVC on Windows), and an optional CUDA tier
  (`build_native(cuda=True)`, needs nvcc) for the parallel ops on NVIDIA GPUs.
  `lofop.ops.backend()` reports the active tier: `cuda` > `native` > `python`.
- **Benchmarking** — `lofop benchmark` renders the standard metric table (mAP, FPS, params,
  FLOPs, model size) with optional CSV/JSON output (`--results-dir`), and never prints a
  number that was not actually measured.
- **Experiment tracking (MLOps)** — `with lofop.mlops.track("runs/registry"):` records every
  training run (settings, environment, per-epoch history, best/final metrics) as plain JSON
  through the event bus; inspect with `lofop runs list / show / compare`. Torch-free.
- **Export: ONNX, TensorRT, OpenVINO, LiteRT, TorchScript** — `lofop export` writes a
  numerically verified ONNX graph (network + box decoding; `--dynamic` for variable input
  sizes, verified at two resolutions), a TensorRT engine (`--format tensorrt --fp16`) via that
  same ONNX, or an OpenVINO / LiteRT (`tflite`) / TorchScript model. Every export records its
  class names, image size, task and output format, so runtimes need no side files;
  `postprocess_dense` finishes inference torch-free with the C++ NMS, so serving hosts need only a
  runtime + the LOFOP core. Details: [`docs/deploy.md`](docs/deploy.md).
- **C++ SDK + torch-free Python runtime** — the same detector runs from either language on one
  exported model: `lofop::Detector model("model.onnx")` in C++ (no Python in the artifact) and
  `from lofop.runtime import Detector` in Python (no torch). Both bind the *same* kernels
  (letterbox, dense decode, class-aware NMS), so they cannot drift. Both read the class names,
  input size and output format (dense or NMS-free) from the model, and both default to a 0.25
  confidence threshold kept with `>=`. A C ABI
  (`lofop/lofop_c.h`) carries the same pipeline to Go/Rust/C#/Java. Details:
  [`docs/cpp-sdk.md`](docs/cpp-sdk.md).
- **Deployment scaffolding** — CPU / CUDA / ONNX Runtime Docker images ([`docker/`](docker/README.md)).

## Installation

```bash
pip install lofop            # the whole framework, from PyPI
yay -S lofop                 # Arch Linux (AUR)
```

`pip install lofop` brings the training engine (PyTorch, torchvision), ONNX
export and the torch-free runtime (onnx, onnxruntime, numpy, OpenCV), and the
Apache-2.0 RT-DETR / RF-DETR adapters (transformers, rfdetr). Heavy libraries
load lazily: `import lofop` and `LOFOP("model.onnx")` never import torch or
transformers.

```python
from lofop import LOFOP, list_models

model = LOFOP("lofop-s")             # native: lofop-n/s/m/ex, lofop-seg, lofop-pos, ...
model = LOFOP("rtdetr-l")            # RT-DETR (transformers, Apache-2.0)
model = LOFOP("rfdetr-seg-small")    # RF-DETR (rfdetr, Apache-2.0)
model = LOFOP("runs/export/model.onnx")   # any export, torch-free
print(list_models())
```

The non-Apache rfdetr[plus] models (`rfdetr-atto`, `-femto`, `-pico`, `-xl`,
`-2xl`) are refused by design, so everything `LOFOP(...)` loads stays
Apache-2.0. The earlier `lofop-detect-*` variant names keep working.

Optional extras:

```bash
pip install "lofop[edge]"        # TensorRT + OpenVINO + LiteRT toolchains
pip install "lofop[openvino]"    # OpenVINO only (also: tensorrt, litert)
pip install "lofop[tensorboard]" # + tensorboard, for the training hook
pip install "lofop[supervision]" # + supervision, for the ecosystem bridge
python -c "from lofop.ops import build_native; build_native()"   # optional C++ fast path
```

Export formats: `onnx` (default), `tensorrt`/`engine`, `openvino`,
`litert`/`tflite`, `torchscript` -- for detection, segmentation and pose
models. Every export records its class names, image size, task and version.

From a source checkout instead:

```bash
pip install -e ".[dev]"          # framework + dev tools (pytest, ruff, build, twine)
```

Requires Python 3.10+. The core, data, runtime and ops layers stay torch-free
at import, so an inference host can run exported models without loading
PyTorch. Maintainer release steps live in [`docs/packaging.md`](docs/packaging.md).

## Quickstart

**Dataset tools** (no torch needed):

```bash
lofop dataset convert  --from coco --source instances.json --to yolo --target out/
lofop dataset validate --format yolo --source out/            # exit 1 on errors
lofop dataset stats    --format coco --source instances.json -o stats.md
lofop dataset show     --format coco --source instances.json -o vis/ --limit 10
```

**Train and benchmark** (five-minute CPU demo that fills the metric table end to end):

```bash
python examples/train_shapes.py --epochs 30 --workdir runs/shapes
lofop benchmark --config lofop/configs/lofop-detect/n.yaml --config lofop/configs/lofop-detect/s.yaml -o table.md
lofop predict  --model n --checkpoint runs/shapes/checkpoints/best.pt --source image.png
lofop predict  --model model.onnx --source clip.mp4 --classes person --vid-stride 2 --save
lofop evaluate --config n --checkpoint runs/shapes/checkpoints/best.pt --format coco --source val.json
lofop export --config lofop/configs/lofop-detect/n.yaml --checkpoint runs/shapes/checkpoints/best.pt -o model.onnx
lofop export --config lofop/configs/lofop-detect/n.yaml --format tensorrt --fp16 -o model.engine   # NVIDIA GPU
lofop doctor   # environment + backend diagnostics
```

Measured on the fixed-protocol benchmark (`benchmarks/quality_benchmark.py`, 30 CPU epochs,
128px shapes): mAP@50 0.92, best F1 0.90, 0.8 false positives/image at conf 0.25, 115 FPS
end-to-end predict. Accuracy on a real dataset awaits a full GPU training run — the protocol
is documented in `docs/lofop-detect.md`, and the table renders `-` until numbers are measured.

**Python SDK** — the one-import path ([full reference](docs/sdk.md)):

```python
from lofop import LOFOP, Detector

model = LOFOP("lofop-detect-s", num_classes=2)
model.train(data="data.yaml", epochs=100, imgsz=640)
for result in model.predict("photos/", stream=True, conf={"cat": 0.5}):
    print(result.names, result.scores, result.speed)
LOFOP(model.export(format="onnx")).predict("photo.jpg")   # torch-free, same Results

det = Detector("lofop-detect-ex", num_classes=2, class_names=["cat", "dog"])
det.train(data_format="coco", train_source="train.json", image_root="images/", epochs=100)
for hit in det.predict("photo.jpg"):                  # boxes in original image coordinates
    print(hit.boxes, hit.scores, hit.labels)
det.export("model.onnx")

# LF-DETR: a native NMS-free transformer; its export needs no NMS anywhere
nms_free = Detector("lf-detr-s", num_classes=2)
nms_free.export("lf-detr-s.onnx")

# Tracking across frames (pip install "lofop[tracking]")
for frame in det.track(frame_paths):
    print(frame.tracker_ids, frame.boxes)
```

**Deploy in C++ or Python** — one exported model, two runtimes ([full guide](docs/cpp-sdk.md)):

```cpp
#include <lofop/lofop.hpp>                       // no Python, no PyTorch
lofop::Detector model("model.onnx");
for (const auto& hit : model.predict("image.ppm"))   // names come from the model
    std::cout << hit.name << ' ' << hit.confidence << '\n';
```

```python
from lofop.runtime import Detector               # no PyTorch
model = Detector("model.onnx")
for hit in model.predict("image.jpg"):
    print(hit.name, hit.confidence, hit.box)
```

Every path defaults to a confidence threshold of **0.25** and keeps a score equal to it.
Change it per call with `conf=` (Python) or `options.score_threshold` (C++).

Lower-level control remains fully public — registries, `Config`, `Trainer`, and the deploy
functions are the same objects the SDK uses:

```python
from lofop import Config, HUB
import lofop.models                                   # registers model components

cfg = Config.load("lofop/configs/lofop-detect/s.yaml")
model = HUB.build(cfg.model)                          # ready LofopDetect
```

Custom components plug in without touching the framework:

```python
from lofop.registries import BACKBONES

@BACKBONES.register()
class MyNet: ...
# then in YAML:  backbone: {type: backbone/MyNet, ...}
```

## Repository layout

```
lofop/
  core/          # registry, config, events, plugins, logging, exceptions (torch-free)
  data/          # canonical dataset model, COCO/YOLO/VOC adapters, validator, statistics
  models/        # LOFOP-Detect, LF-DETR (lf_detr.py), query models, RT-/RF-DETR adapters
  training/      # trainer, EMA, checkpoints, torch data bridge, COCO-protocol evaluator
  deploy/        # ONNX/TensorRT/OpenVINO/LiteRT/TorchScript export, torch-free post-processing
  ops/ + csrc/   # native C++/CUDA IoU, NMS, Soft-NMS, decode + assignment solver
  tracking/      # Kalman motion model, IoU association, LofopTracker (opt-in extra)
  utils/         # model benchmarking (metric table, FLOPs, FPS)
  api.py         # LOFOP(...): one entry point for names, configs, .pt and .onnx
  sdk.py         # high-level Python SDK: the Detector class (docs/sdk.md)
  zoo.py         # model names, aliases, list_models() and the license guardrail
  mlops/         # experiment registry (lofop runs list / show / compare)
  runtime/       # torch-free ONNX inference: Detector, Detection, Image
  csrc/          # C++ kernels: box ops + shared letterbox preprocessing
  configs/       # packaged model family definitions (LOFOP-Detect, query, LF-DETR)
  cli.py         # `lofop` command: dataset / train / benchmark / export
cpp/             # C++ inference SDK (CMake): headers, C ABI, tests, example
configs/         # training config examples
docker/          # CPU, CUDA, and ONNX Runtime images
docs/            # architecture, per-module references, LOFOP-Detect design doc
benchmarks/      # reusable performance measurement scripts
examples/        # end-to-end runnable demos
tests/           # pytest suite mirroring the package layout (1,016 tests)
```

## Development

```bash
python -m pytest                                   # run the test suite
ruff check lofop tests benchmarks examples scripts # lint
python scripts/check_version_sync.py               # one version everywhere
cmake -S cpp -B build && cmake --build build && ctest --test-dir build   # C++ SDK
python benchmarks/bench_core.py -o report.md       # core engine micro-benchmarks
python benchmarks/bench_ops.py                     # C++ vs Python ops speedups
python benchmarks/bench_detect.py                  # detector params + latency
python benchmarks/run_suite.py                     # full suite -> results.md/.csv/.json
```

Every push and pull request runs the full test suite (Python 3.10/3.11/3.12/3.13, native C++ ops
built), lint, a version-consistency check, and a distribution build check via GitHub Actions
([`.github/workflows/ci.yml`](.github/workflows/ci.yml)), so `main` stays releasable.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and the quality gates,
[CHANGELOG.md](CHANGELOG.md) for release notes, and [SECURITY.md](SECURITY.md) for reporting
vulnerabilities. Bug reports and feature requests use the issue templates.

## Roadmap

Ordered by expected return: published pretrained checkpoints for LOFOP and LF-DETR
(GPU training runs), mask/keypoint evaluation metrics, C++ SDK decoding of masks and
keypoints, then REST serving. The full
subsystem map with per-phase status lives in [`docs/architecture.md`](docs/architecture.md).

## Authors

DURGAMANI SASIKUMAR and Nishanandhini A. (Assistant Professor).

## License

Apache License 2.0. See [LICENSE](LICENSE).
