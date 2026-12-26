# LOFOP

[![ci](https://github.com/tedo001/LOFOP/actions/workflows/ci.yml/badge.svg)](https://github.com/tedo001/LOFOP/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/lofop.svg)](https://pypi.org/project/lofop/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)

**LOFOP** is a modular computer vision framework built on PyTorch, with its own detector family,
**LOFOP-Detect**: an independent implementation that combines published methods, which are
[credited below](#published-methods).

> **Status:** this is version **1.3.4**; [PyPI](https://pypi.org/project/lofop/) shows the latest
> published release (`pip install lofop`).
> **There are no pretrained weights for the native models yet**, so `pretrained=True` does not work
> for them and they have no COCO accuracy result: [details](#pretrained-weights).
> Core engine, data subsystem (with visualization), three-tier native ops (Python /
> C++ / optional CUDA), the LOFOP-Detect family (with an optional NMS-free decode by consistent
> dual assignment, plus segmentation and pose variants), training engine (schedulers, early
> stopping, strong augmentation), full
> CLI, Python SDK, LF-DETR (native NMS-free transformers),
> RT-DETR / RF-DETR / D-FINE adapters, Grounding DINO open-vocabulary
> detection, OCR (native lofop-ocr + PP-OCR / docTR / TrOCR adapters),
> verified ONNX (fixed + dynamic shapes) / OpenVINO / LiteRT / torch.export export,
> a torch-free Python runtime and a C++17 SDK that return the same detections.
> 1,500+ tests with a coverage-gated CI. See
> [`docs/architecture.md`](docs/architecture.md) for the subsystem map and
> [`CHANGELOG.md`](CHANGELOG.md) for release history.

📖 **New here?** Read the [Operator's Manual](MANUAL.md) for installing, training, exporting
and troubleshooting — or the **[SDK Book](SDK_BOOK.md)** for the complete Python API, from
your first detection through tracking, NMS-free models, deployment and extending LOFOP.

## What's new in 1.3.4

> **A security release: update as soon as you can.** Version 1.3.3 and older are affected.
> [`SECURITY.md`](SECURITY.md) lists what LOFOP checks and what you must still trust.

- **Dataset downloads** are checked against known checksums and cannot write outside the dataset
  folder. Before, a manipulated `coco128` download could overwrite any file of the user.
- **Safe minimum versions**: PyTorch 2.10, transformers 5.10, Pillow 13 and others. Older ones have
  known holes, some of which let a model file run code.
- **Damaged ONNX models** are refused by the C++ SDK and `lofop.runtime` instead of read out of bounds.
- **Tokens and camera passwords** no longer appear in error messages and file names.
- **The check after an ONNX export refuses NaN**, and a resumed training run keeps its best model.

**After the update:** run `build_native()` once if you use the compiled ops, and export ONNX models
again that you made with onnxscript before 0.5.7.

**On an Intel Mac, `pip` keeps installing the affected 1.3.3 without an error**, because PyTorch 2.10
has no packages for it. `lofop version` shows what you have.

## What's new in 1.3.3

> **Licence correction.** LOFOP 1.3.2 listed **DEIMv2 (`deim-n`)** as Apache-2.0. That was wrong:
> the DEIMv2 License allows **non-commercial use only**. Treat a model you fine-tuned from `deim-n`
> the same way. LOFOP 1.3.3 no longer offers it; `dfine-n` (Apache-2.0) is the closest replacement.

- **Removed**: DEIMv2, LF-BACKV3 (Meta's DINOv3 License) and TensorRT export (NVIDIA's proprietary
  licence). Every model and export format is now open source under a permissive licence.
- **NMS is the default decode again** for the CNN models; NMS-free stays with
  `nms_mode="one_to_one"`, now also for `lofop-seg` and `lofop-pos`.
- **Official COCO scoring** (`protocol="coco"`, pycocotools), crowd regions handled as COCO does, and
  mask AP for the segmentation models.
- **`format="torch_export"`** writes a `.pt2` file, and everything except TorchScript works on
  PyTorch 2.16, which removed TorchScript.
- **Training fixes** for mosaic scale, LF-DETR's backbone learning rate, multi-GPU batches without
  objects, soft one-to-one targets, EXIF-rotated photos and pose data with unlabelled people.
- **[What each model family can do](#what-each-model-family-can-do)**, as a table the tests check.

Full list: [`CHANGELOG.md`](CHANGELOG.md).

## What's new in 1.3.2

**New models**
- **CNN detectors that can run without NMS**: `lofop-n/s/m/ex` and `lofop-mb-n/s` train a
  one-to-one head branch beside the one-to-many one (consistent dual assignment). They decode
  with NMS by default; `nms_mode="one_to_one"` predicts and exports with the one-to-one branch
  alone, with no NMS in PyTorch, the runtime or the C++ SDK (`output_format: query`).
- **Open-vocabulary detection** with Grounding DINO (`grounding-dino-tiny`, `-base`,
  Apache-2.0): `model.predict("site.jpg", text_prompts=["helmet", "safety vest"])`, also
  `lofop predict --text-prompts ...`.
- **OCR**: native `lofop-ocr-n` / `lofop-ocr-s` (trainable, torch-free exports) and the
  PP-OCR (`rapidocr`, `ppocr-v4`), docTR and TrOCR adapters; `Results.texts` carries the text.
- **D-FINE adapters** (`dfine-n|s|m|l|x`, Apache-2.0), and
  `rfdetr-seg-xlarge` / `-2xlarge`.

**One lifecycle for every family**
- RT-DETR, RF-DETR and D-FINE now `train()` and `evaluate()` on your own data, scored
  by LOFOP's COCO-protocol evaluator (`lofop train --model rtdetr-l ...`).
- PyTorch is the runtime for every `LOFOP(...)` source except an exported `.onnx` file;
  `compile()` wraps `torch.compile`.
- A measured [Model Zoo & Benchmarks](#model-zoo--benchmarks) table.

**Fixes**: scale-aware ONNX export verification, float32 position embeddings so D-FINE
exports run on older ONNX Runtime, and `onnxscript` as a dependency for the modern exporter.

**Known limitations**: the native models have no published COCO weights yet (AP is
*pending*); on our small benchmark the NMS-free branch scores below the same model with NMS
(0.865 vs 0.959 mAP@50); Grounding DINO is zero-shot
only (no `train()` or `export()`).

## What's new in 1.3.1

- **Stop and resume training with nothing lost**: `model.stop_training()` from any thread
  (after this epoch, or `immediate=True` after this step), then
  `model.train(..., resume=True)`. Checkpoints keep the learning-rate schedule, AMP scaler,
  EMA and position, and a resumed run ends with the same weights as an uninterrupted one.
- **`train.batch_end` event** with per-term losses, learning rate and CUDA memory, for live
  dashboards.
- **Training hooks** (`target_hook`, `loss_hook`) for teacher-student distillation without
  subclassing the trainer.

## What's new in 1.3.0

- **LF-DETR** (`lf-detr-n`, `-s`, `-ex`): LOFOP's own NMS-free transformer family
  (LumenNet backbone, LumenEncoder neck, LumenHead decoder with encoder-side query
  selection). Its ONNX graph carries `output_format: query`, so the PyTorch model, the
  torch-free runtime and the C++ SDK all decode it with **no NMS** and agree on the result.
- **One `LOFOP(...)` entry point** for variant names, configs, `.pt` checkpoints and
  exported `.onnx` files. Task-aware names (`lofop-n/s/m/ex`, `lofop-seg`, `lofop-pos`),
  with the earlier `lofop-detect-*` names still accepted.
- **More export targets**: OpenVINO, LiteRT/TFLite and TorchScript join ONNX,
  for detection, segmentation and pose. Segmentation and pose ONNX graphs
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
- **Keras-style `model.summary()`**: a boxed `Layer (type) | Output Shape | Param #`
  table under `Model: "lofop-s" (detect, input: (1, 3, 640, 640), device: cpu, fused: no)`,
  with parameter sizes, GFLOPs and FP16 / INT8 edge size in the footer. Plain ASCII on
  terminals without box-drawing characters; exported `.onnx` models print the same layout.
- **RepConv in the v2 neck**: extra 1x1 and identity branches while training, merged into a
  single 3x3 conv by `model.fuse()` and by every export, so deployed speed is unchanged.
- **Task-aligned label assignment** (`TaskAlignedAssigner`) is the default for the v2
  models; older checkpoints still load.
- **ONNX export through `torch.export`**: smaller graphs, no deprecation warnings, and dynamic
  batch / height / width for every model, with a verified fallback to the legacy exporter.
- **Phone photos come out the right way up**: EXIF orientation is applied wherever LOFOP
  opens an image.
- **Mosaic for segmentation and pose**, and pose flips that swap left and right keypoints.
- **Fused models save and reload**, and `train()` refuses a fused model instead of
  training it without batch-norms.
- **Datasets by name**: `model.train(data="coco128")` just works, and
  `lofop dataset download --name coco` (also `voc`, `objects365`) downloads with
  resume, extracts and converts to COCO JSON in `~/.cache/lofop/datasets`.
  `evaluate("coco")`, `preview_batch(data=...)` and `lofop evaluate --data coco`
  read the same names.
- **NMS-free instance segmentation**: `lf-detr-seg`, `lf-detr-s-seg` and
  `lf-detr-ex-seg` put prototype masks on LF-DETR's query slots. The ONNX export
  carries the masks, and the torch-free runtime assembles them.
- **`export(..., nms_free=True)`** guarantees the exported graph has no NMS step,
  and refuses a dense model.
- **Contrastive denoising** trains LF-DETR and the `lofop-q-*` heads with noised
  ground-truth queries for steadier matching. It is training-only, so exports are
  unchanged.
- **Faster mask assembly**: 300 masks at 640x480 take 0.3 s in the runtime, where
  they took minutes.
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
- **Pretrained weights hub**: `LOFOP("lofop-n.pt")` / `.onnx` / `pretrained=True`
  download from the Hugging Face Hub once weights are published. None are yet (see below).
- Python 3.10-3.13 in CI. One version, `1.3.0`, across the package, the C++ SDK and the
  docs. Full list: [`CHANGELOG.md`](CHANGELOG.md).

## Pretrained weights

**`pretrained=True` does not work yet for the native models** (`lofop-*`, `lf-detr-*`,
`lofop-ocr-*`). No native model has been trained on COCO, and the weights repository
[`tedo001/LOFOPV1-WEIGHTS`](https://huggingface.co/tedo001/LOFOPV1-WEIGHTS) is empty. Today:

| You want | Use |
|---|---|
| A detector that works out of the box | an adapter, whose authors publish COCO weights: `LOFOP("dfine-n")`, `LOFOP("rtdetr-r18")`, `LOFOP("rfdetr-nano")` |
| A native model | `LOFOP("lofop-n")` builds it with **untrained** weights: train it on your data first |

These calls raise a `LofopError` that says the file has not been uploaded. They will work, with no
new release, once it is:

```python
from lofop import LOFOP

model = LOFOP("lofop-n.pt")                  # PyTorch (fused, inference-only)
model = LOFOP("lofop-n.onnx")                # torch-free runtime
model = LOFOP("lofop-n", pretrained=True)    # same as "lofop-n.pt"
```

The file is taken from the local path if it exists, else the cache `~/.cache/lofop/weights/`,
else downloaded from the hub with a SHA-256 check. Settings: `LOFOP_HUB_URL` (a mirror), `LOFOP_HUB_REPO`,
`LOFOP_HUB_REVISION`, `LOFOP_WEIGHTS_DIR`, `HF_TOKEN`. Maintainers publish a trained
checkpoint with `scripts/publish_weights.py` ([SDK Book, chapter 5](SDK_BOOK.md#5-choosing-a-model)).

## Model Zoo & Benchmarks

The Phase 1 core edge models (`lofop-n`, `lofop-s`, `lofop-seg`, `lf-detr-n`), native OCR
and every third-party adapter, with input, accuracy, size and export targets. The full native
lineup is in the [SDK Book](SDK_BOOK.md#the-model-zoo). The table is generated by
`python scripts/generate_zoo_table.py --write README.md SDK_BOOK.md`.

<!-- zoo-table:start:core -->
| Model | Task | Input shape | Dataset | AP^val | AP_50^val | Params(M) | FLOPs(G) | Supported Exports |
|---|---|---|---|---|---|---|---|---|
| **lofop-n** | detect | 640×640 | COCO val2017 | pending | pending | 1.81 | 8.9 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-s** | detect | 640×640 | COCO val2017 | pending | pending | 5.18 | 19.8 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-seg** | segment | 640×640 | COCO val2017 | pending | pending | 1.97 | 11.3 | onnx, openvino, litert, torch_export, torchscript |
| **lf-detr-n** | detect | 640×640 | COCO val2017 | pending | pending | 2.23 | 9.3 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-ocr-n** | ocr | 640×640 + 32×320 lines | pending | pending | pending | 1.20 | 2.3 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-ocr-s** | ocr | 960×960 + 48×480 lines | pending | pending | pending | 3.49 | 22.2 | onnx, openvino, litert, torch_export, torchscript |
| rtdetr-r18 | detect | 640×640 | COCO val2017 | 46.5 | 63.8 | 20 | 60 | onnx, openvino, litert, torch_export, torchscript |
| rtdetr-r34 | detect | 640×640 | COCO val2017 | 48.9 | 66.8 | 31 | 92 | onnx, openvino, litert, torch_export, torchscript |
| rtdetr-l (r50) | detect | 640×640 | COCO val2017 | 53.1 | 71.3 | 42 | 136 | onnx, openvino, litert, torch_export, torchscript |
| rtdetr-x (r101) | detect | 640×640 | COCO val2017 | 54.3 | 72.7 | 76 | 259 | onnx, openvino, litert, torch_export, torchscript |
| rtdetr-v2-s | detect | 640×640 | COCO val2017 | 48.1 | 65.1 | 20 | 60 | onnx, openvino, litert, torch_export, torchscript |
| rtdetr-v2-m | detect | 640×640 | COCO val2017 | 49.9 | 67.5 | 31 | 92 | onnx, openvino, litert, torch_export, torchscript |
| rtdetr-v2-l | detect | 640×640 | COCO val2017 | 53.4 | 71.6 | 42 | 136 | onnx, openvino, litert, torch_export, torchscript |
| rtdetr-v2-x | detect | 640×640 | COCO val2017 | 54.3 | 72.8 | 76 | 259 | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-nano | detect | 384×384 | COCO val2017 | 48.4 | 67.6 | 30.5 | — | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-small | detect | 512×512 | COCO val2017 | 53.0 | 72.1 | 32.1 | — | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-medium | detect | 576×576 | COCO val2017 | 54.7 | 73.6 | 33.7 | — | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-large | detect | 704×704 | COCO val2017 | 56.5 | 75.1 | 33.9 | — | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-seg-nano | segment | 312×312 | COCO val2017 | 40.3 | 63.0 | 33.6 | — | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-seg-small | segment | 384×384 | COCO val2017 | 43.1 | 66.2 | 33.7 | — | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-seg-medium | segment | 432×432 | COCO val2017 | 45.3 | 68.4 | 35.7 | — | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-seg-large | segment | 504×504 | COCO val2017 | 47.1 | 70.5 | 36.2 | — | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-seg-xlarge | segment | 624×624 | COCO val2017 | 48.8 | 72.2 | 38.1 | — | onnx, openvino, litert, torch_export, torchscript |
| rfdetr-seg-2xlarge | segment | 768×768 | COCO val2017 | 49.9 | 73.1 | 38.6 | — | onnx, openvino, litert, torch_export, torchscript |
| dfine-n | detect | 640×640 | COCO val2017 | 42.8 | 60.3 | 4 | 7 | onnx, openvino, litert, torch_export, torchscript |
| dfine-s | detect | 640×640 | COCO val2017 | 48.5 | 65.6 | 10 | 25 | onnx, openvino, litert, torch_export, torchscript |
| dfine-m | detect | 640×640 | COCO val2017 | 52.3 | 69.8 | 19 | 57 | onnx, openvino, litert, torch_export, torchscript |
| dfine-l | detect | 640×640 | COCO val2017 | 54.0 | 71.6 | 31 | 91 | onnx, openvino, litert, torch_export, torchscript |
| dfine-x | detect | 640×640 | COCO val2017 | 55.8 | 73.7 | 62 | 202 | onnx, openvino, litert, torch_export, torchscript |
| grounding-dino-tiny | open-vocab | 800 short side | zero-shot, see note | — | — | — | — | — (PyTorch) |
| grounding-dino-base | open-vocab | 800 short side | zero-shot, see note | — | — | — | — | — (PyTorch) |
| rapidocr (PP-OCRv3) / ppocr-v4 | ocr | 736 short side + 48×320 lines | see note | — | — | — | — | onnx, openvino |
| doctr-mobile | ocr | 1024×1024 + 32×128 lines | see note | — | — | — | — | onnx, openvino |
| doctr-resnet50 | ocr | 1024×1024 + 32×128 lines | see note | — | — | — | — | onnx, openvino |
| trocr-small | ocr (lines) | 384×384 line | SROIE (F1 95.86) | — | — | 62 | — | — (PyTorch) |
| trocr-base | ocr (lines) | 384×384 line | SROIE (F1 96.34) | — | — | 334 | — | — (PyTorch) |

Native rows: the Phase 1 core edge models (`lofop-n`, `lofop-s`, `lofop-seg`, `lf-detr-n`)
and native OCR. Parameters and FLOPs measured by `scripts/generate_zoo_table.py` (FLOPs = 2 x
MACs of convolutions, linear layers and attention for one image at the listed input, via
`lofop.utils.benchmark.count_flops`; OCR rows include one text line at the recognizer's widest
input). Parameters and FLOPs are what inference runs: `lofop-n`, `lofop-s` and `lofop-seg` train
two head branches (consistent dual assignment) and deploy one of them, so the branch that is
not decoded is counted in neither. The two have the same size. Every other LOFOP variant
still loads by name and is listed in the [SDK Book](SDK_BOOK.md#the-model-zoo). AP is
`pending`: no native
model has been trained on COCO yet.

Published figures, quoted from the authors (not re-measured by LOFOP):

- **RT-DETR / RT-DETRv2** (Apache-2.0): the RT-DETR paper (Zhao et al., CVPR 2024) and the
  RT-DETRv2 report, `lyuwenyu/RT-DETR`; checkpoints `PekingU/rtdetr_*` in `transformers`.
- **RF-DETR** (Apache-2.0 sizes only): the tables in the `rfdetr` package README
  (`roboflow/rf-detr`); FLOPs are not published there. The rfdetr[plus] sizes stay blocked.
- **D-FINE** (Apache-2.0): `Peterande/D-FINE` (COCO-only training);
  checkpoints `ustc-community/dfine-*-coco`.
- **Grounding DINO** (Apache-2.0): open-vocabulary detection from text prompts,
  `IDEA-Research/GroundingDINO` (Liu et al., ECCV 2024); checkpoints
  `IDEA-Research/grounding-dino-tiny` / `-base` in `transformers`. Zero-shot results depend on
  the prompts; see the authors' tables.
- **PP-OCR** (Apache-2.0, PaddleOCR via RapidOCR) and **docTR** (Apache-2.0, Mindee) report
  text-detection / recognition benchmarks rather than COCO AP; see `PaddlePaddle/PaddleOCR`
  and `mindee/doctr`. **TrOCR** (MIT, Microsoft `unilm`): SROIE task-2 F1 from the TrOCR
  paper (Li et al., AAAI 2023); parameter counts as published.
- DEIMv2 is not offered: the DEIMv2 License allows non-commercial use only.
- YOLOv9 is not offered: no MIT-licensed YOLOv9 package with verifiable provenance exists,
  and the original YOLOv9 code and weights are GPL-3.0.
<!-- zoo-table:end -->

## What each model family can do

An action marked "—" raises an error that names an alternative. Every "✓" is run by the tests
with small random models (`tests/models/test_capabilities.py`, `test_pipelines.py`).

<!-- capabilities:start -->
| Models | Train | Evaluate | Predict | Track | Export formats | Run tracking | Resume | Multi-GPU | `lofop.runtime` | C++ SDK |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| **LOFOP** (`lofop-*`) | ✓ | ✓ | ✓ | ✓ | onnx, openvino, litert, torch_export, torchscript [1] | ✓ | ✓ | ✓ [2] | ✓ | ✓ [3] |
| **LF-DETR** (`lf-detr`, `lofop-q-*`, `lofop-mbq-*`) | ✓ | ✓ | ✓ | ✓ | onnx, openvino, litert, torch_export, torchscript [1] | ✓ | ✓ | ✓ [2] | ✓ | ✓ [3] |
| **RT-DETR** (`rtdetr-*`) | ✓ | ✓ | ✓ | ✓ | onnx, openvino, litert, torch_export, torchscript [1] | ✓ | — | — | ✓ | — [4] |
| **D-FINE** (`dfine-*`) | ✓ | ✓ | ✓ | ✓ | onnx, openvino, litert, torch_export, torchscript [1] | ✓ | — | — | ✓ | — [4] |
| **RF-DETR** (`rfdetr-*`) | ✓ [5] | ✓ | ✓ | ✓ | onnx, openvino, litert, torch_export, torchscript [1] | ✓ [6] | ✓ [7] | ✓ [8] | ✓ | — [4] |
| **Grounding DINO** (`grounding-dino-*`) | — | ✓ | ✓ [9] | ✓ | — | — | — | — | — | — |
| **LOFOP-OCR** (`lofop-ocr-*`) | ✓ | ✓ | ✓ | — | onnx, openvino, litert, torch_export, torchscript [1] | ✓ | — | — | ✓ | — [10] |
| **PP-OCR** (`rapidocr`, `ppocr-*`) | — | ✓ | ✓ | — | onnx, openvino | — | — | — | ✓ | — [10] |
| **docTR** (`doctr-*`) | — | ✓ | ✓ | — | onnx, openvino | — | — | — | ✓ | — [10] |
| **TrOCR** (`trocr-*`) | ✓ | ✓ | ✓ [11] | — | — | ✓ | — | — | — | — |

[1] `torchscript` needs PyTorch 2.15 or older; 2.16 removed it. `torch_export` takes its place; for D-FINE it fails on PyTorch 2.10 and is tested from 2.14 on.<br>
[2] `torchrun --nproc_per_node=<GPUs> train.py`.<br>
[3] From a segmentation or pose model the C++ SDK reads the boxes only.<br>
[4] The C++ SDK refuses the file with a clear error: these models stretch the image, which it does not do. Use `LOFOP("model.onnx")` in Python.<br>
[5] Needs `pip install "lofop[detr-train]"`.<br>
[6] With rfdetr 1.6 or newer.<br>
[7] `train(..., resume="<output_dir>/last.ckpt")`.<br>
[8] rfdetr's own options: `train(..., devices=2, strategy="ddp")`. Tested with two CPU processes, not on GPUs.<br>
[9] Name what to find: `predict(..., text_prompts=[...])`. `evaluate()` uses the dataset's class names.<br>
[10] Run OCR exports with `LOFOP("model.onnx")` in Python.<br>
[11] Reads one text line per image; it does not look for lines.<br>
<!-- capabilities:end -->

## What works today

- **Datasets** — COCO, YOLO, and VOC support through one canonical model: any-to-any conversion,
  validation (degenerate/out-of-bounds boxes, missing files, dangling categories), statistics,
  and torch-free visualization (`lofop dataset show` / `lofop.data.draw_boxes`).
- **Dataset hub** — `coco`, `coco128`, `voc` and `objects365` by name: resumable HTTP
  downloads, safe archive extraction, conversion to COCO JSON, and `data="coco128"` anywhere
  a dataset is read. Register your own with a YAML file. Torch-free.
- **LOFOP-Detect** — an anchor-free detector (RidgeNet backbone, DeltaFusion neck with
  attention only on the cheap stride-32 level, ApexHead with an IoU-quality branch, task-aligned
  label assignment). Phase 1 variants: `lofop-n` 1.8M and `lofop-s` 5.1M params at inference
  (RidgeNetV2, DeltaFusionV2, CIoU + DFL). Opt-in v2.1 variants (`lofop-n-v21`,
  `lofop-s-v21`, `lofop-seg-v21`, `lf-detr-n-v21`) use fusable batch-norm heads, NMS-free
  masks and a lighter LF-DETR decoder: 17-38% fewer FLOPs
  ([SDK Book](SDK_BOOK.md#v21-options-lighter-heads-nms-free-segmentation-faster-lf-detr)).
  **NMS or NMS-free**: the head trains a one-to-one branch beside its one-to-many one
  (consistent dual assignment). By default the one-to-many branch is decoded with NMS;
  `nms_mode="one_to_one"` keeps the one-to-one branch's top-scoring locations with no NMS,
  in PyTorch, `lofop.runtime` and the C++ SDK.
  Design + trade-offs: [`docs/lofop-detect.md`](docs/lofop-detect.md).
- **Instance segmentation** — `lofop-seg`: a prototype-based mask branch (StencilHead, 16
  prototypes) on `lofop-n`; trains from COCO polygons through the same SDK/CLI and attaches
  per-detection masks at inference.
- **LF-DETR, native NMS-free transformers** — `lf-detr-n` (also loads as `lf-detr`): a hybrid
  convolution/attention backbone (LumenNet), a transformer encoder neck (LumenEncoder) and
  a decoder with encoder-side query selection (LumenHead), trained with one-to-one
  matching, so inference emits one box per object and runs **no suppression pass at
  all**. Exports to ONNX, OpenVINO, LiteRT and torch.export; PyTorch, the
  torch-free runtime and the C++ SDK return the same detections.
- **Contrastive denoising** — LF-DETR trains with positive and negative
  noised copies of the ground truth behind an attention mask (`denoising_queries` in the
  head config). Training-only: inference and exports are unchanged.
- **Tracking** — `Detector.track(frames)` assigns persistent identities using a
  constant-velocity Kalman filter over `[cx, cy, w, h]` and IoU association running on
  LOFOP's native kernel. Confidence-tiered: low-confidence detections sustain tracks
  through occlusion but never create them. Opt-in: `pip install "lofop[tracking]"`.
- **supervision bridge** — `detections.to_supervision()` hands LOFOP output to the
  supervision ecosystem through its public API; nothing is vendored.
- **Python SDK** — `from lofop import LOFOP`: one entry point that opens a variant name,
  config, self-describing `.pt` checkpoint, or exported `.onnx` file (torch-free), with the
  same `predict()` (streaming, folders, videos, per-class `conf`) and `track()` either way,
  returning one `Results` type. PyTorch runs everything but an `.onnx` file, with
  `.to()`, `.cuda()`, `.cpu()`, `.half()`, `.float()`, `.eval()` and `.compile()`
  (`torch.compile`); an exported `.onnx` file runs on `lofop.runtime`, without PyTorch.
  Build, train (`TrainConfig` or flat keywords), evaluate, and
  export through a pluggable `EXPORTERS` registry. Full reference: [`docs/sdk.md`](docs/sdk.md).
- **Training** — AMP, EMA weights, config-driven LR schedulers (`warmup_cosine`,
  `warmup_linear`, `constant`, `step`), early stopping, an optional TensorBoard hook,
  gradient clipping, atomic checkpointing with resume, an opt-in strong-augmentation recipe
  (2x2 mosaic + color jitter, tensor-native ops), and a COCO-protocol evaluator
  (mAP@50, mAP@50:95, precision, recall, F1, per-class precision/recall, confusion matrix),
  with an official COCO mode (`protocol="coco"`, pycocotools).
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
- **Export: ONNX, OpenVINO, LiteRT, torch.export** — `lofop export` writes a
  numerically verified ONNX graph (network + box decoding; `--dynamic` for variable input
  sizes, verified at two resolutions), an OpenVINO model (`--format openvino --fp16`) via that
  same ONNX, a LiteRT (`tflite`) model or a PyTorch `.pt2` file (`torch_export`); TorchScript
  too, on PyTorch 2.15 or older. Every export records its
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
- **OCR** — native `lofop-ocr-n` / `lofop-ocr-s` (Differentiable Binarization text
  detector + CTC line recognizer on SwiftNetV2 / RidgeNetV2) and adapters for PP-OCR
  (`rapidocr`, `ppocr-v4`; torch-free), docTR and TrOCR. `Results.texts` carries the text;
  `evaluate()` adds word accuracy, CER and end-to-end F1; exports run torch-free.
- **D-FINE adapters** — `dfine-n|s|m|l|x` (Apache-2.0, via
  `transformers`), with the same training, evaluation and export as RT-DETR.
- **Grounding DINO** — `grounding-dino-tiny` / `-base` (Apache-2.0, via `transformers`):
  zero-shot detection of whatever `predict(..., text_prompts=[...])` names, returning
  standard `Results` whose class names are the prompts.

## Installation

```bash
pip install lofop            # the whole framework, from PyPI
yay -S lofop                 # Arch Linux (AUR)
```

`pip install lofop` brings the training engine (PyTorch, torchvision), ONNX
export and the torch-free runtime (onnx, onnxruntime, numpy, OpenCV), and the
Apache-2.0 RT-DETR / RF-DETR / D-FINE adapters (transformers, rfdetr).
Heavy libraries load lazily: `import lofop` and `LOFOP("model.onnx")` never
import torch or transformers.

```python
from lofop import LOFOP, list_models

model = LOFOP("lofop-s")             # native: lofop-n, lofop-s, lofop-seg, lf-detr-n
model = LOFOP("rtdetr-l")            # RT-DETR (transformers, Apache-2.0)
model = LOFOP("rfdetr-seg-small")    # RF-DETR (rfdetr, Apache-2.0)
model = LOFOP("dfine-s")             # D-FINE (transformers, Apache-2.0)
model = LOFOP("lofop-ocr-n")         # native OCR; also rapidocr, doctr-mobile, trocr-small
model = LOFOP("runs/export/model.onnx")   # any export, torch-free
print(list_models())
```

Every family has the same lifecycle &mdash; `train`, `evaluate`, `predict`, `track`
(detectors) and `export` &mdash; so the adapters fine-tune on your own data and score
with LOFOP's evaluator, comparing directly with native LOFOP models:

```python
model = LOFOP("rfdetr-small")                     # or "rtdetr-l", "dfine-s"
model.train(data="my_data.yaml", epochs=50, imgsz=640, batch=8)  # CUDA + AMP
model.evaluate(data="my_data.yaml", batch_size=8) # mAP50-95 (AP^val), mAP50, P, R
model.export(format="onnx")                       # or openvino, litert, torch_export
LOFOP("rtdetr-l", weights="runs/detr/<run>/best") # reload a fine-tuned RT-DETR
```

OCR models return the recognized text with each box:

```python
reader = LOFOP("rapidocr")                        # PP-OCR, torch-free (pip install "lofop[ocr]")
result = reader.predict("receipt.jpg")[0]
print(result.texts, result.text)                  # per box, and lines in reading order
native = LOFOP("lofop-ocr-n")                     # train your own: boxes with attributes["text"]
native.train(data="my_text_data.yaml", epochs=100, imgsz=640, batch=8)
native.export(format="onnx")                      # lofop-ocr-n.onnx + .rec.onnx, torch-free
```

Open-vocabulary detection:

```python
finder = LOFOP("grounding-dino-tiny")             # Apache-2.0, zero-shot
result = finder.predict("site.jpg", text_prompts=["helmet", "safety vest"])[0]
print(result.names, result.scores)                # class names are the prompts
```

```bash
lofop train    --model rtdetr-l --data my_data.yaml --epochs 50
lofop evaluate --model rfdetr-small --data coco128
lofop predict  --model grounding-dino-tiny --source site.jpg --text-prompts helmet "safety vest"
```

RF-DETR training uses rfdetr's trainer: `pip install "lofop[detr-train]"`. Its epochs and
checkpoints reach `lofop.mlops` and your callbacks like any other model's, and
`stop_training()` stops it (rfdetr 1.6 or newer).

The non-Apache rfdetr[plus] models (`rfdetr-atto`, `-femto`, `-pico`, `-xl`,
`-2xl`) are refused by design, and so are two families offered in 1.3.2: DEIMv2
(`deim-*`; the DEIMv2 License allows non-commercial use only) and LF-BACKV3
(`lf-backv3-*`, built on DINOv3 weights under Meta's DINOv3 License). Every model
`LOFOP(...)` loads is Apache-2.0 or MIT (see [License](#license)). YOLOv9 is not offered:
its original code and weights are GPL-3.0. The earlier `lofop-detect-*` variant
names keep working.

Optional extras:

```bash
pip install "lofop[edge]"        # OpenVINO + LiteRT toolchains
pip install "lofop[openvino]"    # OpenVINO only (also: litert)
pip install "lofop[tensorboard]" # + tensorboard, for the training hook
pip install "lofop[coco]"        # + pycocotools, for official COCO numbers
pip install "lofop[supervision]" # + supervision, for the ecosystem bridge
pip install "lofop[ocr]"         # + RapidOCR (PP-OCR) and docTR, for OCR adapters
python -c "from lofop.ops import build_native; build_native()"   # optional C++ fast path
```

Export formats: `onnx` (default), `openvino`,
`litert`/`tflite`, `torch_export` (`.pt2`), and `torchscript` on PyTorch 2.15 or older -- for
detection, segmentation and pose models. Every export records its class names, image size, task and version.

From a source checkout instead:

```bash
pip install -e ".[dev]"          # framework + dev tools (pytest, ruff, build, twine)
```

Requires Python 3.10+; use 3.11 or newer for pictures from strangers
([why](SECURITY.md#minimum-versions)). The core, data, runtime and ops layers stay torch-free
at import, so an inference host can run exported models without loading
PyTorch. Maintainer release steps live in [`docs/packaging.md`](docs/packaging.md).

## Playbook

Goal-first recipes. Each runs as written once its data is in place; the [SDK Book](SDK_BOOK.md)
explains every option.

**1. Check the pipeline end to end** (downloads 270 MB on first use):

```python
from lofop import LOFOP

model = LOFOP("lofop-n", num_classes=80)
model.preview_batch(data="coco128")            # runs/preview/batch_preview.png: check labels
model.train(data="coco128", epochs=3, imgsz=320, batch=8)
print(model.evaluate("coco128").map50)
```

**2. Train on COCO**:

```bash
lofop dataset download --name coco             # 19.3 GB; rerun to resume after an interruption
lofop train --config configs/train/coco.yaml   # data: {dataset: coco}
```

```python
model = LOFOP("lofop-s", num_classes=80)
model.train(data="coco", epochs=300, imgsz=640, batch=32, strong_augment=True)
model.evaluate("coco")                         # the val2017 split
model.evaluate("coco", protocol="coco")        # official protocol: AP, AP50, AP75, APs/m/l
                                               # segmentation models: the same six for masks
```

The other hub datasets work the same way: `--name voc` (20 classes, VOC2007+2012) and
`--name objects365` (365 classes, 712 GB). Pass `--splits val` to fetch only the
validation split, or set `$LOFOP_DATASETS_DIR` to put the datasets on a larger disk.

**3. Train on your own data** (COCO, YOLO or VOC labels):

```python
model = LOFOP("lofop-s", class_names=["widget", "gadget"])
model.train(data={"format": "yolo", "train_source": "data/train", "val_source": "data/val",
                  "image_size": 640}, epochs=100)
```

Each YOLO folder holds `classes.txt`, `images/` and `labels/`. For COCO JSON, give
`"format": "coco"`, the JSON files as sources and `train_image_root` / `val_image_root`.

**4. Detect without NMS** (a fixed post-processing cost, no IoU threshold):

```python
model = LOFOP("lofop-s", num_classes=80, nms_mode="one_to_one")    # default: "greedy" (NMS)
model.train(data="coco", epochs=300)           # trains both head branches in either mode
model.export("lofop-s.onnx", nms_free=True)    # fails loudly for a model with NMS (lofop-s-v1)

model = LOFOP("lf-detr-n", num_classes=80)     # the transformer family never needs NMS
```

Compare both modes on your validation data first: `model.model.nms_mode = "greedy"` switches
a trained model. In our small benchmark NMS scores higher.

**5. Segment**:

```python
model = LOFOP("lofop-seg", num_classes=80)
model.train(data="coco", epochs=300)           # reads the COCO polygons
model.predict("street.jpg")[0].masks           # (K, H, W) bool
LOFOP(model.export("lofop-seg.onnx")).predict("street.jpg")     # same masks, no PyTorch
```

`lofop-seg` and `lofop-pos` (with their `s` and `ex` sizes) have both modes, like the
detectors: with `nms_mode="one_to_one"`, a one-to-one branch keeps one location per object and
reads that object's mask coefficients or keypoints from a tower trained on the same assignment.

**6. Run live video**:

```python
for result in LOFOP("best.pt").predict("rtsp://camera/stream", stream=True, show=True,
                                         classes=["person"], vid_stride=2):
    print(len(result.boxes))
```

**7. Ship to the edge**:

```python
model = LOFOP("runs/train/best.pt")
model.export("model.onnx")                     # ONNX Runtime, C++ SDK, lofop.runtime
model.export("model.xml", half=True)           # OpenVINO (Intel CPU / iGPU / NPU)
model.export("model.tflite")                   # LiteRT (Android, ARM NPUs)
```

Then serve the `.onnx` with `from lofop.runtime import Detector` (no PyTorch) or
`lofop::Detector` in C++ (below).

## Quickstart

**Dataset tools** (no torch needed):

```bash
lofop dataset convert  --from coco --source instances.json --to yolo --target out/
lofop dataset validate --format yolo --source out/            # exit 1 on errors
lofop dataset stats    --format coco --source instances.json -o stats.md
lofop dataset show     --format coco --source instances.json -o vis/ --limit 10
lofop dataset list                                            # hub datasets and their state
lofop dataset download --name coco128                         # also coco, voc, objects365
```

**Train and benchmark** (five-minute CPU demo that fills the metric table end to end):

```bash
python examples/train_shapes.py --epochs 30 --workdir runs/shapes
lofop benchmark --config lofop/configs/lofop-detect/n.yaml --config lofop/configs/lofop-detect/s.yaml -o table.md
lofop predict  --model lofop-n --checkpoint runs/shapes/checkpoints/best.pt --source image.png
lofop predict  --model model.onnx --source clip.mp4 --classes person --vid-stride 2 --save
lofop evaluate --config lofop-n --checkpoint runs/shapes/checkpoints/best.pt --format coco --source val.json
lofop evaluate --model best.pt --data coco128                                # a hub dataset
lofop export --config lofop/configs/lofop-detect/n.yaml --checkpoint runs/shapes/checkpoints/best.pt -o model.onnx
lofop export --config lofop/configs/lofop-detect/n.yaml --format openvino --fp16 -o model.xml   # OpenVINO FP16
lofop doctor   # environment + backend diagnostics
```

Measured on the fixed-protocol benchmark (`benchmarks/quality_benchmark.py`, 30 CPU epochs,
128px synthetic shapes, 3 seeds): mAP@50 0.93 ± 0.02 with NMS (the default) and 0.84 ± 0.02 with
`nms_mode="one_to_one"`. Accuracy on a real dataset awaits a full GPU training run — the protocol
is documented in `docs/lofop-detect.md`, and the table renders `-` until numbers are measured.

**Python SDK** — the one-import path ([full reference](docs/sdk.md)):

```python
from lofop import LOFOP

model = LOFOP("lofop-s", class_names=["cat", "dog"])      # lofop-n/s, lofop-seg, lf-detr-n
model.summary()                                           # Keras-style layer table
model.train(data="data.yaml", epochs=100, imgsz=640)      # or data="coco128" / "coco"
print(model.evaluate("data.yaml").map50_95)
for result in model.predict("photos/", stream=True, conf={"cat": 0.5}):
    print(result.names, result.boxes, result.scores, result.speed)   # original-image pixels
LOFOP(model.export("model.onnx")).predict("photo.jpg")    # torch-free, same Results

# Explicit dataset files instead of a data spec
model.train(data_format="coco", train_source="train.json", val_source="val.json",
            image_root="images/", epochs=100)

# LF-DETR: a native NMS-free transformer; its export needs no NMS anywhere
LOFOP("lf-detr-n", num_classes=2).export("lf-detr-n.onnx", nms_free=True)

# Hub datasets by name: coco128 downloads on first use
LOFOP("lofop-seg", num_classes=80).train(data="coco128", epochs=3)

# Deployment: fold BatchNorm and RepConv branches, then export or serve
model.fuse().export("model.xml", half=True)               # OpenVINO FP16

# Tracking across frames (pip install "lofop[tracking]")
for frame in model.track("clip.mp4"):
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
  data/          # canonical dataset model, COCO/YOLO/VOC adapters, validator, statistics,
                 # dataset hub (hub.py: download, extract, convert)
  models/        # LOFOP-Detect, LF-DETR (lf_detr.py, lf_detr_seg.py), query models,
                 # contrastive denoising, RT-/RF-DETR, D-FINE adapters,
                 # native OCR (ocr_net.py) and OCR adapters (ocr.py)
  ocr.py         # OCR model names and the torch-free OCR models (PP-OCR, exports)
  training/      # trainer, EMA, checkpoints, torch data bridge, COCO-protocol evaluator
  deploy/        # ONNX/OpenVINO/LiteRT/torch.export export, torch-free post-processing
  ops/ + csrc/   # native C++/CUDA IoU, NMS, Soft-NMS, decode + assignment solver
  tracking/      # Kalman motion model, IoU association, LofopTracker (opt-in extra)
  utils/         # model benchmarking (metric table, FLOPs, FPS)
  api.py         # LOFOP(...): one entry point for names, configs, .pt and .onnx
  sdk.py         # high-level Python SDK: the Detector class (docs/sdk.md)
  zoo.py         # model names, aliases, list_models() and the license guardrail
  weights.py     # pretrained weights: local file -> cache -> hub download (torch-free)
  mlops/         # experiment registry (lofop runs list / show / compare)
  runtime/       # torch-free ONNX inference: Detector, Detection, Image, OCR pipeline
  csrc/          # C++ kernels: box ops + shared letterbox preprocessing
  configs/       # packaged model families (LOFOP-Detect, query, LF-DETR), hub datasets
                 # (data/) and the released weight checksums (weights.json)
  cli.py         # `lofop` command: dataset / train / benchmark / export
cpp/             # C++ inference SDK (CMake): headers, C ABI, tests, example
configs/         # training config examples
docker/          # CPU, CUDA, and ONNX Runtime images
docs/            # architecture, per-module references, LOFOP-Detect design doc, audits/
benchmarks/      # reusable performance measurement scripts
examples/        # end-to-end runnable demos
tests/           # pytest suite mirroring the package layout (1,430 tests)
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

**Phase 1: four core edge models.** Training, benchmarking and releases focus on `lofop-n`,
`lofop-s`, `lofop-seg` and `lf-detr-n`, in this order: README cleanup; head and decoder
refinements (a fusable, lighter ApexHead tower, an NMS-free `lofop-seg`, the LF-DETR query
count); a `coco128` convergence and `fuse()` / export parity check; full COCO training with
distillation; then ONNX / OpenVINO latency and FPS benchmarks against published edge
detectors. The other variants (`-m`, `-ex`, `lofop-mb-*`, `lofop-q-*`, `lf-detr-s/ex`, the
`-seg` / `-pose` siblings) keep working but wait for Phase 2.

Then, ordered by expected return: pretrained checkpoints for LOFOP and LF-DETR on
[`tedo001/LOFOPV1-WEIGHTS`](https://huggingface.co/tedo001/LOFOPV1-WEIGHTS) (COCO training has
not started; the names download once the files are uploaded), keypoint evaluation metrics (OKS), C++ SDK decoding of masks and
keypoints, then REST serving. The full
subsystem map with per-phase status lives in [`docs/architecture.md`](docs/architecture.md).

## Published methods

The native models combine published methods, implemented here from their papers; no code is copied.
The names LOFOP gives its parts (RidgeNet, DeltaFusion, ApexHead, ...) are names for these
combinations. Please cite the original papers when you build on them.

| Method | Paper | Where LOFOP uses it |
|---|---|---|
| Consistent dual assignment (YOLOv10) | Wang et al., *YOLOv10: Real-Time End-to-End Object Detection*, NeurIPS 2024 | the one-to-one branch of ApexHead, for detection without NMS |
| Task-aligned assignment (TOOD) | Feng et al., *TOOD: Task-aligned One-stage Object Detection*, ICCV 2021 | `TaskAlignedAssigner` and `OneToOneAssigner` |
| BiFPN | Tan et al., *EfficientDet: Scalable and Efficient Object Detection*, CVPR 2020 | weighted fusion in DeltaFusionV2 |
| RepVGG | Ding et al., *RepVGG: Making VGG-style ConvNets Great Again*, CVPR 2021 | `RepConv`, merged into one convolution by `fuse()` |
| ConvNeXt | Liu et al., *A ConvNet for the 2020s*, CVPR 2022 | `NeXtBlock` and the patchify stem of RidgeNetV2 |
| Generalized Focal Loss (DFL, QFL) | Li et al., *Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection*, NeurIPS 2020 | box distances as distributions; the loss for soft targets |
| CIoU | Zheng et al., *Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression*, AAAI 2020 | the box loss |

The [design document](docs/lofop-detect.md#8-published-methods) lists the other published ideas the
models use.

## Authors

DURGAMANI SASIKUMAR and Nishanandhini A. (Assistant Professor).

## License

LOFOP is licensed under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

| Component | Licence |
|---|---|
| LOFOP code: core, SDK, runtime, C++ SDK, LOFOP-Detect, LF-DETR, OCR | Apache-2.0 |
| Grounding DINO (`grounding-dino-tiny`, `-base`) code and weights | Apache-2.0 |
| RT-DETR, D-FINE, RF-DETR adapter weights | Apache-2.0 |
| PP-OCR (`rapidocr`, `ppocr-v4`) and docTR (`doctr-mobile`, `doctr-resnet50`) OCR adapters | Apache-2.0 |
| TrOCR (`trocr-small`, `trocr-base`) OCR adapter weights | MIT |

Apache-2.0 and MIT are both permissive licences that allow commercial use, modification
and redistribution, and they combine without conflict. What they ask of you is to keep the
copyright and licence notices (for Apache-2.0 components, also the [NOTICE](NOTICE) file and
a note on files you changed). The licence guardrail accepts only these two licences for
third-party adapters, so `LOFOP(...)` refuses a model that reports any other licence.
Datasets you train on keep their own
licences, which LOFOP's dataset hub logs on download.
