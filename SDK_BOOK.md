# The LOFOP SDK Book

**A complete guide to the LOFOP Python SDK, from your first detection to extending the framework.**

LOFOP 1.3.3 &middot; Python 3.10+ &middot; Apache-2.0

---

This book teaches the whole SDK in order. Part I gets you detecting objects in five
minutes. Part II covers the everyday work: data, training, evaluation. Part III covers
the task variants: segmentation, pose, NMS-free detection with LF-DETR, and tracking.
Part IV covers
deployment, experiment tracking, and the ops layer. Part V is for people extending
LOFOP. Part VI is reference material you will come back to.

Every code block runs as written. Every number quoted was measured, not estimated; where
something has not been measured, this book says so rather than guessing.

## Contents

**Part I &mdash; Getting started**
1. [Install and verify](#1-install-and-verify)
2. [Your first detection](#2-your-first-detection)
3. [LOFOP and the Detector class](#3-lofop-and-the-detector-class)
4. [The Results object](#4-the-results-object)
5. [Choosing a model](#5-choosing-a-model)

**Part II &mdash; The core workflow**
6. [Datasets](#6-datasets)
7. [Training](#7-training)
8. [Evaluation and benchmarking](#8-evaluation-and-benchmarking)

**Part III &mdash; Task variants**
9. [Instance segmentation](#9-instance-segmentation)
10. [Pose estimation](#10-pose-estimation)
11. [NMS-free detection: LF-DETR](#11-nms-free-detection-lf-detr)
12. [Tracking](#12-tracking)
13. [The supervision bridge](#13-the-supervision-bridge)

**Part IV &mdash; Production**
14. [Export and deployment](#14-export-and-deployment)
15. [The torch-free runtime](#15-the-torch-free-runtime)
16. [Experiment tracking](#16-experiment-tracking)
17. [The ops layer](#17-the-ops-layer)

**Part V &mdash; Extending LOFOP**
18. [Configs and registries](#18-configs-and-registries)
19. [Writing your own components](#19-writing-your-own-components)
20. [Events and hooks](#20-events-and-hooks)

**Part VI &mdash; Reference**
21. [The CLI](#21-the-cli)
22. [Cookbook](#22-cookbook)
23. [Troubleshooting](#23-troubleshooting)
24. [API reference](#24-api-reference)

---

# Part I &mdash; Getting started

## 1. Install and verify

```bash
pip install lofop
```

One command installs the whole framework: PyTorch and torchvision for training,
ONNX and ONNX Runtime for export and serving, OpenCV (headless) for video files and
streams, Pillow, NumPy and PyYAML, and `transformers` plus `rfdetr` for the RT-DETR and
RF-DETR models of chapter 5. LOFOP needs Python 3.10 or newer; for pictures from strangers use
3.11 or newer, because Pillow no longer gets security fixes on 3.10. Do not lower the minimum
versions of the libraries: `SECURITY.md` lists the ones that are security fixes.

Installing everything does not make everything load. `import lofop` is lazy:
`LOFOP("model.onnx")` imports neither PyTorch nor `transformers` nor OpenCV, and the
RT-DETR / RF-DETR libraries load only when you name one of those models. A test runs
each of these in a fresh interpreter and fails if a heavy module sneaks in.

Edge toolchains are large and tied to particular hardware, so they stay opt-in:

| Extra | Adds | Unlocks |
|---|---|---|
| `lofop[openvino]` | openvino | OpenVINO IR export (Intel CPU / iGPU / NPU) |
| `lofop[litert]` | ai-edge-litert, litert-torch | LiteRT / TFLite export (mobile, ARM NPUs) |
| `lofop[edge]` | both | every export target of chapter 14 |
| `lofop[tensorboard]` | tensorboard | the training hook |
| `lofop[coco]` | pycocotools | `evaluate(protocol="coco")` with the official evaluator |
| `lofop[supervision]` | supervision | the ecosystem bridge (chapter 13) |
| `lofop[dev]` | pytest, ruff, build, twine, tensorboard, supervision | working on LOFOP itself |
| `lofop[all]` | tensorboard, supervision, OpenVINO, LiteRT, rich | most things at once |

The earlier extras `lofop[models]`, `lofop[deploy]` and `lofop[tracking]` still install
(they are now empty, because the default install covers them), so old install commands
keep working.

Verify:

```bash
lofop version      # 1.3.3
lofop doctor       # environment + which ops backend is active
```

**A promise this book relies on.** LOFOP never surfaces a bare `ModuleNotFoundError`.
If you call something that needs an extra you do not have, it raises `DependencyError`
with the exact install command:

```python
>>> model.export("model.xml")      # OpenVINO, without lofop[openvino]
DependencyError: openvino export needs openvino, which is not installed. Install it with:
pip install "lofop[openvino]"  ...
```

`DependencyError` is also an `ImportError`, so an existing `except ImportError` around an
optional import keeps working.

Optionally, compile the native ops for a 20&ndash;200&times; speedup on box operations. It is
never required &mdash; there is a pure-Python fallback that produces identical results:

```python
from lofop.ops import build_native, backend
build_native()                    # needs g++/clang/MSVC
print(backend())                  # 'native', or 'cuda' if you built with cuda=True
```

## 2. Your first detection

```python
from lofop import LOFOP

model = LOFOP("lofop-s", num_classes=80)
results = model.predict("photo.jpg")

for result in results:
    print(result.boxes)     # [[x1, y1, x2, y2], ...] in the ORIGINAL image's pixels
    print(result.scores)    # descending confidence
    print(result.names)     # class name of each detection
    print(result.speed)     # {"preprocess_ms": ..., "inference_ms": ..., "postprocess_ms": ...}
```

`predict` always returns a **list**, one `Results` per input image, even for a single
image. That keeps the single and batch paths identical.

Without a trained checkpoint this model has random weights and will detect nothing
useful. To get real results, either train it (chapter 7) or open trained weights:

```python
model = LOFOP("runs/train/best.pt")    # architecture and class names come from the file
model = LOFOP("model.onnx")            # an export: runs without PyTorch, same interface
```

The five-minute end-to-end demo, which generates its own data and fills a metric table:

```bash
python examples/train_shapes.py --epochs 30 --workdir runs/shapes
```

## 3. LOFOP and the Detector class

`LOFOP(...)` is the one entry point. It opens whatever you give it and returns a model
with the same inference interface either way:

| You pass | You get | Can do |
|---|---|---|
| a LOFOP or LF-DETR name, config YAML, Config/dict, or built module | `Detector` (PyTorch) | everything |
| a `.pt` checkpoint (LOFOP 1.3+) | `Detector`, rebuilt from the file | everything |
| an exported `.onnx` file | `OnnxModel` (torch-free runtime) | predict, track, summary |
| an RT-DETR name (`rtdetr-l`, ...) | `RTDETRModel` (via `transformers`) | train, evaluate, predict, track, export |
| an RF-DETR name (`rfdetr-nano`, ...) | `RFDETRModel` (via `rfdetr`) | train, evaluate, predict, track, export |

```python
from lofop import LOFOP

model = LOFOP("lofop-s", num_classes=2)    # PyTorch Detector
model = LOFOP("runs/train/best.pt")        # PyTorch Detector, architecture from the file
model = LOFOP("model.onnx", device="cuda") # OnnxModel: no torch import at all
isinstance(model, LOFOP)                   # True for both
```

`import lofop` and `LOFOP("model.onnx")` never import PyTorch, so a serving process
starts fast and stays small. A TensorRT `.engine` file is refused with the reason and the
alternative, ONNX Runtime on the GPU (chapter 14).

`Detector` is the PyTorch model class. It wraps the lower layers without hiding them:
`det.model` is the real `torch.nn.Module`, and every lower-level API stays public.
`Detector(...)` still works exactly as before; `LOFOP(...)` is the same call plus
`.onnx` files.

### Construction

```python
Detector(
    model="lofop-s",            # variant name, YAML path, .pt checkpoint, Config/dict, or module
    *,
    num_classes=None,           # 80 unless a checkpoint fixes it
    checkpoint=None,            # weights for the architecture named by model
    class_names=None,           # names for your classes (default: the checkpoint's)
    image_size=None,            # square inference resolution (640, or the checkpoint's)
    device=None,                # "cpu" / "cuda"; auto-selects CUDA when available
    num_keypoints=None,         # pose variants only
    nms_mode=None,              # "greedy" (default) | "one_to_one" | "soft" | "free"; CNN variants
    pretrained=False,           # True: download published weights (native models: none yet)
)
```

`num_classes` may be left out when you pass `class_names`: the head is sized to the
names.

Five ways to say which model:

```python
Detector("lofop-n")                                 # variant name
Detector("n")                                       # the prefix is optional
Detector("lofop-n.pt")                              # the file if it exists, else the
                                                    # cached or downloaded hub weights
Detector("path/to/my-model.yaml")                   # your own config
Detector("runs/train/best.pt")                      # a checkpoint that records its model
Detector(already_built_module)                      # a module you built yourself
```

The names from LOFOP 1.2 (`lofop-detect-s`, `lofop-detect-n-seg`, `lofop-detect-q-n`,
...) remain silent aliases of the current ones, so existing scripts keep running.

Checkpoints written by `train()`, `save()` or `lofop train` (LOFOP 1.3 on) store the
model config, class names and image size next to the weights, which is what lets a bare
path rebuild the model. Older checkpoints hold weights only: name the architecture and
pass the file as `checkpoint=`, e.g. `Detector("s-v1", checkpoint="old.pt", num_classes=2)`.

`class_names` attaches human labels and is validated against `num_classes`:

```python
det = Detector("lofop-n", num_classes=3, class_names=["cat", "dog", "bird"])
hit = det.predict("pets.jpg")[0]
print([det.class_names[i] for i in hit.labels])     # ['cat', 'dog']
```

### The methods

| Method | Purpose | Chapter |
|---|---|---|
| `predict(source)` / `model(source)` | detect in images, folders, videos, streams | 3 |
| `add_callback(event, fn)` | react to prediction and training events | 20 |
| `names` | `{index: class name}` (property) | 3 |
| `summary()` | Keras-style layer table, GFLOPs and size | 5 |
| `preview_batch(...)` | render an augmented training batch with its labels | 7 |
| `track(frames)` | detect + assign identities across frames | 12 |
| `train(...)` | train the model | 7 |
| `evaluate(val_data)` | COCO-protocol metrics | 8 |
| `export(path, format=...)` | ONNX, OpenVINO, or any registered exporter | 14 |
| `save(path)` | write a self-describing checkpoint | 7 |
| `fuse()` | fold BatchNorm and RepConv branches into convolutions for deployment | 14 |
| `optimize()` | CPU inference optimisation | 14 |
| `to(device)`, `cuda()`, `cpu()` | move the model; chainable | 3 |
| `half()`, `float()`, `eval()` | FP16 / FP32 / inference mode; chainable | 3 |
| `compile(**kwargs)` | `torch.compile` the network for faster repeated inference; chainable | 3 |
| `num_parameters` | parameter count (property) | 5 |

### Device and precision

PyTorch is the default runtime: a variant name, a config YAML, a `.pt` checkpoint or a
built model module all open as PyTorch models, and only an exported `.onnx` file opens on
the torch-free runtime. PyTorch models move, change precision and compile with chainable
methods, each returning the model:

```python
model = LOFOP("lofop-s").cuda().half().eval()   # GPU, FP16, inference mode
model.to("cuda:1")                              # any torch device string
model.cpu().float()                             # back to CPU, FP32
model.compile()                                 # torch.compile; kwargs go to torch.compile
```

Inputs follow the model's device and precision automatically, and results always come
back as float32. A few things to know:

- `half()` rounds the weights to FP16. `float()` converts them back but cannot restore
  the lost precision, so results come back close to the original, not identical.
  Reload the checkpoint for exact FP32 weights.
- `train()` converts a half model back to FP32 (and logs it), since training runs in
  FP32 with AMP on GPUs.
- `export()` always reads FP32 weights. Pass `half=True` to export for FP16 targets
  (OpenVINO).
- `cuda()` without a usable GPU raises `LofopError` naming the problem.
- `compile()` compiles the network's forward (backbone, neck, head) in place; decoding
  stays eager. The first prediction afterwards compiles (seconds to a minute), later ones
  at the same input size run the compiled code, and predictions match the uncompiled
  model to float rounding. `train()`, `export()` and `save()` use the ordinary forward,
  so compiling never gets in their way. `model.compiled` says whether it was called.

An exported model (`LOFOP("model.onnx")`) has its device and precision fixed when it is
opened or exported, so these methods raise a `LofopError` that says what to do instead:
`LOFOP("model.onnx", device="cuda")`, or export with `half=True`. RT-DETR supports all of
them, and `compile()` (D-FINE too: prediction runs the compiled model,
training and export the ordinary one). RF-DETR supports `to` / `cuda` / `cpu` / `eval`,
but `rfdetr` manages its own precision and inference, so its `half()` points you to
`export(half=True)` and its `compile()` raises.

### predict in detail

```python
predict(source, *, conf=None, score_threshold=None, stream=False, save=False,
        save_dir="runs/predict", show=False, classes=None, vid_stride=1,
        show_labels=True, show_conf=True, text_prompts=None)
    -> list[Results]            # or a generator of Results with stream=True
```

`text_prompts` applies to open-vocabulary models only (`grounding-dino-tiny`, `-base`,
chapter 5); fixed-class models refuse it.

`source` is anything that stands for images:

```python
det.predict("a.jpg")                            # one path
det.predict(["a.jpg", "b.jpg", "c.jpg"])        # several
det.predict("photos/")                          # a folder (images and videos, sorted)
det.predict("photos/*.png")                     # a glob pattern
det.predict("clip.mp4")                         # a video, frame by frame
det.predict("rtsp://camera/stream")             # an RTSP / HTTP(S) stream
det.predict(0)                                  # webcam 0 (also the string "0")
det.predict(Image.open("a.jpg"))                # PIL
det.predict(frame)                              # HWC RGB numpy array: uint8, uint16 or float 0-1
det.predict(torch.rand(3, 640, 640))            # CHW tensor in [0, 1]
det.predict(torch.rand(8, 3, 640, 640))         # a batch: 8 results
det.predict(frame_generator())                  # any iterable of the above
```

Videos, streams and cameras are decoded with OpenCV, which `pip install lofop` installs
(`opencv-python-headless`). Frames you decode yourself always work.

#### Real-time: show, classes, vid_stride

```python
# A live webcam loop: people only, every 2nd frame, drawn in a window.
for result in model.predict(0, stream=True, show=True, classes="person", vid_stride=2):
    print(len(result), f"{result.speed['inference_ms']:.1f} ms")
```

- `classes` keeps only the classes you name: one class name or index, or a list
  (`classes=["person", "car"]`, `classes=[0, 2]`). An unknown name raises `LofopError`
  listing the model's classes. It combines with `conf` (the per-class thresholds apply
  first).
- `vid_stride=n` runs on every n-th frame of videos, streams and cameras. Frame names
  keep their original index (`clip_0`, `clip_3`, ...). Skipped frames are grabbed but
  not decoded, so a stride also saves the decode cost. Images and folders of images are
  never skipped.
- `show=True` draws each result in an OpenCV window. Press `q` or `Esc`, or close the
  window, to stop: the stream ends and the results so far are returned. A live window
  needs OpenCV's GUI build and a display. LOFOP's default `opencv-python-headless` has
  no windows, so `show=True` raises a `LofopError` saying to install `opencv-python`.
  On servers, use `save=True` instead.

`track()` takes the same three options.

#### Streaming

With `stream=True`, `predict` returns a generator that reads, runs and yields one image
at a time, so memory stays flat over an hour of video or a folder of 100k images:

```python
for result in model.predict("traffic.mp4", stream=True):
    count = sum(name == "car" for name in result.names)
```

`stream=False` (the default) collects the same results into a list. `model(source)` is
`model.predict(source)`.

#### Confidence thresholds

Every LOFOP path -- PyTorch, `lofop.runtime` and the C++ SDK -- defaults to a
confidence threshold of **0.25** and keeps a detection whose score is **at or above** it
(`>=`), so a model returns the same boxes before and after export. `evaluate` (and
validation during `train`) scores at 0.05 instead (`lofop.training.EVAL_SCORE_THRESHOLD`),
because mAP needs the low-confidence detections the inference default hides; the model's
own threshold is restored afterwards.

`conf` sets the threshold for one call; the model's own threshold is restored afterwards
even if the call raises. A float applies to every class; a mapping sets per-class
thresholds by name (or index), with `score_threshold` as the threshold for the rest:

```python
model.predict("crowd.jpg", conf=0.1)                       # recall-first, more boxes
model.predict("crowd.jpg", conf=0.6)                       # precision-first, fewer
model.predict("street.jpg", conf={"person": 0.5, "bicycle": 0.3}, score_threshold=0.25)
```

`score_threshold=` is the earlier spelling of a single threshold and still works.
Per-class thresholds decode once at the lowest threshold any class needs, then filter.
With greedy NMS that equals running each class at its own threshold, because a
lower-scoring box never suppresses a higher one. With Soft-NMS it is an approximation,
because decay depends on which neighbours were decoded. An unknown class name or a value
outside `[0, 1]` raises `LofopError`.

Boxes come back in the original image's coordinate system. LOFOP letterboxes internally
to `image_size` (an aspect-preserving resize with grey padding, the same transform used in
training and by every deployment runtime) and maps the boxes back, so you never do that
arithmetic yourself. A prediction that lies entirely in the padding is dropped.

#### Saving annotated images

`save=True` draws each result onto a copy of its **original** image and writes it to
`save_dir` (created if missing). Boxes carry class names and scores; segmentation
variants also get their masks tinted in the class colour, and pose variants get a dot for
every keypoint whose visibility probability is above 0.5.

```python
results = det.predict(["a.jpg", "b.png"], save=True)          # -> runs/predict/
print(results[0].save_path)                                    # runs/predict/a.jpg

det.predict("a.jpg", save=True, save_dir="out", show_conf=False)  # names only
det.predict("a.jpg", save=True, show_labels=False)                # scores only
```

Files are named after the source file (video frames as `<video>_<frame>`); PIL images
and tensors without a file name become `image_<i>.png`, where `i` is the position in the
call. JPEG sources are saved as JPEG
(quality 95) and everything else as PNG. **Nothing is ever overwritten:** if the name is
taken, LOFOP writes `a_1.jpg`, `a_2.jpg`, ... instead. The check uses an exclusive file
create, so it is safe even when several processes save into the same directory. The
path written is set as `save_path` on each returned `Results`; without `save=True` it
stays `None` and nothing touches the disk. To draw a result yourself, use
`result.plot()` or `result.save(path)` (chapter 4).

### Duplicate removal: NMS, or NMS-free

The CNN models decode with class-aware NMS by default (`nms_mode="greedy"`). The detectors
`lofop-n`, `-s`, `-m`, `-ex`, `lofop-mb-n` and `-mb-s` can also run **NMS-free**: their head
carries a second, *one-to-one* branch trained beside the usual *one-to-many* one (consistent
dual assignment, chapter 7 and `docs/lofop-detect.md` section 2.7). With
`nms_mode="one_to_one"` only that branch runs, and the detections are simply its top-scoring
locations: each location's best class, those at or above the confidence threshold, highest
first, at most `max_detections`. There is no NMS and no IoU threshold, in PyTorch, in
`lofop.runtime` and in the C++ SDK alike.

```python
det = Detector("lofop-n", num_classes=80)            # nms_mode "greedy": NMS
det = Detector("lofop-n", num_classes=80, nms_mode="soft")
det.model.nms_mode = "one_to_one"      # changeable at runtime, no retraining
det.model.nms_free                     # True now: the one-to-one branch, no NMS
```

Training trains both branches in every mode, and `save()` and training checkpoints remember
the mode. NMS is the default because it scores higher in our small benchmark (chapter 7).

| Mode | Behaviour | Use when |
|---|---|---|
| `greedy` *(default)* | classic class-aware NMS on the one-to-many branch | general use |
| `one_to_one` | top-k of the one-to-one branch; no NMS | exports with no NMS step; compare its mAP with `greedy` first |
| `soft` | decays overlapping scores instead of dropping them | crowded scenes, touching objects |
| `free` | keeps only 3&times;3 local score peaks; no suppression loop | latency matters |

Measured on `n` at 640px with 8,400 candidates: greedy 52.4 ms, soft 53.5 ms, free
49.2 ms per image on CPU; `one_to_one` skips the suppression step entirely.
Segmentation and pose models work the same way: their mask or keypoint head has a second
tower for the one-to-one branch. The `-v1` models keep the single-branch head and NMS
(`one_to_one` raises for them).

`nms_mode` does not apply to LF-DETR and the query variants of chapter 11 &mdash; they
never run suppression at all &mdash; and passing it raises a clear error.

## 4. The Results object

Every LOFOP inference path returns `Results`: `Detector.predict` and `track` (PyTorch),
and `LOFOP("model.onnx")` (torch-free). Code written against one serves the others
unchanged. It lives in `lofop.deploy.postprocess` and imports neither torch nor numpy.
`Detections` is the same class under its earlier name, so existing code keeps working.

```python
@dataclass(frozen=True)
class Results:
    boxes: list[list[float]]      # (K, 4) xyxy in original image pixels
    scores: list[float]           # K, descending
    labels: list[int]             # K class indices
    masks: Any = None             # (K, H, W) bool tensor  -- segmentation variants
    keypoints: Any = None         # (K, num_kp, 3)         -- pose variants
    tracker_ids: list[int] = None # K identities           -- from track()
    save_path: Path = None        # rendered image         -- predict(save=True)
    class_names: list[str] = None # the model's names, by class index
    orig_shape: tuple = None      # (height, width) of the source image
    speed: dict = {}              # preprocess_ms, inference_ms, postprocess_ms
    orig_img: Any = None          # the source image, for plot()
    source: str = None            # file name or "<video>_<frame>"
    texts: list[str] = None       # K recognized strings      -- OCR models
```

| Helper | Returns |
|---|---|
| `len(result)` | number of detections |
| `result.names` | class name of each detection (`class_<i>` when unknown) |
| `result.xyxy`, `.confidence`, `.class_id` | numpy arrays (needs numpy) |
| `result.to_dict(include_masks=False)` | JSON-ready dict: source, shape, speed, detections |
| `result.to_json(**json_kwargs)` | the same, as a string |
| `result.to_supervision()` | `supervision.Detections` (chapter 13), with class names |
| `result.plot(image=None, show_labels=True, show_conf=True)` | annotated PIL image |
| `result.save(path)` | writes `plot()` to `path` |
| `result.show(**plot_kwargs)` | opens `plot()` in the system image viewer; returns it |
| `result.save_crop(save_dir="runs/crops", file_name=None)` | one image per detection, by class; returns the paths |
| `result.select(indices)`, `.filter_by_class(thresholds, default)` | filtered copies |
| `result.text` | OCR: the recognized lines in reading order, joined by newlines |

```python
result = model.predict("photo.jpg")[0]
for box, score, name in zip(result.boxes, result.scores, result.names):
    print(f"{name}: {score:.2f} at {box}")

print(result.speed)                       # {'preprocess_ms': 3.1, 'inference_ms': 41.7, ...}
result.save("annotated/photo.jpg")        # boxes, masks and keypoints drawn
payload = result.to_json(indent=2)        # for an API response
```

`save_crop` writes each detection's box region to `save_dir/<class name>/<file_name>.jpg`.
`file_name` defaults to the source's stem. Boxes are clipped to the image, boxes with no
pixels left are skipped, and, like every LOFOP writer, it never overwrites a file
(`photo_1.jpg`, ...):

```python
for result in model.predict("shelf.jpg"):
    paths = result.save_crop("crops/")    # crops/bottle/shelf.jpg, crops/can/shelf.jpg, ...
```

`show()` uses Pillow's viewer, so it works with the default headless OpenCV. For a live
window over a video or camera, use `predict(source, show=True)`.

`boxes`, `scores` and `labels` stay plain Python lists, so results serialize, compare and
travel between processes with no numpy or torch on the host. When you want arrays, use
`xyxy`, `confidence` and `class_id`. The optional fields are `None` unless the model that
produced them fills them in, so code written against plain detection keeps working with
every variant. `plot()` draws on the image the result came from; for results built by
hand, pass the image: `result.plot(image)`.

OCR models fill `texts`, one string per box. `to_dict()` adds a `"text"` to each
detection and the joined `"text"` at the top level, `to_json()` keeps non-ASCII
characters as they are, and `plot()` writes each string in place of the class name.

## 5. Choosing a model

Two native families, LOFOP (CNN, dense heads) and LF-DETR (transformer), all pure
configuration. LF-DETR and the `lofop-q-*` variants never need NMS. The CNN models decode with
NMS by default, and those marked *NMS optional* can also run without it
(`nms_mode="one_to_one"`, chapter 3); the `-v1` models cannot. Measured parameter counts at 80
classes (the parameters inference uses; the CNN models train a second head branch, chapter 7):

| Name | Class | Params | Task | Notes |
|---|---|---:|---|---|
| `lofop-mb-n` | LofopDetect | 0.91M | detection | NMS optional, SwiftNetV2 backbone, smallest |
| `lofop-mb-s` | LofopDetect | 3.46M | detection | NMS optional, SwiftNetV2 backbone |
| `lofop-n` | LofopDetect | 1.79M | detection | NMS optional, edge-first |
| `lofop-s` | LofopDetect | 5.12M | detection | NMS optional, reference variant, the default |
| `lofop-m` | LofopDetect | 11.00M | detection | NMS optional, balanced GPU variant |
| `lofop-ex` | LofopDetect | 21.69M | detection | NMS optional, highest accuracy |
| `lofop-seg` | LofopSegment | 1.94M | + masks | NMS optional, prototype mask branch |
| `lofop-s-seg` | LofopSegment | 5.47M | + masks | NMS optional |
| `lofop-ex-seg` | LofopSegment | 22.64M | + masks | NMS optional |
| `lofop-pos` / `lofop-pose` | LofopPose | 1.89M | + keypoints | NMS optional, 17 keypoints by default |
| `lofop-s-pose` | LofopPose | 5.33M | + keypoints | NMS optional |
| `lofop-ex-pose` | LofopPose | 22.22M | + keypoints | NMS optional |
| `lf-detr-n` | LFDETR | 2.22M | detection | **NMS-free** transformer, chapter 11 |
| `lf-detr-s` | LFDETR | 6.16M | detection | **NMS-free** transformer |
| `lf-detr-ex` | LFDETR | 23.86M | detection | **NMS-free**, attention at strides 16 and 32 |
| `lofop-q-n` | LofopQuery | 1.28M | detection | NMS-free slate head |
| `lofop-q-s` | LofopQuery | 3.84M | detection | NMS-free slate head |
| `lofop-mbq-n` | LofopQuery | 0.86M | detection | SwiftNet + NMS-free slate head |
| `lf-detr-seg` | LofopDETRSegment | 2.40M | + masks | **NMS-free** masks, chapter 11 |
| `lf-detr-s-seg` | LofopDETRSegment | 6.48M | + masks | **NMS-free** masks |
| `lf-detr-ex-seg` | LofopDETRSegment | 25.13M | + masks | **NMS-free** masks |

Counts are the inference graph. LF-DETR and the `lofop-q-*` slate heads also train a few
thousand denoising weights (7,776 for `lf-detr-n`, chapter 11), which `num_parameters`
includes and export leaves out. Likewise the v2 detection, seg and pose models train
extra RepConv branches in the neck (26,240 weights for `lofop-n`), which `num_parameters`
counts until `fuse()` and which export merges away.

Every name accepts its short form (`n`, `seg`, `pos`), the `lofop-n-seg` / `lofop-n-pose`
spellings, and `lf-detr-*` also `lfdetr-n` or `LF-DETR-n` (`lfdetr-seg` for the masks). `lofop.list_models()` returns
every accepted name, by family.

The detection, seg and pose variants use the v2 architecture (RidgeNetV2 or SwiftNetV2,
DeltaFusionV2, a distribution head trained with CIoU + DFL; see `docs/lofop-detect.md`).
The LOFOP 1.2 models stay available under `-v1` names (`lofop-n-v1` 1.31M, `lofop-s-v1`
3.84M, `lofop-ex-v1` 20.12M, `lofop-mb-n-v1`, `lofop-n-seg-v1`, ...) so older checkpoints
keep loading. Call `det.fuse()` before deployment to fold BatchNorm into the convolutions
and merge the neck's RepConv branches (chapter 7). A fused model is for inference: it saves
and reloads as fused, but `train()` refuses it, so keep the unfused checkpoint for training.

Measured CPU latency at 640px, batch 1 (p50, fused, 4 threads, this release):
`lofop-n` 57 ms, `lf-detr-n` 130 ms, `lf-detr-s` 230 ms, `lf-detr-ex` 845 ms. The seg
and pose branches add roughly 5&ndash;11% parameters and almost no latency.

**How to choose.** Start at `lofop-s`. Move to `lofop-n` or `lofop-mb-n` if CPU or NPU
latency binds; move to `lofop-m` or `lofop-ex` if you have GPU budget and accuracy matters
more than speed. Pick `-seg` or `-pos` when you need masks or keypoints. Pick `lf-detr-*` (`lf-detr-seg` for masks)
when you want a transformer detector trained on set prediction, and budget more training
epochs, because set-prediction models converge more slowly. On CPU, LF-DETR costs about
twice the latency of the dense model of similar size. Pick a pretrained
adapter (`rfdetr-*`, `rtdetr-*`, `dfine-*`) when you have little labelled data, and
`grounding-dino-tiny` when the classes are only known as words.

```python
det = Detector("lf-detr-n", num_classes=80)
print(det.num_parameters)     # 2226912: 2219136 exported plus 7776 training-only
```

### Pretrained weights from the hub

> **Not available yet.** No native model has been trained on COCO and the repository is empty, so
> every call below raises a `LofopError` today. The adapters (`dfine-*`, `rtdetr-*`, `rfdetr-*`)
> do load their authors' published weights.

Native weights will live in the Hugging Face Hub repository
[`tedo001/LOFOPV1-WEIGHTS`](https://huggingface.co/tedo001/LOFOPV1-WEIGHTS), one
`<variant>.pt` and one `<variant>.onnx` per variant. Name the file and LOFOP finds it:

```python
model = LOFOP("lofop-n.pt")                 # PyTorch, fused for inference
model = LOFOP("lofop-n.onnx")               # torch-free runtime
model = LOFOP("lofop-n", pretrained=True)   # same as "lofop-n.pt"
```

The file is looked up in this order:

1. the path itself, when it exists (a local `lofop-n.pt` always wins);
2. the weights cache, `~/.cache/lofop/weights/`;
3. a download from the hub into that cache, resumed if interrupted.

Every download is checked with SHA-256: against `lofop/configs/weights.json` when the
release lists the file, otherwise against the hash the hub reports for it. A file that
fails the check is deleted, never loaded. A variant whose weights have not been uploaded
yet raises a `LofopError` that says so; `LOFOP("lofop-n")` still builds the architecture
with untrained weights. Old aliases resolve to the current file
(`"lofop-detect-n.pth"` fetches `lofop-n.pt`); a path with a directory
(`models/lofop-n.pt`) is never looked up on the hub.

| Variable | Default | Meaning |
|---|---|---|
| `LOFOP_HUB_URL` | `https://huggingface.co` | hub (or mirror) base URL |
| `LOFOP_HUB_REPO` | `tedo001/LOFOPV1-WEIGHTS` | repository id |
| `LOFOP_HUB_REVISION` | `main` | branch, tag or commit |
| `LOFOP_WEIGHTS_DIR` | `~/.cache/lofop/weights` | the cache |
| `HF_TOKEN` | unset | token for a private repository (sent to the hub host only) |

Offline, copy the files into the cache directory and nothing is downloaded. The same
functions are available directly, without torch: `lofop.weights.resolve_weights`,
`pretrained_weights`, `weights_dir`, `hub_file_url`.

The hub `.pt` files are fused (`fuse()`, chapter 7), so they are for inference:
`train()` refuses them. To fine-tune, start from `LOFOP("lofop-n")` or from an unfused
checkpoint.

**Publishing weights.** `scripts/publish_weights.py` turns a trained checkpoint into the
two hub files in one command:

```bash
python scripts/publish_weights.py runs/train/best.pt --variant lofop-n --no-upload
python scripts/publish_weights.py runs/train/best.pt --variant lofop-n --update-manifest
```

It fuses the model, saves `lofop-n.pt`, exports `lofop-n.onnx`, reloads both and checks
they reproduce the model's detections, and prints each file's SHA-256. Then it uploads them
with `huggingface_hub.HfApi` (`pip install huggingface_hub`; token from `--token`,
`$HF_TOKEN` or `huggingface-cli login`). `--update-manifest` records the hashes in
`lofop/configs/weights.json`, so the next release pins them. `--unfused` publishes a `.pt`
that can be fine-tuned; `--no-upload` stops after the checks.

### Third-party DETR models: RT-DETR, RF-DETR, D-FINE

`LOFOP(...)` also drives three Apache-2.0 transformer families through their own
libraries, behind the same `train` / `evaluate` / `predict` / `track` / `export`
interface and the same `Results`:

| Family | Names | Library | Weights |
|---|---|---|---|
| RT-DETR | `rtdetr-l`, `rtdetr-x`, `rtdetr-v2-s`, `rtdetr-v2-m`, `rtdetr-v2-l` (also `rtdetr-r18/r34/r50/r101`, `rtdetr-v2-x`) | `transformers` | Hugging Face Hub (`PekingU/...`) |
| RF-DETR | `rfdetr-nano`, `rfdetr-small`, `rfdetr-medium`, `rfdetr-large` | `rfdetr` | Roboflow's release |
| RF-DETR seg | `rfdetr-seg-nano`, `-small`, `-medium`, `-large`, `-xlarge`, `-2xlarge` | `rfdetr` | Roboflow's release |
| D-FINE | `dfine-n`, `dfine-s`, `dfine-m`, `dfine-l`, `dfine-x` | `transformers` | Hugging Face Hub (`ustc-community/dfine-*-coco`) |

```python
model = LOFOP("rtdetr-l")                    # COCO-pretrained, downloaded on first use
result = model.predict("street.jpg", conf=0.5)[0]
print(result.names, result.speed)

seg = LOFOP("rfdetr-seg-small")
print(seg.predict("street.jpg")[0].masks.shape)    # (K, H, W) bool

model.export("rtdetr-l.onnx")                # runs in LOFOP("rtdetr-l.onnx"), no torch
LOFOP("rfdetr-nano").export("rf.xml", format="openvino")
```

`rtdetr-l` and `rtdetr-x` map to the ResNet-50 and ResNet-101 checkpoints, the
`transformers` releases closest to the paper's L and X sizes. Every family comes
pretrained on COCO and fine-tunes on your data with the same call as a native model;
`evaluate()` scores with LOFOP's COCO-protocol evaluator, matching classes by name, and
`fuse()` is a no-op:

```python
model = LOFOP("dfine-s")
model.train(data="my_data.yaml", epochs=50, imgsz=640, batch=8)   # CUDA + mixed precision
metrics = model.evaluate(data="my_data.yaml", batch_size=8)
print(metrics.map50_95, metrics.map50)                            # AP^val, AP_50^val
model.export(format="torch_export")     # or onnx, openvino, litert
LOFOP("dfine-s", weights="runs/detr/<run>/best")                  # reload the fine-tuned model
LOFOP("dfine-s", revision="main")                                 # the newest files on the hub
```

D-FINE shares RT-DETR's code path (`DFINEModel`): the same
training loop, class-head retargeting that keeps the rows of classes the model already
knew, and an ONNX export that runs torch-free. RF-DETR trains with rfdetr's own trainer
(`pip install "lofop[detr-train]"`); its ONNX, OpenVINO and LiteRT exports use
rfdetr's exporters, `torch_export` and `torchscript` LOFOP's. (On PyTorch 2.16 the OpenVINO file is
made from rfdetr's ONNX export, because the direct conversion needs TorchScript.) Training runs on CUDA; CPU
training needs an explicit `device="cpu"`.

LOFOP follows rfdetr's trainer through a PyTorch Lightning callback
(`lofop.mlops.lightning`), so an RF-DETR run reports `train.batch_end`, `train.epoch_end` and
`checkpoint.saved` like the other models, `lofop.mlops.track` records its history, and
`model.stop_training()` ends it after the current batch. Continue a run with
`model.train(..., resume="<output_dir>/last.ckpt")`. Two things to know: the metrics of each
epoch are rfdetr's own (it scores its averaged EMA weights; the final `train.end` metrics come
from LOFOP's evaluator), and this needs rfdetr 1.6 or newer. With an older rfdetr the run still
trains, LOFOP warns that it has no epochs to record, and `stop_training()` raises an error that
says so.

**The licence guardrail.** `rfdetr[plus]` models &mdash; `rfdetr-atto`, `rfdetr-femto`,
`rfdetr-pico`, `rfdetr-xl`, `rfdetr-2xl` &mdash; are distributed under Roboflow's
Platform Model License, not Apache-2.0. LOFOP refuses them with a `ModelError` that
says why, *before* importing any model library, and refuses any RF-DETR class whose
own configuration reports a licence other than Apache-2.0 or MIT (the two permissive
licences in `lofop.zoo.PERMISSIVE_LICENSES`; `lofop.zoo.is_permissive_license()` checks a
licence string). Two families offered in 1.3.2 are refused the same way: DEIMv2
(`deim-*`), whose own licence covers code, architecture and weights and allows
non-commercial use only (1.3.2 listed it as Apache-2.0, which was wrong), and LF-BACKV3 (`lf-backv3-*`), built on weights under Meta's
DINOv3 License. LOFOP 1.3.2 still opens checkpoints trained with them. YOLOv9 is not offered at all: its
original code and weights are GPL-3.0, and no MIT-licensed package with verifiable
provenance exists. Every model `LOFOP(...)` loads is Apache-2.0 (or MIT, for TrOCR).

```python
>>> LOFOP("rfdetr-xl")
ModelError: 'rfdetr-xl' is an rfdetr[plus] model, distributed under Roboflow's Platform
Model License rather than Apache-2.0. LOFOP excludes it so that everything LOFOP(...)
loads stays Apache-2.0 and safe for commercial use
```

### Open-vocabulary detection: Grounding DINO

`grounding-dino-tiny` and `grounding-dino-base` (Apache-2.0 code and weights, via
`transformers`) detect whatever text prompts name, with no training:

```python
finder = LOFOP("grounding-dino-tiny")
result = finder.predict("site.jpg", text_prompts=["helmet", "safety vest"])[0]
print(result.class_names)      # ['helmet', 'safety vest']: the prompts, in order
print(result.names, result.scores, result.boxes)

finder.predict("next.jpg")                         # same prompts until replaced
finder.predict("x.jpg", text_prompts="person. car", classes="car", conf={"person": 0.5})
metrics = finder.evaluate("coco128")               # zero-shot, prompted with the dataset's names
```

`text_prompts` takes a phrase, several phrases separated by `"."`, or a list. The prompts
become the class names of standard `Results`, so `classes=`, per-class `conf=`,
`save`, `show` and `track` work unchanged. Each query's score for a prompt is the highest
probability Grounding DINO gives any of that prompt's tokens; the best `max_detections`
(query, prompt) pairs above the threshold are kept, without NMS. Fixed-class models refuse
`text_prompts` with a `LofopError` that points here. Grounding DINO runs zero-shot in
PyTorch: `train()` and `export()` are refused (its graph takes text as well as pixels) &mdash;
to deploy, label a few images with it and train a LOFOP detector. On the command line:
`lofop predict --model grounding-dino-tiny --source site.jpg --text-prompts helmet "safety vest"`.

### Licences at a glance

| Component | Licence |
|---|---|
| LOFOP: core, SDK, runtime, C++ SDK, LOFOP-Detect, LF-DETR, OCR | Apache-2.0 |
| Grounding DINO, RT-DETR, D-FINE, RF-DETR (non-plus) | Apache-2.0 |
| PP-OCR (`rapidocr`, `ppocr-v4`), docTR (`doctr-mobile`, `doctr-resnet50`) | Apache-2.0 |
| TrOCR | MIT |

Apache-2.0 and MIT are both permissive: commercial use, modification and redistribution
are allowed, and the two combine without conflict. Keep the copyright and licence notices
(and, for Apache-2.0 parts, the `NOTICE` file and a note on files you changed). Datasets
keep their own licences; the dataset hub logs each one on download. `NOTICE` in the
distribution has the full statement.

### Reading text: OCR models

OCR models find text lines and read them; each result's `texts` holds the strings
(chapter 4). They share the lifecycle of every other family:

| Name | What it is | Needs | train | export |
|---|---|---|---|---|
| `lofop-ocr-n`, `lofop-ocr-s` | native: DB text detector + CTC line recognizer on SwiftNetV2 / RidgeNetV2 (1.20M / 3.49M) | nothing extra | yes | onnx, openvino, litert, torchscript |
| `rapidocr` (= `ppocr-v3`), `ppocr-v4` | PP-OCR via RapidOCR, Apache-2.0, **torch-free** | `lofop[ocr]` | no (PaddlePaddle) | onnx, openvino |
| `doctr-mobile`, `doctr-resnet50` | docTR, Apache-2.0 | `lofop[ocr]` | no (docTR's scripts) | onnx, openvino |
| `trocr-small`, `trocr-base` | TrOCR line reader, MIT; `detector=` adds line finding | `transformers` | yes | no (autoregressive) |

```python
reader = LOFOP("rapidocr")                 # bundled PP-OCRv3 models, no download
result = reader.predict("invoice.png")[0]
print(result.text)                          # lines in reading order

ocr = LOFOP("lofop-ocr-n")                  # train on boxes whose attributes["text"] is set
ocr.train(data="my_text.yaml", epochs=100, imgsz=640, batch=8)
metrics = ocr.evaluate(data="my_text.yaml")
print(metrics.map50, metrics.word_accuracy, metrics.char_error_rate, metrics.e2e_f1)
ocr.export(format="onnx")                   # lofop-ocr-n.onnx + lofop-ocr-n.rec.onnx
LOFOP("lofop-ocr-n.onnx").predict("invoice.png")   # torch-free

lines = LOFOP("trocr-small", detector="rapidocr")  # PP-OCR finds lines, TrOCR reads them
```

An OCR dataset is an ordinary LOFOP dataset whose boxes carry their transcription in
`attributes["text"]` (`"###"` marks unreadable text to ignore); COCO files with a
`text` or `utf8_string` field per annotation load that way, and
`lofop.data.synthetic.generate_text_dataset()` writes one for smoke tests. `evaluate()`
returns `OCRMetrics`: box mAP@50:95 and mAP@50 (`map50_95`, `map50`), `word_accuracy` and
`char_error_rate` on the ground-truth lines, and end-to-end `e2e_precision`,
`e2e_recall`, `e2e_f1` (a match needs IoU >= 0.5 and the exact text). An exported OCR
model is a detector file with the contract in its metadata plus `<name>.rec.onnx`
beside it; `LOFOP("<name>.onnx")` runs the pair with onnxruntime only.

### The model zoo

Every model in one table: the native variants' parameters and FLOPs are measured,
their COCO accuracy is pending pretraining, and the adapters show their authors'
published COCO `val2017` numbers. Regenerate it with
`python scripts/generate_zoo_table.py --write README.md SDK_BOOK.md`.

<!-- zoo-table:start -->
| Model | Task | Input shape | Dataset | AP^val | AP_50^val | Params(M) | FLOPs(G) | Supported Exports |
|---|---|---|---|---|---|---|---|---|
| **lofop-mb-n** | detect | 640×640 | COCO val2017 | pending | pending | 0.94 | 6.0 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-mb-s** | detect | 640×640 | COCO val2017 | pending | pending | 3.52 | 13.1 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-n** | detect | 640×640 | COCO val2017 | pending | pending | 1.81 | 8.9 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-s** | detect | 640×640 | COCO val2017 | pending | pending | 5.18 | 19.8 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-m** | detect | 640×640 | COCO val2017 | pending | pending | 11.10 | 45.4 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-ex** | detect | 640×640 | COCO val2017 | pending | pending | 21.85 | 82.9 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-seg** | segment | 640×640 | COCO val2017 | pending | pending | 1.97 | 11.3 | onnx, openvino, litert, torch_export, torchscript |
| **lofop-pos** | pose | 640×640 | COCO val2017 (keypoints) | pending | pending | 1.91 | 10.7 | onnx, openvino, litert, torch_export, torchscript |
| **lf-detr-n** | detect | 640×640 | COCO val2017 | pending | pending | 2.23 | 9.3 | onnx, openvino, litert, torch_export, torchscript |
| **lf-detr-s** | detect | 640×640 | COCO val2017 | pending | pending | 6.17 | 20.3 | onnx, openvino, litert, torch_export, torchscript |
| **lf-detr-ex** | detect | 640×640 | COCO val2017 | pending | pending | 23.89 | 95.3 | onnx, openvino, litert, torch_export, torchscript |
| **lf-detr-seg** | segment | 640×640 | COCO val2017 | pending | pending | 2.41 | 11.5 | onnx, openvino, litert, torch_export, torchscript |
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

Native rows: parameters and FLOPs measured by `scripts/generate_zoo_table.py` (FLOPs = 2 x
MACs of convolutions, linear layers and attention for one image at the listed input, via
`lofop.utils.benchmark.count_flops`; OCR rows include one text line at the recognizer's widest
input). Parameters and FLOPs are what inference runs: `lofop-n/s/m/ex` (with their
seg / pose variants) and `lofop-mb-n/s` train two head branches (consistent dual assignment)
and deploy one of them, so the branch that is not decoded is counted in neither. The two have
the same size. AP is `pending`: no native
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

### What each family can do

An action marked "—" raises an error that names an alternative. The table is
`lofop.capabilities.FAMILIES`; `lofop.capabilities.family_of("dfine-n")` returns one row. After
changing it, run `python scripts/generate_capability_table.py --write`.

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

### Inspecting a model: summary()

```python
summary(input_size=None, depth=2, *, show_trainable=False, ascii=None) -> str
```

`summary()` runs one dummy batch through the model on the detector's device and prints
the table in the layout of Keras 3's `model.summary()`: every submodule down to `depth`
levels with its class, the shape of each output it produced and its parameter count. It
returns the same text.

```python
det = Detector("lofop-seg", num_classes=3, image_size=128)
det.summary(depth=1)
```

```text
Model: "lofop-seg" (segment, input: (1, 3, 128, 128), device: cpu, fused: no)
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ backbone (RidgeNetV2)           │ [(None, 64, 16, 16),   │     1,234,560 │
│                                 │  (None, 128, 8, 8),    │               │
│                                 │  (None, 256, 4, 4)]    │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ neck (DeltaFusionV2)            │ [(None, 64, 16, 16),   │       342,922 │
│                                 │  (None, 64, 8, 8),     │               │
│                                 │  (None, 64, 4, 4)]     │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ head (ApexHead)                 │ [(None, 3, 16, 16),    │       189,512 │
│                                 │  (None, 3, 8, 8),      │               │
│                                 │  (None, 3, 4, 4),      │               │
│                                 │  ... (+6 more)]        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ mask_head (StencilHead)         │ [(None, 16, 32, 32),   │       158,240 │
│                                 │  (None, 16, 16, 16),   │               │
│                                 │  (None, 16, 8, 8),     │               │
│                                 │  (None, 16, 4, 4)]     │               │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 1,925,234 (7.34 MB)
 Trainable params: 1,925,234 (7.34 MB)
 Non-trainable params: 0 (0.00 B)
 Compute: 0.42 GFLOPs | Edge Size: 3.67 MB (FP16) / 1.84 MB (INT8)
```

How to read it:

- **The title** names the model (its variant name, or the file stem for a checkpoint or
  config), the task, the dummy input, the device and whether `fuse()` has run. `fused: no`
  means batch-norms and RepConv branches are still separate, as they are for training.
- **Output Shape** writes the batch axis as `None`, as Keras does. A module that returned
  several tensors (a feature pyramid), or ran more than once (a head shared across
  levels), lists them as `[(...), (...)]`, one per line. After four entries the rest
  collapse into `... (+N more)`. A `-` means the module never ran as a unit (a
  `ModuleList` container, for example).
- **Param #** includes the module's children, so nested rows add up to their parent.
  The footer counts each parameter once.
- **Total / Trainable / Non-trainable params** carry their memory at the model's
  current precision, in 1024-based units (after `half()`, 2 bytes per parameter). Freeze
  a backbone with `requires_grad_(False)` and it moves to the non-trainable line;
  `show_trainable=True` adds Keras's `Trainable` column (`Y`, `N`, `partial`, or `-`
  for a layer without parameters).
- **Compute** comes from `lofop.utils.count_flops`: 2 &times; multiply-accumulates of every
  convolution and linear layer, at `input_size` (default: the detector's `image_size`;
  pass an int or `(height, width)`). Normalisation and activations are not counted. The
  dummy pass goes through `predict`, not the bare forward, so segmentation and pose heads
  appear with their shapes and count towards it.
- **Edge Size** is the weights alone at 2 bytes (FP16) and 1 byte (INT8) per parameter,
  quantisation scales and buffers excluded: an estimate of an exported file's size.
  Call `fuse()` first for the deployed numbers: it folds batch-norms and RepConv branches
  away (chapter 14).

The borders are Unicode box characters. Where standard output cannot print them (a
Windows console with a legacy code page, some CI logs) the table switches to `=` and `-`
lines by itself; `ascii=True` forces that and `ascii=False` forces the boxes.

An exported model summarises the same way, without PyTorch: `LOFOP("model.onnx").summary()`
lists the graph's inputs and outputs, and its footer counts the stored weights (all
non-trainable) with the opset, file size and execution providers.

The model's train/eval mode is restored afterwards. For the numbers as data rather than
text, call `lofop.utils.summarize_model(det.model, 640, forward=det.model.predict)`. It
returns a `ModelSummary` with a `rows` tuple and the totals as attributes, and its
`render(ascii=False, show_trainable=False)` draws the table.

---

# Part II &mdash; The core workflow

## 6. Datasets

LOFOP normalises COCO, YOLO and VOC into one canonical model, so N formats need N
adapters instead of N&sup2; converters. This layer needs no PyTorch.

```python
from lofop.data import load_dataset, save_dataset, convert_dataset

data = load_dataset("coco", "instances.json", image_root="images/")
print(data)          # Dataset(name=..., categories=80, samples=5000, annotations=36781)
```

### The dataset hub: datasets by name

COCO, COCO128, Objects365 and Pascal VOC download, unpack and convert with one call.
Every split ends up as COCO-format JSON plus an image folder, whatever the original
format, and any `data=` argument in this book accepts the name instead of paths:

```python
from lofop import LOFOP

model = LOFOP("lofop-s", num_classes=80)
model.train(data="coco128", epochs=3)          # 128 images, fetched on first use
```

| Name | Classes | Download | Fetched by `data="..."` | Splits |
|---|---:|---:|---|---|
| `coco128` | 80 | 0.27 GB | yes | train = val (the first 128 train2017 images) |
| `coco` | 80 | 19.3 GB | no, download first | train2017, val2017 |
| `voc` | 20 | 2.8 GB | no, download first | train = VOC2007+2012 trainval, val = VOC2007 test |
| `objects365` | 365 | 712 GB | no, download first | train, val |

`coco128` is a smoke-test set: train and val are the same images, so its mAP says the
pipeline works, not that the model generalises. LOFOP builds it from the official COCO
annotations and the per-image COCO URLs. The large datasets are never downloaded as a side
effect. Naming one that is not on disk raises a `DataError` that tells you the command:

```bash
lofop dataset download --name coco                  # train and val
lofop dataset download --name coco --splits val     # 1 GB of images instead of 19 GB
lofop dataset list                                  # names, sizes, what is prepared
```

or, from Python:

```python
from lofop.data import download_dataset

coco = download_dataset("coco", splits=("val",))   # -> PreparedDataset
val = coco.load("val")                             # a canonical Dataset, chapter 6
coco.data_spec()                                   # the data: mapping train() reads
```

```python
download_dataset(name, root="~/.cache/lofop/datasets", splits=("train", "val"), *,
                 mirror=None, keep_archives=False, retries=5, force=False)
    -> PreparedDataset
```

What the downloader does for you:

- **Resumes.** A file in progress is kept as `<name>.part`. A dropped connection is
  retried (`retries` times, with backoff) from the byte it stopped at, using HTTP `Range`
  requests, and running the same command again after Ctrl+C or a crash continues it too.
  A server that ignores `Range` is detected and the file restarts cleanly.
- **Reports progress** in the log at most every five seconds: bytes, percent, rate and
  time left.
- **Verifies.** COCO and VOC archives must match the checksum in LOFOP's dataset file, also
  when they come from a `mirror=`. A file that does not is deleted. Objects365 publishes no
  checksums.
- **Extracts safely.** Zip and tar archives are unpacked with a check that rejects
  absolute paths and `..`, and tar links are skipped. Archives are deleted once
  extracted unless `keep_archives=True`.
- **Converts.** VOC XML becomes COCO JSON with the standard 20-class order. Objects365
  annotations are re-pointed at the extracted image folders, and images missing from the
  archives are dropped with a warning instead of failing mid-epoch.
- **Prepares once.** A finished dataset records its splits in `<root>/<name>/lofop.yaml`,
  so the second `data="coco"` is instant. `force=True` prepares it again. Downloads are
  shared, so `coco128` reuses the annotation archive of an earlier `coco` download.

`root` defaults to `~/.cache/lofop/datasets`, or `$LOFOP_DATASETS_DIR` if set. `mirror=`
replaces the download host, for a local copy or a closer mirror. Before it starts, the
hub logs the dataset's licence and warns when the disk has less than twice the download
size free.

Your own datasets register the same way. A dataset is a YAML file like those in
`lofop/configs/data/` (name, `base_url`, `files` with the splits that need each, a
`builder`: `coco`, `coco_subset`, `voc` or `objects365`, and where each split's
annotations and images end up):

```python
from lofop.data import DATASETS

DATASETS.register("my-data.yaml")          # or a mapping, or a DatasetSpec
DATASETS.names()                           # ['coco', 'coco128', 'my-data', ...]
```

The hub uses the standard library and PyYAML only, so it runs without PyTorch.

### The canonical model

```python
from lofop.data import Dataset, Sample, BoxAnnotation, Category

dataset = Dataset(
    name="my-data",
    categories=[Category(id=1, name="widget")],
    image_root="images/",
)
dataset.add_sample(Sample(
    image="0001.jpg", width=1920, height=1080,
    annotations=[BoxAnnotation(bbox=(100.0, 50.0, 300.0, 400.0), category_id=1)],
))
```

Boxes are always `(x1, y1, x2, y2)` in **absolute pixels**. Normalised formats convert at
the adapter boundary, where image sizes are known.

`BoxAnnotation` optionally carries richer labels:

```python
BoxAnnotation(
    bbox=(10.0, 10.0, 90.0, 120.0),
    category_id=1,
    segmentation=[[10, 10, 90, 10, 90, 120]],      # polygons, absolute pixels
    keypoints=[(30.0, 40.0, 2), (50.0, 80.0, 1)],  # (x, y, visibility)
)
```

### Converting, validating, inspecting

```python
convert_dataset("coco", "instances.json", "yolo", "out/", image_root="images/")

from lofop.data import validate_dataset
report = validate_dataset(data)
print(report.errors)        # blocking: degenerate boxes, dangling categories, missing files
print(report.warnings)      # advisory

from lofop.data import compute_stats
stats = compute_stats(data)
print(stats.per_class_counts, stats.size_breakdown)

from lofop.data import visualize_dataset
visualize_dataset(data, "vis/", limit=20)     # ground-truth boxes drawn onto images
```

Validation returns a report rather than raising, so you can decide what is fatal. The
CLI equivalent exits 1 on errors, which is what you want in CI.

### Synthetic data for smoke tests

```python
from lofop.data.synthetic import generate_shapes_dataset
train = generate_shapes_dataset("/tmp/t", num_images=64, image_size=128, seed=1)
```

## 7. Training

The one-call path:

```python
from lofop import LOFOP

model = LOFOP("lofop-s", num_classes=2)
metrics = model.train(data="data.yaml", epochs=100, imgsz=640, batch=16)
```

`data` is a dataset description: a YAML file or mapping with `format`, `train_source`
(or `train`), optional `val_source` (or `val`), `image_root`, `image_size` and
`strong_augment` -- exactly the `data:` section of a training config, and a whole
training config file works too. It can also be a canonical `Dataset`. When the model
still has placeholder class names, it adopts the dataset's, so predictions and
checkpoints carry real names. A dataset with more classes than the model predicts is
rejected up front with a `ModelError`, instead of failing mid-epoch.

`data` can also name a hub dataset (chapter 6): `data="coco128"`, `data="coco"`. In a
config file, `data: {dataset: coco, image_size: 640}` resolves the dataset and keeps your
other keys. When train and val images live in different folders, as in COCO, give
`train_image_root` and `val_image_root` instead of one `image_root`.

The explicit form, as in earlier releases, still works:

```python
det = Detector("lofop-s", class_names=["cat", "dog"])   # 2 classes, from the names
metrics = det.train(
    data_format="coco",
    train_source="train.json",
    val_source="val.json",
    image_root="images/",
    epochs=100,
    batch_size=16,
    lr=0.01,
    checkpoint_dir="runs/train",
    strong_augment=True,
)
print(metrics.map50, metrics.map50_95)
```

Or from canonical datasets you already have:

```python
det.train(train_data=train, val_data=val, epochs=50)
```

After training, the detector holds the trained EMA weights and is immediately usable.
Checkpoints are written atomically to `checkpoint_dir` as `best.pt` and `last.pt`, and
each records the architecture, class names and image size: `LOFOP("runs/train/best.pt")`
reopens the model with nothing else to remember.

### TrainConfig: typed options

`TrainConfig` is a dataclass of every training option, with its default, so an IDE
completes and type-checks them:

```python
from lofop.sdk import TrainConfig

config = TrainConfig(data="data.yaml", epochs=300, batch_size=32, image_size=640,
                     grad_accum_steps=2, close_mosaic_epochs=15, strong_augment=True)
model.train(config)
model.train(config, lr=0.02)          # keywords override the config's fields
```

Flat keywords and the config are interchangeable. `imgsz`, `batch` and `project` are
aliases of `image_size`, `batch_size` and `checkpoint_dir`. Keywords that are not fields
(`min_delta`, `scheduler_kwargs`, `find_unused_parameters`, ...) go to the `Trainer` via
`config.extra`. Its defaults are the `Trainer`'s own; a test keeps them in step.

### Everything you can pass

`train` forwards unknown keyword arguments straight to `Trainer`:

```python
det.train(
    train_data=train, val_data=val,
    epochs=300, batch_size=32, lr=0.01,
    optimizer="SGD",                 # or "AdamW"
    weight_decay=0.0005,
    warmup_epochs=3.0,
    scheduler="warmup_cosine",       # warmup_linear | constant | step
    scheduler_kwargs={},
    amp=True,                        # mixed precision
    workers=8,                       # dataloader workers
    patience=30, min_delta=0.001,    # early stopping
    eval_interval=5,                 # evaluate every 5 epochs and after the last (default 1)
    device="cuda",
)
```

### Augmentation

`strong_augment=True` enables LOFOP's original recipe: a 2&times;2 mosaic combining four
images plus colour jitter, on top of the default horizontal flip. Tensor-native, no
external augmentation library.

```python
det.train(train_data=train, epochs=200, strong_augment=True)
```

Recommended for real-data runs. It is off by default so existing runs and benchmarks are
unchanged. It works for every task: masks and keypoints move with their objects.

### Training recipes

`recipe=` applies a tested set of optimizer, regularization and augmentation settings for
the model's family in one word. Every keyword you pass to `train()` still wins, and
`recipe_options` replaces single values:

```python
det = LOFOP("lofop-s", class_names=names)
det.train(data="coco", epochs=300, recipe="coco")              # from scratch, large data
det.train(data="my.yaml", epochs=50, recipe="finetune")        # from trained weights
det.train(data="coco", epochs=300, recipe="coco", lr=0.02,     # your lr wins
          recipe_options={"mixup_probability": 0.1, "drop_path": 0.05})
```

| | CNN detectors (`lofop-*`, seg, pose) | Query detectors (`lf-detr-*`, `lofop-q-*`) |
|---|---|---|
| optimizer | SGD, Nesterov momentum 0.937, lr 0.01 (`finetune`: 0.002) | AdamW, lr 2e-4 (`finetune`: 1e-4, backbone at 0.1x) |
| weight decay | 5e-4, on convolution / linear weights only | 1e-4, on weights only |
| gradient clipping | norm 10 | norm 0.1 |
| warmup | 3 epochs (`finetune`: 1) | 2 epochs (`finetune`: 1) |
| mosaic | always (`finetune`: half the items) | half the items |
| random zoom / shift | scale 0.5-1.5, shift 10% (`finetune`: 0.7-1.3); a mosaic keeps its four images at full size, so this is the scale objects appear at | same |
| mixup | 0 / 0.05 / 0.15 for tiny / small / large models | 0 / 0.05 / 0.1 |
| copy-paste (segmentation) | 0.1, 0.3 for large models | 0.1 |
| stochastic depth | 0 / 0.05 / 0.1 | 0 |
| mosaic and mixup off for the last | epochs / 10 epochs, at most 15 | same |

Model size comes from the parameter count: tiny below 3.5 M (`lofop-n`, `lofop-seg`,
`lf-detr-n`), small below 8 M (`lofop-s`). Small detectors underfit large datasets, so
their regularization stays light.

What each part does:

- **No decay on normalization weights and biases.** Weight decay pulls weights toward
  zero. On BatchNorm scales, biases and layer scales that only hurts, so the recipes
  decay convolution and linear weights only.
- **Random zoom and shift** (`affine_scale`, `affine_translate`) shows objects at more
  sizes and positions than letterboxing alone.
- **Mixup** blends two training images and keeps the objects of both.
- **Copy-paste** cuts instances out of one image by their masks and pastes them onto
  another: the strongest augmentation for instance segmentation.
- **Stochastic depth** randomly skips residual blocks of the backbone during training. It
  runs as forward hooks that are removed when training ends: it adds no parameters and
  changes nothing at inference, in checkpoints or in export.
- **AdamW with tight clipping** is the optimizer setting transformer detectors need; SGD
  at 0.01 trains them poorly. `finetune` also slows the backbone to 0.1x, because it is
  already trained; `coco` starts from random weights, so there it learns at the full rate.

None of this changes the architecture, so latency is unchanged. Checkpoints record the
recipe they were trained with (`extra.lofop.recipe`). The settings are a starting point,
not a measured optimum: `benchmarks/recipe_ablation.py` trains the same model with the
full recipe and with one part removed at a time, and a part belongs in the recipe only if
removing it lowers mAP on your data:

```bash
python benchmarks/recipe_ablation.py --model lofop-n --data coco128 --epochs 50
```

The pieces are also usable alone: the `Trainer` takes `momentum`, `nesterov`,
`no_decay_norm_bias`, `backbone_lr_scale` and `clip_grad_norm`; `DetectionTorchDataset`
takes `affine_scale`, `affine_translate`, `mixup_probability` and
`copy_paste_probability`; `lofop.training.attach_drop_path(model, rate)` adds stochastic
depth. Their defaults keep today's behaviour.

### Previewing a batch

Before a long run, look at what the network will actually see:

```python
path = det.preview_batch("coco", "train.json", image_root="images/", batch_size=8)
# runs/preview/batch_preview.png
det.preview_batch(data="coco128")                  # a hub dataset or data: mapping
```

```python
preview_batch(data_format="coco", source=None, image_root="", batch_size=4,
              strong_augment=True, output_path="runs/preview/batch_preview.png",
              *, data=None, split="train") -> Path
```

`preview_batch` builds the same `DetectionTorchDataset` that `train()` would, with this
detector's `image_size`, the shared letterbox, and the task's targets. It then draws one
random batch and tiles the images into a grid, with the ground-truth boxes and class names
drawn on. Segmentation variants also show their instance masks and pose variants their
labelled keypoints. `strong_augment=True` (the default here) previews mosaic and colour
jitter, for every task: the masks and keypoints move with their objects. `source` may also be an already-loaded `Dataset`.
`batch_size` is capped at the dataset size, and the grid is the smallest square that
fits. The file at `output_path` is replaced if it exists, and its directory is created.

The dataset is checked with `validate_dataset()` first. Any finding is logged as a
warning that lists the first ten issues (duplicate images, out-of-bounds or degenerate
boxes, missing files, ...). The preview still renders when it can, so you can see the
problem rather than just read about it.

### Dropping to the Trainer

When you need full control:

```python
from lofop.training import Trainer, DetectionTorchDataset

train_ds = DetectionTorchDataset(train, image_size=640, augment=True, strong_augment=True)
val_ds = DetectionTorchDataset(val, image_size=640)

trainer = Trainer(det.model, train_ds, val_ds, epochs=100, batch_size=16, lr=0.01)
metrics = trainer.fit()
trainer.resume()        # continue from last.pt
```

### Stopping and resuming a run

A run can be stopped from another thread (a GUI, a signal handler) and resumed later
with nothing lost:

```python
import threading

det = LOFOP("lofop-s", device="cuda")
worker = threading.Thread(target=det.train, kwargs=dict(data="coco", epochs=300))
worker.start()
...
det.stop_training()                 # finish this epoch, save last.pt, return
det.stop_training(immediate=True)   # or: stop after the current optimizer step

det.train(data="coco", epochs=300, resume=True)   # continue from runs/train/last.pt
```

`last.pt` holds the weights, optimizer, learning-rate schedule, AMP grad scaler, EMA
weights, early-stopping counters and the position in the epoch. Each epoch's sample
order is drawn from a seed stored in the checkpoint, so a run stopped mid-epoch resumes
on exactly the batches it had left: the resumed run ends with the same weights as one
that never stopped (without augmentation, whose randomness is not replayed). With the
`Trainer` directly, call `trainer.request_stop(immediate=...)` and `trainer.resume()`.
The run emits `train.stopped` (`epoch`, `next_batch`, `path`) when it stops early.

### Watching every batch, and training hooks

`train.batch_end` fires after every batch with `epoch`, `batch`, `batches`, `losses`
(`total`, `cls`, `box`, `quality`, `dfl` as floats), `lr`, `images`, `seconds` and
`memory_mb` (CUDA memory allocated, `None` on the CPU). Nothing is computed for it unless
something listens:

```python
det.add_callback("train.batch_end", lambda e: print(e["batch"], e["losses"]["total"]))
```

Two hooks let you change a batch without subclassing the trainer:

```python
def target_hook(images, targets):            # e.g. add a teacher model's detections
    return targets

def loss_hook(model, images, targets, losses):   # e.g. a distillation term
    losses["distill"] = my_term(model, images)
    losses["total"] = losses["total"] + losses["distill"]
    return losses

det.train(data="coco128", epochs=30, target_hook=target_hook, loss_hook=loss_hook)
```

The loss hook runs inside the autocast region, so AMP covers its terms; extra keys show
up in `train.batch_end`.

`DetectionTorchDataset` also produces the task-variant targets:

```python
DetectionTorchDataset(data, include_masks=True)      # for -seg
DetectionTorchDataset(data, include_keypoints=True)  # for -pose
```

The SDK sets these automatically based on your model, so you rarely pass them yourself.

### Saving and loading

```python
det.save("my-model.pt")
later = LOFOP("my-model.pt")                    # or Detector.load("my-model.pt")
```

`save` writes the weights together with the model config, class names and image size.
For weights-only files (bare `state_dict`s, or checkpoints from before LOFOP 1.3), name
the architecture: `Detector("lofop-s", num_classes=2, checkpoint="old.pt")`.
`Detector` reads `best.pt`, `last.pt`, and bare `state_dict` files, preferring EMA
weights when present because they evaluate higher.

### What the v2 models train with

Two training aids are switched on in every v2 config (`lofop-n/s/m/ex`, `-mb-*`, `-seg`,
`-pos`). Neither costs anything at inference.

**RepConv in the neck.** `DeltaFusionV2` refines each fused map with a 3&times;3
convolution and moves down the bottom-up path with stride-2 3&times;3 convolutions. With
`rep: true` those six layers are `RepConv` blocks: while training, each one adds a
1&times;1 convolution and (where the shapes match) a batch-norm-only identity branch beside
the 3&times;3, giving the gradient several paths of different depth. All three branches are
linear, so `fuse()` merges them into one 3&times;3 convolution that computes the same
function, to float32 rounding:

```python
from lofop.models import RepConv

block = RepConv(64, 64)          # 3x3 + 1x1 + identity while training
block.eval()
block.fuse()                     # one Conv2d(64, 64, 3) with bias
```

`det.fuse()` merges every RepConv along with the batch-norm folding, and every export
merges them on a copy of the model, so an exported `lofop-n` has exactly the operators it
had before RepConv existed; the test suite checks this. The 1&times;1 input projections stay
plain, because a 3&times;3 branch there would add real compute. Training holds about 26k
extra weights for `lofop-n`, which `num_parameters` and `summary()` count until you fuse.
A checkpoint trained before RepConv still loads: its 3&times;3 weights fill the main branch
and the new branches start with zero scale, so the model's outputs are unchanged.

**Task-aligned assignment.** For each ground-truth box, `TaskAlignedAssigner` ranks the
locations inside it by `score ** alpha * iou ** beta` (how sure the location is of the
right class, times how tight its box already is; `alpha` 1, `beta` 6) and makes the top
13 positives. A location claimed by two boxes goes to the one it overlaps most, a box
smaller than a stride gets the location nearest its centre, and ties early in training
go to the locations nearest the centre. Because the ranking uses both scores, the
locations that end up confident are the ones whose boxes are tight.

The published method also trains the class score towards the normalised alignment
(`soft_labels=True`). The v2 configs use hard 0/1 class targets instead
(`soft_labels: false`): LOFOP's head already has an IoU-quality branch that ties the final
score to box quality, and on the fixed benchmark soft targets cost about 0.03 mAP@50:95.
Both are configurable, and the 1.2 assigner remains available:

```yaml
model:
  assigner:
    type: assigner/TaskAlignedAssigner   # or assigner/DynamicTopKAssigner
    top_k: 13
    alpha: 1.0
    beta: 6.0
    soft_labels: false
```

The `-v1` models keep `DynamicTopKAssigner` and the plain neck, so they train as in 1.2.

### Training the NMS-free head

`lofop-n`, `-s`, `-m`, `-ex`, `-mb-n` and `-mb-s` train two head branches at once
(*consistent dual assignment*); the call does not change:

```python
model = LOFOP("lofop-s", num_classes=2)
model.train(data="data.yaml", epochs=300)
model.predict("street.jpg")              # one-to-many branch + NMS, the default
model.model.nms_mode = "one_to_one"
model.predict("street.jpg")              # one-to-one branch, no NMS
```

- The **one-to-many** branch is the head you know: `TaskAlignedAssigner` makes 13 positives
  per box, and its gradients train the backbone and neck.
- The **one-to-one** branch (`OneToOneBranch`) has its own towers. `OneToOneAssigner` gives
  each box exactly one location, ranked by the same `score ** alpha * iou ** beta` metric
  and matched so that no location serves two boxes; its class target is the box's IoU. It
  learns on detached features, so it never pulls on the backbone.

The losses of both are summed into `total`. The one-to-one terms appear beside the usual
ones as `o2o_cls`, `o2o_box`, `o2o_quality` and `o2o_dfl` in `compute_losses()`, in the
`train.batch_end` event and in the loss hook. The branch adds the head's size while
training (`lofop-n` +0.23M, `-s` +0.46M, `-m` +0.76M, `-ex` +1.60M); `num_parameters`
counts it, `det.model.inference_parameters()` lists what inference uses, and the exported
graph has the same size as before.

The one-to-one branch learns from one positive per object, so it lags the one-to-many
branch on a short schedule. On the fixed 30-epoch benchmark below it scores 0.848 mAP@50
and 0.665 mAP@50:95 without NMS, against 0.916 and 0.701 for the one-to-many branch with
NMS (means of 6 seeds; `docs/lofop-detect.md` section 2.7 has every measurement). Both branches are trained
either way, so you can pick at inference:

```python
model = LOFOP("runs/train/best.pt", nms_mode="one_to_one")   # one-to-one branch, no NMS
model.export("model.onnx")                                   # an NMS-free graph
```

Validation during training scores the mode the model decodes with, so `best.pt` is the best
epoch for that mode: set `nms_mode="one_to_one"` before training a model you will deploy
NMS-free.

To change the one-to-one assigner, name one in the config:

```yaml
model:
  one_to_one_assigner:
    type: assigner/OneToOneAssigner
    soft_labels: false        # hard class targets
    candidates: 8             # locations per box the matching considers
```

A checkpoint saved by LOFOP 1.3 or earlier has no one-to-one weights. It still loads,
with a warning, and decodes its one-to-many branch with NMS as it did; fine-tune it to
train the one-to-one branch. The same holds for `lofop-seg` and `lofop-pos` checkpoints
saved by LOFOP 1.3.2 or earlier, before those models had the branch.

**Segmentation and pose** (`lofop-seg`, `lofop-pos` and their `s` / `ex` sizes) train both
branches too. The mask head has a second coefficient tower and the keypoint head a second
keypoint tower (`one_to_one: true` in `mask_head` / `keypoint_head`), supervised on the
one-to-one assignment (losses `o2o_mask`, `o2o_kpt`). `nms_mode="one_to_one"` runs those
towers alone; the default runs the one-to-many ones with NMS.

### v2.1 options: lighter heads, NMS-free segmentation, faster LF-DETR

The Phase 1 core models have opt-in v2.1 variants beside the v2 ones. Pick a v2.1 variant by name, or set
its options in your own config:

| v2.1 name | Based on | What changes | Params (M) | FLOPs (G, 640 px) |
|---|---|---|---|---|
| `lofop-n-v21` | `lofop-n` | batch-norm head towers, light classification tower | 1.71 (v2 1.81) | 7.2 (v2 8.9) |
| `lofop-s-v21` | `lofop-s` | as above | 4.98 (v2 5.18) | 16.4 (v2 19.8) |
| `lofop-seg-v21` | `lofop-seg` | as above, for the mask towers too | 1.80 (v2 1.97) | 8.5 (v2 11.3) |
| `lf-detr-n-v21` | `lf-detr-n` | 150 queries, cross-attention on P4/P5 only | 2.23 (same) | 5.8 (v2 9.3) |
| `lf-detr-n-q150`, `-q100` | `lf-detr-n` | 150 or 100 queries only | 2.23 (same) | 7.6 / 7.0 |

FLOPs here count every operation, attention matrix products included
(`torch.utils.flop_counter`); parameters are what inference uses. The options:

```yaml
model:
  o2o_weight: 1.0             # weight of the one-to-one loss terms (v2: 1.0)
  head:
    norm: bn                  # v2: gn
    light_cls: true           # v2: false
    o2o_grad_scale: 0.1       # v2: 0.0 (one-to-one branch fully detached)
  mask_head:                  # segmentation
    norm: bn
    light: true
    one_to_one: true          # NMS-free masks; needs head.nms_free: true
```

- **`norm: bn`** builds the head towers from `LevelTower`: each convolution is shared by
  P3, P4 and P5, with one batch-norm per level, so each level keeps its own statistics.
  `fuse()` folds each level's batch-norm into its own copy of the convolution. The
  deployed head is then plain convolutions. v2's group-norm cannot be folded, so it stays
  in the exported graph as extra reduction ops, which are slow on edge runtimes such as TFLite and
  awkward to quantize to INT8.
- **`light_cls: true`** makes the classification tower depthwise-separable (3x3
  depthwise, then 1x1) with a 1x1 classifier. The regression tower stays dense. Together
  with `norm: bn` this removes about 45% of the head's compute.
- **`o2o_grad_scale`** lets that fraction of the one-to-one branch's gradient reach the
  backbone and neck; the forward pass is unchanged. **`o2o_weight`** scales its loss terms.
- **NMS-free segmentation** (`lofop-seg` has it too). With an NMS-free head and `mask_head.one_to_one: true`, the
  StencilHead gets a second coefficient tower trained on the one-to-one assignment
  (against the shared prototypes, detached). With `nms_mode="one_to_one"`, `predict` keeps
  the one-to-one branch's top locations and reads their masks with no NMS, the ONNX export
  is a query graph (`nms_free: true`), and `lofop.runtime` builds the masks without PyTorch.
  The default decodes the one-to-many branch and its own coefficients with NMS.
- **`cross_attention_levels: [1, 2]`** (LF-DETR) makes the decoder's cross-attention read
  only the P4/P5 tokens: 2,000 of the 8,400 at 640 px. Query selection still ranks every
  level, so small objects can still seed queries. `num_queries` sets the query count (and
  `max_detections` must not exceed it).

The v2.1 variants are new architectures: train them from scratch or from a v2
checkpoint with matching layers. `lf-detr-n-v21` has exactly the parameters of
`lf-detr-n`, so an `lf-detr-n` checkpoint loads into it directly. Benchmark a v2.1 variant
against its v2 model on your data before adopting it.

Two scripts check the core models before a long run:

```bash
# Does training converge? (an overfit check that fits a CPU; use a GPU for real schedules)
python benchmarks/core_sanity.py --images 16 --epochs 30 --imgsz 320 --device cpu
# Do fuse(), ONNX Runtime, OpenVINO and TFLite agree with PyTorch?
python benchmarks/parity_gate.py --weights runs/core_sanity --images 8
```

`parity_gate.py` compares raw graph outputs and matched detections. It runs OpenVINO at
f32: OpenVINO's CPU plugin otherwise defaults to bfloat16 on CPUs that support it, which
is a precision choice, not an export fault.

### A note on expectations

Training from scratch on a small dataset gives weak results &mdash; that is a property of
training from scratch, not of LOFOP. LOFOP does not yet publish pretrained backbone
weights, so plan for a substantial dataset and a real training budget, or narrow your
class count. Measured on the fixed synthetic benchmark (128px shapes, 30 CPU epochs):
mAP@50 0.94, mAP@50:95 0.69 to 0.71, best F1 0.90 to 0.91. Scores of the v2 models run
higher than in LOFOP 1.3.0 (best F1 sits near confidence 0.8), so raise `conf` above the
0.25 default if false positives matter more than recall.

## 8. Evaluation and benchmarking

```python
metrics = det.evaluate(val_data, batch_size=8)     # a Dataset
metrics = det.evaluate("coco")                     # a hub dataset's val split
metrics = det.evaluate("data.yaml", split="val")   # a data: spec, as for train()

metrics.map50            # mAP at IoU 0.50
metrics.map50_95         # COCO primary metric
metrics.precision
metrics.recall
metrics.f1
metrics.per_class_ap50
metrics.per_class_precision
metrics.per_class_recall
metrics.confusion_matrix
metrics.confusion_classes
```

**Numbers to publish or compare with papers** need the official protocol:

```python
metrics = model.evaluate("coco", protocol="coco")  # any detector, native or adapter
metrics.map50_95, metrics.map50, metrics.map75     # AP, AP50, AP75
metrics.map_small, metrics.map_medium, metrics.map_large   # None without such objects
metrics.evaluator                                  # "pycocotools 2.0.11"
```

`evaluate()` loads images in up to 4 worker processes for 64 images or more, where that is
safe; `workers=0` or another number overrides it. The result is the same either way.

The official protocol counts scores from 0.001 (the default protocol stops at 0.05), at most 100 detections per
image, and boxes in original pixels. pycocotools computes the numbers when it is installed
(`pip install "lofop[coco]"`); without it LOFOP's own evaluator does, by the same rules, and
says so in `metrics.evaluator`. Publish only pycocotools numbers. `benchmarks/coco_eval.py`
measures them, refuses to run without pycocotools, and records versions and settings:

```bash
python benchmarks/coco_eval.py runs/train/best.pt dfine-n -o results/coco.json
```

Evaluation follows the COCO protocol. Crowd regions (`iscrowd`) are ignored as COCO defines
it: they are no missed objects, and a detection inside one of its class is not counted as an
error. Training never uses them as targets.

**Masks.** Segmentation models (`lofop-seg`, `lf-detr-seg`, their sizes, and
`rfdetr-seg-*`) are scored on their masks as well as their boxes, whenever the dataset has
outlines (COCO polygons or run-length masks):

```python
metrics = model.evaluate("coco", protocol="coco")     # a segmentation model
metrics.mask_map50_95, metrics.mask_map50, metrics.mask_map75
metrics.mask_map_small, metrics.mask_map_medium, metrics.mask_map_large
```

They are `None` for a box model or a box-only dataset. With pycocotools installed the COCO
protocol gives exactly the numbers of its `segm` evaluation. Without it, LOFOP's evaluator
fills polygons by pixel centres, which differs from pycocotools by a few pixels along an edge.
The default protocol compares masks at the model's input size (`rfdetr-seg-*`: in the original
image). Every training epoch reports `mask_map50` and `mask_map50_95` too, but the best
checkpoint is still chosen by the boxes' mAP@50:95. Precision, recall, F1 and the confusion
matrix are those of the boxes.

A current limit: keypoint OKS is not implemented, so pose models are scored on their
**boxes only**.

### Benchmarking models

```python
from lofop.utils import benchmark_model, render_table, write_reports

result = benchmark_model(det.model, image_size=640)
print(render_table([result]))          # params, FLOPs, size, CPU/GPU FPS, peak memory
write_reports([result], "benchmarks/results")   # .md, .csv, .json
```

The table renders `-` for anything not actually measured. LOFOP never prints a number it
did not measure, which is why accuracy columns stay empty until you supply a trained
checkpoint.

---

# Part III &mdash; Task variants

## 9. Instance segmentation

```python
det = Detector("lofop-seg", num_classes=80)
det.train(data_format="coco", train_source="instances.json", image_root="images/", epochs=100)

hit = det.predict("photo.jpg")[0]
print(hit.masks.shape)      # (K, H, W) bool tensor at the original image size
```

Masks come from **StencilHead**: a small tower on the finest pyramid level produces a
shared bank of 16 prototype masks, and a per-location coefficient tower predicts how to
combine them. A detection's mask is `sigmoid(coefficients · prototypes)` cropped to its
box, so mask cost grows with the number of detections, not with the number of pyramid
locations.

Training reads polygons from your COCO annotations automatically. If an annotation has
no polygon, its box is used as a coarse mask fallback, so a box-only dataset still
trains without crashing.

```python
import numpy as np
mask = hit.masks[0].numpy()
overlay = image * 0.5 + mask[..., None] * np.array([0, 255, 0]) * 0.5
```

Segmentation models export like any other (chapter 14). The graph adds two outputs,
the per-location mask `coefficients` and the shared `prototypes`, and
`LOFOP("model-seg.onnx")` assembles each kept detection's mask without PyTorch, with the
same bilinear upsampling, box crop and threshold as `predict`. Measured on one model,
PyTorch and the ONNX runtime returned the same 22 detections with no mask pixel
disagreeing.

With `nms_mode="one_to_one"` masks come out without NMS: each object's one-to-one location
carries its own mask coefficients (chapter 7). `lf-detr-seg` puts the same prototype masks on LF-DETR's query
slots (chapter 11).

## 10. Pose estimation

```python
det = Detector("lofop-pos", num_classes=1, num_keypoints=17)
det.train(data_format="coco", train_source="person_keypoints.json",
          image_root="images/", epochs=200)

hit = det.predict("person.jpg")[0]
print(hit.keypoints[0])     # [[x, y, visibility], ...] in original image pixels
```

**VertexHead** regresses, at every pyramid location and for each keypoint, an `(x, y)`
offset from the location centre plus a visibility logit. A detection's skeleton is read
off at its winning location &mdash; no heatmaps and no second-stage crop. A second keypoint
tower is trained on the one-to-one assignment, for `nms_mode="one_to_one"` (chapter 7).

`num_keypoints` defaults to 17 (the COCO person skeleton) and is configurable:

```python
Detector("lofop-pos", num_classes=1, num_keypoints=5)
```

Visibility comes back as a probability in `[0, 1]`:

```python
for x, y, visibility in hit.keypoints[0].tolist():
    if visibility > 0.5:
        draw_point(x, y)
```

Pose models export too: the graph adds a `keypoints` output, `(x, y, visibility)` per
location, and the ONNX runtime returns `Results.keypoints` in original-image pixels,
matching PyTorch to 3e-5 px in the parity test.

**Flipping pose data.** A horizontal flip must also swap left and right keypoints, or a
mirrored left wrist would be taught as a left wrist. LOFOP reads the keypoint names from
the dataset (COCO `categories[].keypoints`, e.g. `left_eye` / `right_eye`) and swaps each
`left` name with its `right` counterpart. Pose datasets without keypoint names, or with a
sided name that has no counterpart, are not flipped. `DetectionTorchDataset(...,
flip_index=[...])` sets the order explicitly. `strong_augment=True` works for
segmentation and pose too: mosaic moves masks and keypoints with their objects.

## 11. NMS-free detection: LF-DETR

A dense head trained one-to-many predicts at every pyramid location, so many locations
fire on one object and a suppression pass is needed to clean up. The LOFOP CNN
detectors avoid it with a second, one-to-one head branch (chapter 3, "Duplicate
removal", and chapter 7). A **set-prediction** model instead
outputs a fixed set of query slots, and training assigns each ground-truth object to
exactly **one** slot (`PivotMatcher`, an exact minimum-cost assignment). The slots learn
to divide the image between them, so at inference the model emits one box per object
and **runs no suppression at all** &mdash; no IoU pass, no score decay, no peak test.
`predict` takes each slot's best class, thresholds and sorts.

LOFOP has two such families. **LF-DETR** is the transformer one and the one to use;
the slate-head `lofop-q-*` variants are lighter and older.

```python
from lofop import LOFOP

model = LOFOP("lf-detr-s", num_classes=80)
model.train(data="data.yaml", epochs=300, imgsz=640, batch=16)

hit = model.predict("crowd.jpg")[0]
print(hit.boxes)                     # already duplicate-free
model.export("lf-detr-s.onnx")       # NMS-free graph; Python and C++ runtimes skip NMS
```

The API is identical to any other variant. Nothing about your calling code changes.

### Inside LF-DETR

LF-DETR is three registered components, so each can be replaced from a config
(chapter 18):

| Part | Registered as | What it does |
|---|---|---|
| backbone | `backbone/LumenNet` | Convolutional stages at strides 4 and 8 (cheap, local detail); transformer stages (`LumenBlock`: depthwise-conv position signal, multi-head self-attention, MLP) where the token count is small &mdash; stride 32 in `n`/`s`, strides 16 and 32 in `ex`. |
| neck | `neck/LumenEncoder` | A transformer encoder over the stride-32 tokens with 2-D sine positions, then top-down and bottom-up convolutional fusion into `[P3, P4, P5]` of one width. Global context is computed once, where it is cheap, and spread to the fine levels. |
| head | `head/LumenHead` | Encoder-side query selection: every pyramid location proposes a box (regressed from an anchor at its cell) and a class score; the best `num_queries` (300) proposals seed the decoder as reference boxes. Each decoder layer (self-attention, cross-attention into the pyramid, feed-forward) refines the previous layer's box in logit space. |
| model | `model/LFDETR` | A `LofopQuery`: same losses, prediction and export contract. |

Training supervises the selected proposals and every decoder layer with focal
classification, L1 and GIoU losses under the one-to-one matching, so the intermediate
layers are useful refiners rather than dead weight. Attention is written out as plain
MatMul and Softmax, with no deformable sampling and no custom operators, so the whole
network exports to every target in chapter 14.

The variants differ only in widths and depths:

| | `lf-detr-n` | `lf-detr-s` | `lf-detr-ex` |
|---|---|---|---|
| backbone widths | 32 / 64 / 128 / 256 | 48 / 96 / 192 / 384 | 64 / 128 / 256 / 512 |
| attention stages | stride 32 | stride 32 | strides 16 and 32 |
| pyramid / decoder width | 96 | 128 | 256 |
| decoder layers | 3 | 4 | 6 |
| queries | 300 | 300 | 300 |
| parameters (80 classes) | 2.22M | 6.16M | 23.86M |

### NMS-free segmentation: `lf-detr-seg`

`lf-detr-seg`, `lf-detr-s-seg` and `lf-detr-ex-seg` (`LofopDETRSegment`) add instance
masks to LF-DETR without giving up the one-box-per-object output:

```python
model = LOFOP("lf-detr-seg", num_classes=80)
model.train(data="coco", epochs=300)        # reads COCO polygons, like chapter 9

hit = model.predict("street.jpg")[0]
hit.masks.shape                             # (K, H, W) bool, original image size
model.export("lf-detr-seg.onnx", nms_free=True)
```

A `StencilHead` builds the shared prototype masks from the finest pyramid level (16 for
`n`/`s`, 32 for `ex`), as in the dense `-seg` models. Instead of a coefficient per
pyramid location, a two-layer MLP on each final decoder query predicts that slot's
coefficients, so a mask belongs to a slot exactly as its box does. Training adds a mask
loss on the slots the set matcher assigned to objects: binary cross-entropy inside the
ground-truth box, normalised by box area (`mask_weight` 2.0).

The exported graph has five outputs, `boxes`, `scores`, `query_index`, `coefficients`
and `prototypes`, and its contract says `task: segment`, `output_format: query`.
`LOFOP("lf-detr-seg.onnx")` assembles the masks without PyTorch; in the parity test,
PyTorch and the runtime disagreed on 7.6e-6 of mask pixels. The C++ SDK reads the boxes
and scores.

### Contrastive denoising

Set-prediction models learn slowly partly because the matcher reassigns objects between
slots early in training, so a slot's target keeps changing. LF-DETR and the `lofop-q-*`
slate heads therefore train with **contrastive denoising** queries:

- Each batch adds groups of noised copies of the ground truth to the decoder input.
  In each group, **positive** copies have their corners moved by less than half the
  box size and learn to return the true box and class. **Negative** copies are moved
  further and learn to predict "no object". A quarter of the copies also get a random
  label.
- These queries need no matching: each knows its object. That gives the decoder a
  stable target from the first step, and the negatives teach it to reject near-misses
  that would otherwise become duplicates.
- An attention mask keeps the matching queries from seeing the noised ones, and the
  groups from seeing each other, so nothing leaks from the ground truth.
- The loss dict gains `dn_cls`, `dn_box` and `dn_giou`, with the same weights as the
  matched losses.

It is on in the shipped configs: 200 denoising queries for LF-DETR's `LumenHead` and
100 for the slate heads. Change it in the head config:

```yaml
head:
  type: head/LumenHead
  denoising_queries: 200        # 0 turns it off
  denoising_box_noise: 1.0      # corner noise, as a fraction of half the box size
  denoising_label_noise: 0.25   # share of copies with a random label
```

It only changes training. `predict`, `export` and both runtimes never build denoising
queries, the exported graph is unchanged, and checkpoints from before this release load
as they are.

### Why you would choose it

- **Post-processing cost stops depending on scene density.** Greedy NMS is quadratic in
  surviving candidates; a crowded frame costs more than an empty one. Threshold-and-sort
  over 300 slots is a fixed cost.
- **No IoU threshold to tune.** There is no `nms_iou` because there is no NMS.
- **Deployment without an NMS step.** The exported graph's contract says
  `output_format: query`; `LOFOP("model.onnx")` and the C++ SDK read it and skip
  suppression automatically.
- **Global context.** Attention relates every region of the image to every other,
  which helps with large objects and with objects defined by their surroundings.

### Why you might not

- **Slower convergence.** Set-prediction models need more epochs than dense heads,
  even with contrastive denoising. Budget for it.
- **Higher CPU latency.** On CPU, `lf-detr-n` measured 130 ms against 57 ms for
  `lofop-n` at 640 px (chapter 5).
- **The slot count caps detections per image.** 300 queries is ample for ordinary
  scenes; raise `num_queries` for dense crowds:
  ```python
  from lofop.core.config import Config
  from lofop.registries import HUB
  cfg = Config.load("lofop/configs/lofop-detect/lf-detr-s.yaml", resolve=False)
  cfg.num_classes = 80
  cfg.model.head.num_queries = 600
  cfg.model.max_detections = 600
  cfg.resolve()
  det = Detector(HUB.build(cfg.model))
  ```
- **`nms_mode` is rejected** with a clear error, because it is meaningless here.
- **No pretrained weights yet.** Like every native LOFOP model, LF-DETR trains from
  scratch today.

### One answer from three runtimes

`tests/test_cross_path_parity.py` exports `lf-detr-n` and runs the same images through
PyTorch (`Detector.predict`), the torch-free runtime and the C++ SDK. All three take
the same slots in the same order (a stable sort, so equal scores keep slot order, and
the first class wins a tie) and agree to 1e-3 px on boxes and 1e-6 on scores. The
measured gap between PyTorch and the runtime was 2.3e-5 px and 8e-8.

### The slate-head variants: `lofop-q-*`

`lofop-q-n`, `lofop-q-s` and `lofop-mbq-n` pair the dense family's backbone and neck
with **SlateHead**: 100 learned query slots that read the pyramid through
cross-attention, with no encoder and no query selection. They are smaller than
LF-DETR and export the same way. If you know your dataset's box distribution,
you can start their slots somewhere sensible:

```python
import torch
priors = torch.tensor([[0.5, 0.5, 0.2, 0.3]] * 100)   # normalised cxcywh
det.model.head.initialise_reference_from(priors)
```

### The claim, tested

LOFOP's test suite trains `lofop-q-n` on two well-separated objects and asserts the
model returns **exactly two boxes with a maximum pairwise IoU below 0.3**. With no
suppression running, a duplicate slot would survive into the output, so this test
fails loudly if the one-to-one matching ever stops working. Another test checks that
LF-DETR's loss falls by more than half within 40 steps on one image, and that its
gradients reach the backbone, neck, proposal heads and every decoder layer.

## 12. Tracking

```python
det = Detector("lofop-n", num_classes=80)

for frame in det.track(frame_paths):
    print(frame.tracker_ids, frame.boxes)
```

`track` is a **generator**, yielding one `Detections` per frame with `tracker_ids`
populated. It accepts any iterable of frames &mdash; a list of paths, a directory listing,
or a generator from your own video reader. LOFOP does not decode video itself, by design:
you keep whatever reader you already use.

```python
import cv2
def frames(path):
    capture = cv2.VideoCapture(path)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        yield Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    capture.release()

for tracked in det.track(frames("video.mp4")):
    ...
```

### How it works

Three layers, each usable alone:

1. **`MotionEstimator`** &mdash; a constant-velocity Kalman filter over
   `[cx, cy, w, h]` and their four velocities. Width and height are estimated
   independently rather than through an aspect-ratio term, so a box that changes shape is
   modelled as two ordinary velocities instead of one ratio whose derivative is
   ill-conditioned for short boxes. Noise scales with the box's geometric mean side.
2. **Association** &mdash; `1 - IoU` cost matrices built on LOFOP's native C++/CUDA IoU
   kernel, matched by LOFOP's own exact assignment solver. This layer needs nothing
   beyond the LOFOP core: no numpy, no scipy.
3. **`LofopTracker`** &mdash; confidence-tiered matching plus track lifecycle.

### Confidence tiers

Detectors emit a long tail of low-confidence boxes. Most are noise, but some are real
objects that briefly became hard to see. LOFOP matches in two tiers per frame:

- **Strong tier** &mdash; confident detections match against every live track. They can
  both continue and open tracks.
- **Weak tier** &mdash; low-confidence detections match only against tracks the strong
  tier left unmatched. They can **sustain** a track through a difficult moment but can
  never **start** one, so the noise tail never manufactures identities.

This is why `score_threshold` defaults to `0.1` in `track`, below `strong_threshold`: the
weak tier needs that tail as input. Raise the detector threshold and you disable the
mechanism.

### Tuning

```python
det.track(
    frames,
    score_threshold=0.1,      # detector threshold; keep below strong_threshold
    strong_threshold=0.5,     # at or above: can open a track
    weak_threshold=0.1,       # above this but below strong: can only continue one
    max_cost=0.8,             # association ceiling as 1 - IoU (0.8 accepts 20% overlap)
    grace_frames=30,          # frames a track survives unmatched before ending
    confirm_after=3,          # matching frames before a track is reported
    class_aware=True,         # forbid associations across classes
)
```

`grace_frames` scales with frame rate; 30 suits about 30 fps. Raise `confirm_after` if
detector flicker is creating spurious tracks; lower it if tracks start too late.

### Track lifecycle

```
Tentative  ->  Active  ->  Dormant  ->  Ended
```

A new track is **Tentative** until confirmed on `confirm_after` frames, which suppresses
one-frame flickers. An unmatched confirmed track becomes **Dormant** and keeps being
predicted forward, so a reappearing object recovers its original id. After
`grace_frames` it **Ends** and is never revived. Only **Active** tracks are returned.

### Using the tracker directly

```python
from lofop.tracking import LofopTracker

tracker = LofopTracker(confirm_after=2, grace_frames=45)
for boxes, scores, labels in my_detections:
    for track in tracker.update(boxes, scores, labels):
        print(track.track_id, track.box, track.phase, track.hits, track.age)

tracker.reset()
```

Or pass a preconfigured one into the SDK:

```python
det.track(frames, tracker=LofopTracker(class_aware=False))
```

### The layers on their own

```python
from lofop.tracking import associate, iou_cost_matrix

pairs, unmatched_tracks, unmatched_detections = associate(
    track_boxes, detection_boxes,
    track_labels=[0, 1], detection_labels=[1, 0],
    max_cost=0.7,
)
```

```python
from lofop.tracking import MotionEstimator

estimator = MotionEstimator(position_noise=0.055, velocity_noise=0.0095)
mean, covariance = estimator.initiate([100.0, 100.0, 40.0, 60.0])   # cx, cy, w, h
mean, covariance = estimator.predict(mean, covariance)
mean, covariance = estimator.correct(mean, covariance, [105.0, 100.0, 40.0, 60.0])
distances = estimator.residual_distance(mean, covariance, candidate_measurements)
```

Raise `measurement_noise` for a jittery detector; raise `velocity_noise` for erratic
motion.

## 13. The supervision bridge

```bash
pip install "lofop[supervision]"
```

```python
hit = det.predict("photo.jpg")[0]
sv_detections = hit.to_supervision()

import supervision as sv
annotated = sv.BoxAnnotator().annotate(scene=image, detections=sv_detections)
```

Boxes, scores, labels, masks and tracker ids all cross over. Coming back:

```python
from lofop.tracking import from_supervision
lofop_detections = from_supervision(sv_detections)
```

LOFOP vendors no supervision code and uses only its documented public API, so the two
projects stay independently licensed and independently versioned.

```python
from lofop.tracking import tracks_to_detections
detections = tracks_to_detections(tracker.update(boxes, scores, labels))
```

---

# Part IV &mdash; Production

## 14. Export and deployment

```python
det.export("model.onnx")                                  # verified ONNX
det.export(format="onnx")                                 # -> runs/export/model.onnx
det.export("model.onnx", dynamic=True)                    # variable input sizes
det.export("model.xml", half=True)                        # OpenVINO IR, FP16 weights
det.export("model.tflite")                                # LiteRT / TFLite
det.export("model.pt2")                                   # torch.export, PyTorch's own format
det.export("model.torchscript")                           # TorchScript (PyTorch 2.15 or older)
```

The signature is `export(path=None, *, format=None, half=None, int8=None, dynamic=None,
config=None, **kwargs)`. The format comes from `format=`, else `config.format`, else the
path suffix, else ONNX. `ExportConfig` holds the same options as a typed dataclass
(`format`, `half`, `int8`, `dynamic`, `image_size`, `opset`, `verify`, `nms_free`,
`extra`);
explicit arguments override its fields. The earlier keywords still work: `fp16=True`
means `half=True`, and `opset`, `verify`, `image_size`, `tolerance` and so on
pass through.

| Format | Suffix | Runs on | `half` | `int8` | `dynamic` | Needs |
|---|---|---|---|---|---|---|
| `onnx` | `.onnx` | ONNX Runtime, anything ONNX | &ndash; | &ndash; | yes | (included) |
| `openvino` | `.xml` + `.bin` | Intel CPU / iGPU / NPU | yes (FP16 weights) | &ndash; | yes | `lofop[openvino]` |
| `litert` (alias `tflite`) | `.tflite` | Android, iOS, ARM NPUs | &ndash; | &ndash; | &ndash; | `lofop[litert]` |
| `torch_export` (alias `pt2`) | `.pt2` | PyTorch; input of ExecuTorch and AOTInductor | &ndash; | &ndash; | &ndash; | (included) |
| `torchscript` | `.torchscript` | LibTorch (C++), PyTorch | &ndash; | &ndash; | &ndash; | PyTorch 2.15 or older |

**From TorchScript to `torch_export`.** PyTorch 2.16 removed `torch.jit.trace`, `save` and `load`,
so it neither writes nor reads TorchScript; `format="torchscript"` raises a `LofopError` there that
names `torch_export` and `onnx`. A `.pt2` file has a fixed input size and a batch of one image:

```python
files = {"lofop.json": ""}
program = torch.export.load("model.pt2", extra_files=files)
contract = json.loads(files["lofop.json"])       # class names, image size, task, output format
boxes, scores = program.module()(images)         # images: 1x3xHxW in [0, 1], as for ONNX
```

An option the format cannot honour raises `LofopError` before any work starts, and the
error lists the formats that can. ONNX FP16/INT8 conversion is not built in yet, and no
built-in format takes `int8`; the option is there for plugin formats.

**NVIDIA GPUs.** Export to ONNX and run the file with ONNX Runtime's GPU build
(`pip install onnxruntime-gpu` in place of `onnxruntime`):
`LOFOP("model.onnx", device="cuda")`. LOFOP offered TensorRT export up to 1.3.2. It was
removed because TensorRT is under NVIDIA's proprietary licence and every format LOFOP
offers is open source; `format="tensorrt"` and `.engine` paths raise a `LofopError` that
says so. An exporter you register under that name still works.

The `openvino` package sends its own anonymous usage telemetry when its tools run; LOFOP
sends none. To switch OpenVINO's off, set `OPENVINO_TELEMETRY_OPTOUT=1` in the
environment (or run `opt_in_out --opt_out` once) before exporting.

OpenVINO's CPU plugin may run an FP32 IR at reduced precision (bf16 or fp16) on CPUs
that support it, which moves box coordinates by a fraction of a pixel. For results that
match the ONNX export to float tolerance, compile with
`core.compile_model(path, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})`.

`nms_free=True` makes the NMS-free requirement explicit: the export goes ahead only for a
model that has a graph without NMS (`lofop-n/s/m/ex` with their seg / pose variants,
`lofop-mb-n/s`, `lf-detr-*`, `lf-detr-*-seg`, `lofop-q-*`, RT-DETR, RF-DETR), and any other
raises `LofopError` naming the models that qualify. Use it in a deployment script that must
never ship an NMS step. `nms_free=False` asserts the opposite. Left out, the graph is whatever
the model decodes. The CNN models carry both head branches (chapter 3), so for them the flag
picks one, whatever their `nms_mode`.

```python
LOFOP("lf-detr-s-seg").export("model.onnx", nms_free=True)   # ok
LOFOP("lofop-s").export("model.onnx")                        # one-to-many branch, for NMS
LOFOP("lofop-s").export("free.onnx", nms_free=True)          # NMS-free graph (one-to-one)
LOFOP("lofop-s-v1").export("model.onnx", nms_free=True)      # LofopError
```

Every model exports: dense detection, segmentation and pose, LF-DETR and the
`lofop-q-*` variants, and the RT-DETR / RF-DETR models of chapter 5. RepConv branches
(chapter 7) are merged on a copy before export, so the file has the inference-time graph
and your model stays trainable.

**Self-describing files.** Every export records its contract next to the weights: ONNX
in the graph's metadata (`lofop.*` entries), OpenVINO in the IR's runtime info,
`.pt2` and TorchScript in an embedded `lofop.json`, LiteRT in a `.lofop.json` file beside the
model. The contract holds the class names, image size, task (`detect` / `segment` /
`pose`), LOFOP version, output layout (`dense` for NMS models, `query` for NMS-free
ones, with `nms_free: true` on a CNN model's one-to-one graph), the NMS settings of a dense
graph (`nms_iou`, `max_detections`), the preprocessing (`letterbox`, or `stretch` with mean/std
for the third-party DETRs) and the names of the graph outputs. So `LOFOP("model.onnx")` returns named
detections &mdash; with masks or keypoints for seg / pose models, with no NMS for
LF-DETR &mdash; and nothing has to be configured by hand.

| Model | Graph outputs |
|---|---|
| detection | `boxes` (B, N, 4) xyxy input pixels, `scores` (B, N, C) |
| segmentation | + `coefficients` (B, N, P), `prototypes` (B, P, S/4, S/4) |
| pose | + `keypoints` (B, N, K, 3) |
| LF-DETR, `lofop-q-*` | `boxes` (B, Q, 4), `scores` (B, Q, C): one row per query slot; LF-DETR adds `query_index` (B, Q) |

#### The EXPORTERS registry

Every format is an `Exporter` registered in `lofop.registries.EXPORTERS`. The SDK and
the CLI (`lofop export --format ...`) look formats up there, so a plugin adds a target
without touching LOFOP:

```python
from lofop.deploy.exporters import Exporter, intermediate_onnx
from lofop.registries import EXPORTERS

@EXPORTERS.register(name="my-npu")
class MyNpuExporter(Exporter):
    format, suffix = "my-npu", ".npu"
    supports_half = True

    def export(self, model, path, config, **metadata):
        with intermediate_onnx(path) as onnx_path:     # scratch file; never touches model.onnx
            EXPORTERS.get("onnx")().export(model, onnx_path, config)
            ...                               # compile onnx_path with your toolchain
        return path

det.export("model.npu", half=True)            # found by its suffix
```

ONNX export is **numerically verified** against the torch model at export time, and
dynamic exports are verified at two resolutions. An export that would silently diverge
fails instead (pass `verify=False` to keep the file without the check). `torch_export` and
TorchScript files are reloaded and verified the same way.

From opset 18 (the default) the ONNX graph comes from PyTorch's `torch.export`-based
exporter: a smaller graph, and no deprecation warning on every export. If that exporter
fails or its graph does not verify, LOFOP falls back to the legacy TorchScript-based
exporter and logs the reason. Opsets below 18 use the legacy exporter, and
`det.export("model.onnx", exporter="legacy")` asks for it explicitly.

LF-DETR needs one refinement. Its query selection is a top-k over proposal scores, and
in an untrained (or weakly trained) model the 300th and 301st proposals can sit within
1e-5 of each other, close enough for float noise to rank them differently in PyTorch
and in ONNX Runtime. So the graph also returns the locations it selected
(`query_index`), and verification checks two things: that the runtime's selection is
one PyTorch could have made (every chosen proposal within 1e-3 logits of PyTorch's own
300th best, no location twice), and that PyTorch, decoding exactly that selection,
reproduces every output to the usual tolerance. The network is verified end to end;
only the order of near-ties is left free.

An LF-DETR graph keeps a fixed number of query
slots, so a dynamic-shape LF-DETR export must only see inputs with at least
`num_queries` pyramid locations (300 needs about 260 px; 640 px has 8,400).

### Torch-free serving

A dense graph gives you `(boxes, scores)`. Finishing the job needs no PyTorch:

```python
from lofop.deploy import postprocess_dense

boxes, scores = session.run(None, {"images": batch})      # onnxruntime
detections = postprocess_dense(
    boxes[0], scores[0],
    score_threshold=0.25,
    nms_iou=0.6,
    max_detections=300,
    soft=False,           # True for Soft-NMS in crowded scenes
    soft_sigma=0.5,
)
```

For an NMS-free graph (LF-DETR, or a CNN model's one-to-one branch) the last step is `select_slots` instead: each slot's
best class, thresholded and sorted, no suppression:

```python
from lofop.deploy.postprocess import select_slots

detections = select_slots(boxes[0], scores[0], score_threshold=0.25, max_detections=300)
```

Both functions import neither torch nor numpy. If the native ops are compiled, this path
uses the C++ (or CUDA) kernels automatically.

### CPU inference optimisation

```python
det.optimize()      # eval mode + channels_last
```

Measured 1.6&times; forward speedup at 640px on CPU, neutral at 128px, outputs identical
to float tolerance.

## 15. The torch-free runtime

Chapter 14 exported a graph. This chapter runs it in production, with **no
PyTorch installed at all**.

`lofop.runtime` is a separate, minimal inference path: it loads an exported
ONNX model, preprocesses images through LOFOP's native C++ kernels, and
post-processes with the same ops the training path uses. It reads the file's contract
and does the right thing for each kind of model:

| The file says | The runtime does |
|---|---|
| `output_format: dense`, task `detect` | letterbox, best class per location, class-aware NMS |
| task `segment` | + assembles each detection's mask from coefficients and prototypes |
| task `pose` | + maps each detection's keypoints back to the image |
| `output_format: query`, `letterbox` (LF-DETR, `lofop-q-*`) | letterbox, best class per slot, threshold, sort &mdash; **no NMS** |
| `output_format: query`, `stretch` (RT-DETR, RF-DETR) | plain resize + mean/std, top-k over (query, class) pairs |

```python
from lofop.runtime import Detector

det = Detector(
    "model.onnx",
    score_threshold=0.25,
    nms_iou=0.6,              # default: the value stored in the file, as for the cap
    max_detections=300,
    class_names=["cat", "dog"],
    soft_nms=False,
)

for hit in det.predict("photo.jpg"):
    print(hit.box, hit.score, hit.label, hit.name)
```

For the same interface as the PyTorch SDK, open the file with `LOFOP` instead. It wraps
this runtime and returns `Results`, with folders, videos, streaming, per-class `conf`,
`save=True` and `track()`:

```python
from lofop import LOFOP

model = LOFOP("model.onnx", device="cuda")      # class names read from the file
for result in model.predict("photos/", stream=True, conf={"dog": 0.6}):
    print(result.names, result.speed)
```

`lofop.runtime.Detector` itself keeps its original, minimal shape: it returns a
**list of individual `Detection` records**, each with `box`, `score`, `label`
and `name`, rather than one `Results` per image (`predict_results()` gives the
`Results` form). The runtime is
built for serving one image at a time, where per-detection records are what
callers want.

```python
@dataclass
class Detection:
    box: list[float]     # xyxy in original image pixels
    score: float
    label: int
    name: str | None     # resolved from class_names when given
```

### Choosing an execution provider

```python
det = Detector("model.onnx", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
```

### Letterboxing

Every LOFOP path -- training, `lofop.Detector.predict`, `lofop.runtime` and the C++
SDK -- preprocesses with **letterbox** resizing, which preserves aspect ratio by padding
rather than stretching, and maps boxes back afterwards:

```python
from lofop.ops.preprocess import letterbox, unletterbox_boxes

tensor, meta = letterbox(pixels, width, height, size=640, pad_value=0.447)
boxes = unletterbox_boxes(boxes, meta)
```

`letterbox` runs on the native C++ kernel when it is built, and otherwise on a NumPy
or pure Python replica of that kernel. All three produce the **same bytes**: the replicas
repeat the kernel's float32 and double arithmetic step for step, and the test suite
compares them byte for byte. `tensor` is a float32 `array.array`;
`numpy.frombuffer(tensor, dtype=numpy.float32)` views it without a copy.

So a model sees exactly the same input tensor in training, in `Detector.predict`, in
`lofop.runtime` and in the C++ SDK. `tests/test_cross_path_parity.py` runs one exported
model through all three inference paths and requires the same detections (measured:
boxes within 3e-5 px, scores within 1e-7).

### Images without Pillow

```python
from lofop.runtime import Image

image = Image(width=640, height=480, channels=3, pixels=raw_bytes)
detections = det.predict(image)
```

### The C++ SDK

The same runtime exists as a C++ library for hosts with no Python at all. It
links the same `lofop/csrc` kernels, so preprocessing and post-processing are
bit-identical to the Python path. Like `lofop.runtime` it is zero-config: it reads the
`lofop.class_names` and `lofop.image_size` the exporter stores (names for every
detection, the input size of a dynamic-shape graph) and `lofop.output_format`, so an
LF-DETR export decodes without NMS automatically; `Options::decoding`
(`Decoding::Auto`, `Nms`, `NmsFree`; `decoding` in the C ABI) overrides that. For
segmentation and pose graphs the C++ SDK returns the boxes only. It checks the
preprocessing, box format and score kind the exporter stores, and refuses at load time,
with a `lofop::Error` naming the reason, a graph it cannot decode, such as the
stretch-preprocessed `cxcywh` RT-DETR / RF-DETR / D-FINE exports, and OCR exports. Serve those with
`lofop.runtime`. See [`docs/cpp-sdk.md`](docs/cpp-sdk.md).

### Which path should you use

| | `lofop.Detector` | `lofop.runtime.Detector` |
|---|---|---|
| Needs PyTorch | yes | **no** |
| Trains | yes | no |
| Input | checkpoints and configs | exported ONNX |
| Batching | yes | one image at a time |
| Returns | `list[Results]` | `list[Detection]` (`predict_results` for `Results`) |
| Preprocessing | letterbox | letterbox (identical) |
| Use for | development, training, evaluation | serving, edge devices |

## 16. Experiment tracking

```python
from lofop.mlops import track

with track("runs/registry", name="baseline-s", tags=["coco", "s"], meta={"lr": 0.01}):
    det.train(train_data=train, val_data=val, epochs=100)
```

Every run is recorded as plain JSON through the event bus: settings, environment
(LOFOP/torch/CUDA versions), per-epoch history, best and final metrics, and checkpoint
paths. No server, no account, no lock-in. A crashed run is recorded with status
`failed` rather than vanishing.

```python
from lofop.mlops import list_runs, load_run, compare_runs

for run in list_runs("runs/registry"):                # newest first
    print(run["run_id"], run["status"], run["best_map50"])

record, history = load_run("runs/registry", run_id)
print(compare_runs("runs/registry", [run_a, run_b]))  # markdown table
```

These query functions are torch-free, so you can inspect runs from anywhere.

```bash
lofop runs list --root runs/registry
lofop runs show <run_id> --root runs/registry
lofop runs compare <id_a> <id_b> --root runs/registry
```

## 17. The ops layer

LOFOP's performance-critical primitives have three tiers, selected fastest-first:

```
cuda    ->  NVIDIA GPU        (optional, needs nvcc)
native  ->  C++, any CPU      (optional, needs a compiler)
python  ->  always available  (no build required)
```

```python
from lofop.ops import backend, build_native
print(backend())              # 'cuda' | 'native' | 'python'

build_native()                # build the C++ tier
build_native(cuda=True)       # build the CUDA tier (needs nvcc)
```

Every tier produces **identical results**; the test suite asserts it. If a tier is
missing or a CUDA call fails, LOFOP falls back silently and correctly.

```python
from lofop.ops import iou_matrix, nms, batched_nms, class_offset_boxes, soft_nms, decode_dense

iou_matrix(boxes_a, boxes_b)
nms(boxes, scores, iou_threshold=0.5, max_keep=300)
batched_nms(boxes, scores, class_ids, iou_threshold=0.5)
shifted = class_offset_boxes(boxes, class_ids)   # class-aware input for soft_nms
keep, decayed = soft_nms(boxes, scores, sigma=0.5, method="gaussian")
indices, labels, best = decode_dense(class_scores, score_threshold=0.25)
```

`batched_nms` makes the class-blind kernel class-aware by moving each class into its
own band of coordinates. The bands are sized to the boxes themselves
(`stride = max - min + 1`, numbered by the class's rank among the classes present), so
shifted values stay small enough for the float32 kernels to resolve to well under a
pixel whatever the class id. `class_offset_boxes` exposes that shift, for example to
make `soft_nms` class-aware. The torch detector and the C++ SDK apply the identical
shift.

Measured speedups, C++ versus pure Python: NMS 38&ndash;145&times;, Soft-NMS 23&ndash;80&times;,
IoU 22&ndash;25&times;, dense decode 35&ndash;48&times; on the zero-copy numpy path.

One honest caveat on `decode_dense`: for nested Python lists, copying into C memory costs
more than the Python loop saves, so the native kernel is auto-selected only for
contiguous float32 numpy arrays or CPU tensors &mdash; which is the deployment case that
matters.

### The assignment solver

```python
from lofop.ops.assignment import optimal_assignment, greedy_assignment

optimal_assignment([[4, 1, 3], [2, 0, 5], [3, 2, 2]])   # [1, 0, 2], total cost 5
greedy_assignment(cost, max_cost=0.8)                    # cheaper, can be worse
```

`optimal_assignment` solves the assignment problem exactly by shortest augmenting paths
over dual potentials, in pure Python with no scipy. It is verified against brute force
across randomised matrices. Rows and columns may differ in count; unassigned rows return
`-1`.

---

# Part V &mdash; Extending LOFOP

## 18. Configs and registries

LOFOP is config-driven. Anything executable is a registered component; YAML holds only
data.

```python
from lofop import Config, HUB
import lofop.models

cfg = Config.load("lofop/configs/lofop-detect/s.yaml", resolve=False)
cfg.num_classes = 12
cfg.resolve()
model = HUB.build(cfg.model)
```

Configs support inheritance and interpolation:

```yaml
extends: [base.yaml]
num_classes: 12

model:
  head:
    num_classes: ${num_classes}     # interpolated at resolve()
    width: 96
```

Cross-group references are explicitly qualified, so a plain dict that happens to have a
`type` key is never instantiated by surprise:

```yaml
backbone: {type: backbone/RidgeNet, widths: [48, 96, 192, 384]}
neck:     {type: neck/DeltaFusion, width: 96}
head:     {type: head/ApexHead, num_classes: 12}
```

The standard component groups: `model`, `backbone`, `neck`, `head`, `loss`, `metric`,
`optimizer`, `scheduler`, `dataset`, `transform`, `hook`, `exporter`, and `assigner` (the
dense heads' label assigners: `assigner/TaskAlignedAssigner`,
`assigner/DynamicTopKAssigner`, or your own class with the same `assign()` method).

The built-in models are registrations like any other:

| Group | Registered |
|---|---|
| backbone | `RidgeNet`, `RidgeNetV2`, `SwiftNet`, `SwiftNetV2`, `LumenNet` |
| neck | `DeltaFusion`, `DeltaFusionV2`, `LumenEncoder` |
| head | `ApexHead`, `StencilHead`, `VertexHead`, `SlateHead`, `LumenHead` |
| model | `LofopDetect`, `LofopSegment`, `LofopPose`, `LofopQuery`, `LFDETR` |

So a hybrid is a few lines of YAML &mdash; for example LF-DETR's encoder and decoder on
the dense family's backbone:

```yaml
extends: [lf-detr-base.yaml]
model:
  backbone: {type: backbone/RidgeNetV2, widths: [48, 96, 192, 384], depths: [1, 2, 4, 2]}
  neck: {in_channels: [96, 192, 384], width: 128}
  head: {width: 128}
```

```python
cfg.freeze()        # make a config read-only
cfg.to_dict()
```

## 19. Writing your own components

Register a component and it is immediately usable from YAML. No framework changes.

```python
from torch import nn
from lofop.registries import BACKBONES

@BACKBONES.register()
class MyNet(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256)):
        super().__init__()
        ...

    def forward(self, x):
        return [c3, c4, c5]       # the backbone contract: three levels
```

```yaml
backbone:
  type: backbone/MyNet
  widths: [32, 64, 128, 256]
```

The contracts your component must honour:

| Group | Contract |
|---|---|
| backbone | `forward(images) -> [C3, C4, C5]` at strides 8/16/32 |
| neck | `forward([C3, C4, C5]) -> [P3, P4, P5]`, all at one width |
| head | `forward([P3, P4, P5]) -> ` whatever your model consumes |
| model | `compute_losses(images, targets) -> dict` with `"total"`; `predict(images) -> list[dict]` |

A custom head, using the same pattern the built-in ones use:

```python
from lofop.registries import HEADS

@HEADS.register()
class MyHead(nn.Module):
    def __init__(self, num_classes, width=96):
        super().__init__()
        self.num_classes = num_classes
        ...
```

This is exactly how the task variants and LF-DETR were added: `SlateHead`,
`StencilHead`, `VertexHead`, `SwiftNet`, `LumenNet`, `LumenEncoder` and `LumenHead` are
registrations plus YAML, with no changes to the core engine.

## 20. Events and hooks

The `Trainer` emits events; subscribers attach without touching it.

| Topic | Fired when | Payload |
|---|---|---|
| `train.start` | training begins | `epochs`, `device` |
| `train.epoch_end` | each epoch ends | `epoch`, `loss`, `metrics` |
| `eval.end` | evaluation completes | `metrics` |
| `checkpoint.saved` | a checkpoint is written | `epoch`, `path` |
| `train.end` | training finishes | `metrics` |

```python
from lofop import EVENTS

def on_epoch(epoch, loss, metrics, **kwargs):
    print(f"epoch {epoch}: loss {loss:.4f} mAP50 {metrics.get('map50', 0):.4f}")

EVENTS.subscribe("train.epoch_end", on_epoch)
```

```python
from lofop.training import attach_tensorboard
attach_tensorboard("runs/tb")        # needs lofop[tensorboard]
```

This is how `lofop.mlops` works, and how you should build anything similar: no trainer
subclassing, no monkey-patching.

### Per-model callbacks

Each model has its own event bus, so callbacks on one model never fire for another.
`add_callback(event, fn)` subscribes to it. Everything a model emits is then forwarded
to the framework bus `lofop.EVENTS`, so framework-wide subscribers (run tracking,
`attach_tensorboard`) still see every model. Training emits the topics above, and
prediction adds three of its own:

| Topic | Fired when | Payload |
|---|---|---|
| `predict.start` | a `predict` call starts consuming its source | `model` |
| `predict.result` | each image's result is ready | `result`, `index` |
| `predict.end` | the source is exhausted | `count` |

```python
model = LOFOP("s", num_classes=2)
model.add_callback("train.epoch_end", lambda event: print(event["epoch"], event["loss"]))
model.add_callback("predict.result", lambda event: alerts.check(event["result"]))
```

Handlers receive an `Event`; index it for the payload (`event["result"]`). To have a
training run use another bus instead, pass `events=my_bus` to `train()`.

---

# Part VI &mdash; Reference

## 21. The CLI

Everything in this book has a command-line equivalent.

```
lofop {version, dataset, train, benchmark, predict, evaluate, runs, doctor, export}
```

```bash
lofop version
lofop doctor                       # environment + active ops backend

lofop dataset convert  --from coco --source instances.json --to yolo --target out/
lofop dataset validate --format yolo --source out/           # exit 1 on errors
lofop dataset stats    --format coco --source instances.json -o stats.md
lofop dataset show     --format coco --source instances.json -o vis/ --limit 10
lofop dataset list                                           # the hub's datasets
lofop dataset download --name coco --splits val --root /data/datasets

lofop train    --config configs/train/example.yaml
lofop train    --config configs/train/example.yaml --resume

lofop predict  --model lofop-n --checkpoint best.pt --source image.png
lofop predict  --model lofop-s --source images/ clip.mp4 --conf 0.4 --classes person car \
               --save --save-dir runs/predict --json
lofop predict  --model model.onnx --source rtsp://cam/stream --vid-stride 3 --show
lofop predict  --model best.pt --source 0 --show            # webcam 0; q or Esc quits
lofop evaluate --config lofop-n --checkpoint best.pt --format coco --source val.json
lofop evaluate --model best.pt --data coco                                # hub val split

lofop benchmark --config lofop/configs/lofop-detect/n.yaml --results-dir results/
lofop export    --config lofop/configs/lofop-detect/n.yaml --checkpoint best.pt -o model.onnx
lofop export    --config lofop/configs/lofop-detect/lf-detr-s.yaml --checkpoint best.pt \
                --format openvino -o model.xml

lofop runs list --root runs/registry
```

`lofop predict` takes anything `LOFOP()` opens as `--model` (a variant name, a config
YAML, a `.pt` checkpoint or an exported `.onnx`) and anything `predict()` reads as
`--source`: images, folders, videos, a webcam index or an RTSP/HTTP stream, several at
once. Results print as they arrive, so a camera or stream runs until `q`/`Esc` (with
`--show`) or Ctrl+C. The other options map one-to-one onto `predict()`: `--conf`,
`--classes` (names or indices), `--vid-stride`, `--save`, `--save-dir` and `--show`. Add
`--json` for one JSON document, or `-o file.json` to write it. `--checkpoint` and
`--num-classes` apply to PyTorch models only. With an `.onnx` model they are refused, and
the command runs without PyTorch installed.

`lofop dataset download` takes `--name`, `--splits` (default `train val`), `--root`,
`--mirror`, `--keep-archives`, `--retries` and `--force`. Run it again after an
interruption and it continues where it stopped. `lofop train` reads hub names in a
config's `data:` (`data: coco128` or `data: {dataset: coco}`), and `lofop evaluate
--data` takes a hub name or a data YAML, with `--split` (default `val`).

The dataset commands need no PyTorch, so they run on an edge box or in CI.

## 22. Cookbook

**Detect on a folder of images**

```python
from pathlib import Path
paths = sorted(Path("images").glob("*.jpg"))
for path, hit in zip(paths, det.predict(paths)):
    print(path.name, len(hit))
```

**Filter to one class above a confidence**

```python
person = det.class_names.index("person")
keep = [(b, s) for b, s, label in zip(hit.boxes, hit.scores, hit.labels)
        if label == person and s > 0.5]
```

**Count unique objects in a video**

```python
seen = set()
for frame in det.track(frames):
    seen.update(frame.tracker_ids)
print(f"{len(seen)} distinct objects")
```

**Fine-tune from an existing checkpoint**

```python
det = Detector("lofop-s", num_classes=3, checkpoint="runs/train/best.pt")
det.train(train_data=new_data, epochs=50, lr=0.002)      # lower LR for fine-tuning
```

The variant and class count must match the checkpoint.

**Track a specific class only**

```python
for frame in det.track(frames):
    cars = [(i, b) for i, b, label in
            zip(frame.tracker_ids, frame.boxes, frame.labels) if label == car_id]
```

**Compare two training runs**

```python
from lofop.mlops import track, list_runs, compare_runs

for lr in (0.01, 0.005):
    with track("runs/registry", name=f"lr-{lr}", meta={"lr": lr}):
        Detector("lofop-s", num_classes=2).train(train_data=train, val_data=val, lr=lr, epochs=50)

ids = [r["run_id"] for r in list_runs("runs/registry")[:2]]
print(compare_runs("runs/registry", ids))
```

**Run entirely without PyTorch at serving time**

```python
from lofop.deploy import postprocess_dense
boxes, scores = onnx_session.run(None, {"images": batch})
detections = postprocess_dense(boxes[0], scores[0], score_threshold=0.3)
```

**Build the native ops in a Dockerfile**

```dockerfile
RUN pip install lofop && \
    python -c "from lofop.ops import build_native; build_native()"
```

## 23. Troubleshooting

**`DependencyError: ... pip install "lofop[openvino]"`** (or `litert`)
Working as designed: edge toolchains are opt-in. Install the named extra.

**`Unknown model 'lofop-x'`**
The error lists every valid variant. See chapter 5.

**`'rfdetr-xl' is an rfdetr[plus] model ... rather than Apache-2.0`**
The licence guardrail (chapter 5). Use one of the Apache-2.0 RF-DETR sizes it lists.

**`nms_mode does not apply to the NMS-free query variants`**
LF-DETR and the query variants never suppress. Drop the argument, or use a dense
variant.

**`ONNX outputs diverge from torch outputs`**
Verification caught a graph that does not reproduce the model. The error gives the
largest difference; `export(..., verify=False)` keeps the file without the check.

**`class_names length must match num_classes`**
Exactly what it says; the error reports both numbers.

**Training is slow.** Check `workers` (default 2 &mdash; raise it), whether `amp=True`,
and how large your validation set is, since it is evaluated every epoch. Variant `ex` is
roughly 7&times; the cost of `n`.

**Predictions are duplicated.** Lower `nms_iou` or try `nms_mode="soft"`. With `nms_mode="one_to_one"` (`det.model.nms_free` is `True`) the
one-to-one branch has not yet learned to fire once per object: train longer, raise `conf`,
or go back to NMS (`nms_mode="greedy"`, chapter 3). LF-DETR does not duplicate by construction.

**`nms_mode 'one_to_one' needs an NMS-free head`**
The model was built without the one-to-one branch: a `-v1` model, or a config without
`head.nms_free: true`. Use `"greedy"`, `"soft"` or `"free"`,
or retrain from the current config.

**Everything is detected as one class.** A single-class model detects one class. Train
with the class count you actually need.

**mAP is near zero from scratch.** Expected on small datasets without pretrained weights.
Use more data, fewer classes, more epochs, and `strong_augment=True`.

**`backend()` says `python`.** The native library is not built, or it was built by a LOFOP
version with other C++ sources and is ignored (the log says so). Run
`build_native()`. Results stay correct either way &mdash; only speed changes.

## 24. API reference

### lofop

`Config`, `HUB`, `EVENTS`, `PLUGINS`, `LofopError`, `get_logger`, `configure_logging`,
and, loaded on first use, `LOFOP`, `Results`, `list_models` (all torch-free) and
`Detector`.

### lofop.api

```python
LOFOP(model, **kwargs) -> Detector | OnnxModel     # both are LOFOP instances
OnnxModel(model, *, score_threshold=0.25, nms_iou=None, max_detections=None,
          class_names=None, image_size=None, device=None, providers=None,
          nms_mode=None, **runtime_kwargs)
.predict / .track / .add_callback / .names / .summary()   # as on Detector
```

### lofop.zoo

```python
list_models() -> {"lofop": [...], "lf-detr": [...], "lofop-v1": [...],
                  "rtdetr": [...], "rfdetr": [...]}
native_variant(name) -> config stem | None     # "lf-detr-n", "n-seg", ...
adapter_spec(name) -> AdapterSpec               # raises ModelError for excluded models
NATIVE_MODELS, ADAPTER_MODELS, EXCLUDED_MODELS
```

Torch-free: name checks and the licence guardrail run before any model library loads.

### lofop.models.adapters

```python
RTDETRModel(model, *, weights=None, score_threshold=0.25, max_detections=300,
            class_names=None, device=None, hf_model=None, processor=None)
RFDETRModel(model, *, ..., rf_model=None, **model_kwargs)
.predict / .track / .export / .names / .summary()    # train / evaluate raise LofopError
```

### lofop.sdk

```python
Detector(model="lofop-s", *, num_classes=None, checkpoint=None, class_names=None,
         image_size=None, device=None, num_keypoints=None, nms_mode=None)
Detector.load(path, **kwargs) -> Detector

.predict(source, *, conf=None, score_threshold=None, stream=False, save=False,
         save_dir="runs/predict", show=False, classes=None, vid_stride=1,
         show_labels=True, show_conf=True, text_prompts=None)
         -> list[Results] | Iterator[Results]
.add_callback(event, fn) -> fn
.names -> dict[int, str]
.summary(input_size=None, depth=2, *, show_trainable=False, ascii=None) -> str
.name -> str        # "lofop-n", or the checkpoint / config file's stem
.task -> str        # "detect" | "segment" | "pose"
.fused -> bool      # nothing left for fuse() to fold
.preview_batch(data_format="coco", source=None, image_root="", batch_size=4,
               strong_augment=True, output_path="runs/preview/batch_preview.png",
               *, data=None, split="train") -> Path
.track(source, *, conf=None, score_threshold=0.1, strong_threshold=0.5,
       weak_threshold=0.1, max_cost=0.8, grace_frames=30, confirm_after=3,
       class_aware=True, tracker=None, show=False, classes=None, vid_stride=1)
       -> Iterator[Results]
.to(device) / .cuda(index=None) / .cpu() / .half() / .float() / .eval() -> Detector
.compile(**torch_compile_kwargs) -> Detector      # .compiled says whether it ran
.train(config: TrainConfig | None = None, /, **kwargs)   # TrainConfig fields or aliases
.evaluate(val_data, *, batch_size=8, split="val", data=None, conf=None, verbose=True,
          protocol="lofop", workers=None) -> DetectionMetrics       # protocol="coco": section 8
.export(path=None, *, format=None, half=None, int8=None, dynamic=None,
        config: ExportConfig | None = None, **kwargs) -> Path
.save(path) -> Path
.fuse() -> Detector

TrainConfig(data=None, epochs=100, batch_size=16, image_size=None, lr=0.01, ...,
            extra={})                 # aliases: imgsz, batch, project
ExportConfig(format="onnx", half=False, int8=False, dynamic=False, image_size=None,
             opset=18, verify=True, nms_free=None, extra={})
.optimize() -> Detector
.num_parameters -> int
```

### lofop.data

`Dataset`, `Sample`, `BoxAnnotation`, `Category`, `load_dataset`, `save_dataset`,
`convert_dataset`, `get_adapter`, `FORMATS`, `DatasetAdapter`, `validate_dataset`,
`ValidationReport`, `Issue`, `Severity`, `compute_stats`, `DatasetStats`, `draw_boxes`,
`draw_masks`, `draw_keypoints`, `tile_images`, `render_sample`, `visualize_dataset`;
the dataset hub: `DATASETS`, `DatasetSpec`, `PreparedDataset`, `download_dataset`,
`resolve_dataset`, `expand_data`, `extract_archive` (and in `lofop.data.hub`:
`DatasetRegistry`, `DatasetFile`, `SplitFiles`, `download_file`, `prepared_dataset`,
`dataset_root`, `DEFAULT_ROOT`)

```python
download_dataset(name, root=None, splits=("train", "val"), *, mirror=None,
                 keep_archives=False, retries=5, force=False) -> PreparedDataset
resolve_dataset(name, root=None, splits=("train", "val"), *, download=None)
    -> PreparedDataset                     # downloads only auto_download sets unless asked
PreparedDataset.load(split="train") -> Dataset
PreparedDataset.data_spec() -> dict        # the data: mapping train() reads
```

### lofop.models

`RidgeNet`, `RidgeNetV2`, `SwiftNet`, `SwiftNetV2`, `InvertedResidual`, `DeltaFusion`,
`DeltaFusionV2`, `ApexHead`, `StencilHead`, `VertexHead`, `SlateHead`, `LofopDetect`,
`LofopSegment`, `LofopPose`, `LofopQuery`, `DynamicTopKAssigner`, `TaskAlignedAssigner`,
`PivotMatcher`, `RepConv`, `reparameterize`, `fuse_modules`, `fuse_conv_bn`,
`sigmoid_focal_loss`, `quality_focal_loss`, `giou_loss`, `ciou_loss`, `dfl_loss`, `pairwise_iou`; LF-DETR:
`LumenNet`, `LumenEncoder`, `LumenHead`, `LFDETR`, `LofopDETRSegment` (and in
`lofop.models.lf_detr`: `LumenBlock`, `Attention`, `DecoderOutputs`, `sine_position_2d`,
`box_sine_embedding`); contrastive denoising in `lofop.models.denoising`:
`ContrastiveDenoising`, `DenoisingQueries`

### lofop.training

`Trainer`, `DetectionTorchDataset`, `detection_collate`, `image_to_tensor`,
`tensor_to_image`, `ModelEMA`,
`CheckpointManager`, `DetectionMetrics`, `evaluate_detections`, `build_scheduler`,
`warmup_cosine_lr`, `TensorBoardHook`, `attach_tensorboard`

### lofop.tracking

`MotionEstimator`, `LofopTracker`, `Tracklet`, `TrackPhase`, `track_detections`,
`associate`, `iou_cost_matrix`, `match`, `to_centre_size`, `to_corners`,
`to_supervision`, `from_supervision`, `tracks_to_detections`

### lofop.ops

`iou_matrix`, `nms`, `batched_nms`, `class_offset_boxes`, `soft_nms`, `decode_dense`,
`backend`,
`build_native`, `find_library`, `load_native`, `load_native_cuda`,
`assignment.optimal_assignment`, `assignment.greedy_assignment`

### lofop.utils

`count_flops`, `module_device`, `summarize_model`, `ModelSummary`, `LayerRow`,
`benchmark_model`, `ModelReport`, `render_table`, `render_csv`, `render_json`,
`write_reports`

```python
summarize_model(model, input_size=640, *, depth=2, forward=None, device=None,
                name=None, task=None, fused=None) -> ModelSummary
ModelSummary.render(*, ascii=False, show_trainable=False) -> str
```

The table renderer itself is torch-free: `lofop.core.table.render_summary_table`,
`format_bytes`, `stream_supports_unicode`.

### lofop.deploy

`Results` (alias `Detections`), `postprocess_dense`, `ExportConfig`, `Exporter`,
`get_exporter`, `export_onnx`, `DenseExportWrapper`; `lofop.registries.EXPORTERS` holds the export formats
(`OnnxExporter`, `OpenVinoExporter`, `LiteRTExporter`,
`TorchExportExporter`, `TorchScriptExporter`; `prepare_export` resolves format and options).
`lofop.deploy.onnx_export`: `ExportModule`, `DenseExportWrapper`, `QueryExportWrapper`,
`as_export_module`, `verify_onnx`. `lofop.deploy.postprocess`: `select_dense`,
`select_slots`, `slot_order`, `postprocess_query`, `assemble_masks`,
`unletterbox_keypoints`.

### lofop.runtime

`Detector`, `Detection`, `Image` &mdash; the torch-free ONNX serving path.
`lofop.runtime.sources.iter_sources` expands predict sources (folders, globs, videos,
streams, batches) lazily.
Preprocessing helpers live in `lofop.ops.preprocess`: `letterbox`, `letterbox_geometry`,
`unletterbox_boxes`, `nonempty_boxes`, `LetterboxMeta`, `DEFAULT_PAD_VALUE`. The torch
equivalents for training code are `lofop.training.torch_data.letterbox_image` and
`letterbox_tensor`.

### lofop.mlops

`track`, `RunTracker`, `RunRecord`, `list_runs`, `load_run`, `compare_runs`

### Exceptions

All inherit from `LofopError` and carry a `context` dict: `ModelError`, `DataError`,
`ConfigError`, `RegistryError`, `BuildError`, and `DependencyError` (a missing extra;
also an `ImportError`).

```python
from lofop import LofopError
try:
    det = Detector("nonexistent")
except LofopError as error:
    print(error)            # message
    print(error.context)    # structured detail, e.g. the list of valid variants
```

---

## What is not done yet

Stated plainly, so you can plan around it:

- **No published pretrained LOFOP or LF-DETR checkpoints.** Every native model trains
  from scratch today. This is LOFOP's largest gap and its top roadmap item. (The adapters
  come pretrained from their own releases.) The same holds for `lofop-ocr-n|s`.
- **Box-only evaluation.** No mask mAP, no keypoint OKS.
- **Export gaps.** ONNX FP16/INT8 conversion is not built in. The LiteRT
  exporter is tested against a stand-in in CI, not on device. RT-DETR, D-FINE,
  docTR and TrOCR paths are verified on randomly initialised models only (the test
  machine cannot download the pretrained weights).
- **OCR gaps.** `rapidocr` / `ppocr-*` and docTR models predict, evaluate and export but
  do not train in LOFOP (their training needs PaddlePaddle or docTR's own scripts);
  TrOCR trains but does not export (autoregressive decoding). The C++ SDK does not run
  OCR exports; serve them with `lofop.runtime` / `LOFOP("<name>.onnx")`.
- **The C++ SDK reads boxes only** from segmentation (including `lf-detr-seg`) and
  pose graphs, and refuses the
  stretch-preprocessed RT-DETR / RF-DETR / D-FINE exports at load time with a clear error. It
  does decode LF-DETR.
- **Dataset hub downloads are tested against a local server**, not the real hosts:
  CI checks resume, retries, extraction and conversion, but the COCO, VOC and
  Objects365 URLs have not been fetched from CI. `mirror=` points at another host if
  one moves.
- **Pose flip needs keypoint names** (or an explicit `flip_index`); unnamed keypoints are
  not flipped.
- **CUDA ops tier and the DDP training path** are implemented and guarded but have not
  been exercised on real GPU hardware.

---

*LOFOP is developed by DURGAMANI SASIKUMAR and Nishanandhini A. (Assistant Professor).
Apache-2.0. Source, issues and the changelog:
[github.com/tedo001/LOFOP](https://github.com/tedo001/LOFOP).*
