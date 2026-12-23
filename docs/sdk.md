# Python SDK Reference

`lofop.LOFOP` is the entry point: `LOFOP(model)` opens a variant name, config, `.pt`
checkpoint or exported `.onnx` file and returns a model with one inference interface. For
everything but `.onnx` that model is a `lofop.sdk.Detector`, the high-level PyTorch API:
one class that builds, trains, evaluates, runs, and exports a detector. `LOFOP("x.onnx")`
returns an `OnnxModel` that runs on the torch-free runtime with the same `predict()` /
`track()` and the same `Results`. It wraps the lower layers without hiding them — `Detector.model` is the
underlying torch module, and every lower-level API (registries, `Config`, `Trainer`, deploy
functions) stays public for users who need more control.

Included in the default install: `pip install lofop`.

```python
from lofop import LOFOP, Detector
```

## Quick start

```python
model = LOFOP("lofop-s", num_classes=2)
model.train(data="data.yaml", epochs=100, imgsz=640)     # data: section of a train config
for result in model.predict("photos/", stream=True, conf={"cat": 0.5}):
    print(result.names, result.scores, result.speed)
model.export(format="onnx")                              # -> runs/export/model.onnx

served = LOFOP("runs/export/model.onnx")                 # torch-free, same interface
```

The explicit, earlier form works unchanged:

```python
det = Detector("lofop-s", num_classes=2, class_names=["cat", "dog"])

det.train(data_format="coco", train_source="train.json",
          val_source="val.json", image_root="images/", epochs=100)

for hit in det.predict(["a.jpg", "b.jpg"]):
    for box, score, label in zip(hit.boxes, hit.scores, hit.labels):
        print(det.class_names[label], f"{score:.2f}", box)

det.export("model.onnx")
```

## Constructing a Detector

```python
Detector(
    model="lofop-s",   # what to build (see below)
    num_classes=80,           # head classes (ignored for prebuilt modules)
    checkpoint=None,          # optional weights: best.pt / last.pt / state_dict
    class_names=None,         # optional label names, len == num_classes
    image_size=640,           # inference resolution
    device=None,              # "cpu" / "cuda"; auto-selects CUDA when available
    pretrained=False,         # True: published hub weights (native models: none yet)
)
```

`model` accepts, in order of convenience:

| Form | Example | Use when |
|---|---|---|
| Variant name | `"lofop-ex"` or just `"ex"` | you want a standard size |
| Hub weights | `"lofop-n.pt"`, `"lofop-n.onnx"` | you want published pretrained weights (none are uploaded yet) |
| Config YAML path | `"my_model.yaml"` | you keep custom model configs |
| Config / dict | `Detector({"model": {...}})` | programmatic model specs |
| Built module | `Detector(my_lofop_detect)` | you assembled the model yourself |

### Model family

| Variant | Parameters | Intended use |
|---|---|---|
| `lofop-mb-n` | 0.9M | NPUs and microcontroller-class edge devices |
| `lofop-mb-s` | 3.5M | mobile and edge |
| `lofop-n` | 1.8M | fast CPU inference, embedded |
| `lofop-s` | 5.1M | general-purpose default |
| `lofop-m` | 11.0M | balanced GPU deployments |
| `lofop-ex` | 21.7M | higher-accuracy GPU deployments |

Each family shares one architecture (RidgeNetV2 for `n`/`s`/`m`/`ex`, SwiftNetV2 for `mb-*`);
only widths/depths differ. The LOFOP 1.2 models are kept as `*-v1` (for example
`Detector("n-v1")`). `det.fuse()` folds BatchNorm into convolutions and merges RepConv branches for deployment. Checkpoints load with
`Detector("lofop-ex", checkpoint="best.pt")` — EMA weights are picked automatically when present.

## Inference: `predict()`

```python
results = det.predict("photo.jpg")                       # one image
results = det.predict([img1, img2])                      # batch
results = det.predict(frame_tensor, conf=0.5)            # per-call threshold
results = det.predict("street.jpg", conf={"person": 0.5, "car": 0.3})  # per class
for result in det.predict("clip.mp4", stream=True):      # generator, one frame at a time
    ...
```

- **Inputs**: file paths (`str`/`Path`), folders, glob patterns, videos and stream URLs
  (OpenCV), PIL images, HWC arrays (8-bit, 16-bit, or floats in `[0, 1]`), float CHW / NxCHW tensors in `[0, 1]`, or any
  list or iterator of these.
- **Output**: one `Results` per image (formerly `Detections`, still an alias) with
  parallel lists `boxes` (xyxy floats), `scores` (descending), `labels` (class indices),
  plus `names`, `orig_shape`, `speed` (`preprocess_ms`/`inference_ms`/`postprocess_ms`),
  and `to_dict()`, `to_json()`, `to_supervision()`, `plot()` and `save(path)`.
  `stream=True` returns a generator instead of a list.
- **Coordinates come back in the ORIGINAL image space** (letterboxed internally to
  `image_size` exactly as in training and in `lofop.runtime` / the C++ SDK, mapped back,
  clamped to the image bounds; detections lying wholly in the padding are dropped) — no
  manual rescaling.
- `conf=` (or the earlier `score_threshold=`) overrides the model's confidence cut for that
  call only; a mapping sets per-class thresholds by class name or index. The default is
  0.25 and a score equal to the threshold is kept (`>=`), the same as `lofop.runtime` and
  the C++ SDK.
- `save=True` draws the results (boxes with class names and scores, plus masks and
  keypoints for task variants) onto copies of the original images and writes them to
  `save_dir` (default `runs/predict`, created on demand). Existing files are never
  overwritten: `a.jpg` becomes `a_1.jpg`, and so on. Each result's `save_path` holds
  the file written. `show_labels=` / `show_conf=` control the captions.
- `classes=` keeps only the named classes (a name, an index, or a list of them).
- `vid_stride=n` runs on every n-th frame of videos, streams and cameras (`0` is
  webcam 0). Skipped frames are grabbed but not decoded.
- `show=True` draws each result in an OpenCV window; `q`, `Esc` or closing the window
  ends the stream. This needs OpenCV's GUI build (`pip install opencv-python`). The
  default headless build raises a `LofopError` saying so.
- `result.show()` opens one result in the system image viewer (Pillow).
  `result.save_crop(save_dir="runs/crops")` writes each detection's box to
  `save_dir/<class>/<stem>.jpg`.

`track()` takes the same `show`, `classes` and `vid_stride` options.

## Checking data: `preview_batch()`

```python
det.preview_batch("coco", "train.json", image_root="images/", batch_size=8)
# -> Path("runs/preview/batch_preview.png")
det.preview_batch(data="coco128", split="train")    # a hub dataset or data: mapping
```

Validates the dataset (logging a warning that lists any issues), builds the training
dataset `train()` would use, and saves one augmented batch, with its ground-truth boxes,
class names, masks and keypoints drawn on, as a grid image. `strong_augment=True` (default)
previews mosaic and colour jitter, for every task (masks and keypoints move with their
objects).

## Training: `train()`

Pass a `TrainConfig` (typed, IDE-completed), flat keywords, or both; `imgsz`, `batch` and
`project` alias `image_size`, `batch_size` and `checkpoint_dir`:

```python
det.train(data="data.yaml", epochs=100, imgsz=640, batch=16)
from lofop.sdk import TrainConfig
det.train(TrainConfig(data=my_dataset, epochs=50, grad_accum_steps=2))
```

`data` is a `Dataset`, a `data:` mapping / YAML (`format`, `train_source`, `val_source`,
`image_root` or per-split `train_image_root` / `val_image_root`, `image_size`,
`strong_augment`), or a dataset-hub name:

```python
det.train(data="coco128", epochs=3)            # downloads 270 MB on first use
det.train(data="coco", epochs=300)             # after: lofop dataset download --name coco
det.train(data={"dataset": "voc", "image_size": 512}, epochs=100)
```

The hub (`lofop.data.hub`, torch-free) knows `coco`, `coco128`, `voc` and `objects365`.
`download_dataset(name, root="~/.cache/lofop/datasets", splits=("train", "val"))`
downloads with HTTP range resume and retries, extracts safely and converts every split to
COCO JSON. Only `coco128` downloads implicitly; naming a large dataset that is not on disk
raises a `DataError` with the download command. See SDK_BOOK chapter 6.

The earlier two ways still work:

```python
# 1. From annotation files on disk (COCO / YOLO / VOC):
det.train(data_format="coco", train_source="train.json",
          val_source="val.json", image_root="images/", epochs=100)

# 2. From canonical datasets (anything lofop.data produces):
from lofop.data import load_dataset
train = load_dataset("yolo", "dataset_root/")
det.train(train_data=train, val_data=my_val, epochs=100)
```

Common knobs are first-class (`epochs`, `batch_size`, `lr`, `checkpoint_dir`,
`strong_augment=True` for the mosaic + color-jitter recipe); everything else
passes through to `lofop.training.Trainer` (`optimizer="AdamW"`, `warmup_epochs`, `amp`,
`workers`, ...). Training runs with AMP (on CUDA), EMA weights, warmup+cosine schedule, and
atomic checkpoints; **the trained EMA weights replace the detector's weights** when `train()`
returns, so `predict()` immediately uses the best result. Returns `DetectionMetrics`
(`map50`, `map50_95`, `precision`, `recall`) when validation data was given.

## Evaluation: `evaluate()`

```python
metrics = det.evaluate(val_dataset)     # canonical dataset in, COCO protocol out
metrics = det.evaluate("coco")          # a hub dataset's val split (split="val")
metrics = det.evaluate("data.yaml")     # a data: spec, as for train()
print(metrics.map50, metrics.map50_95, metrics.precision, metrics.recall)
```

## Export: `export()`

```python
det.export("model.onnx")                       # ONNX, verified via onnxruntime
det.export("model.xml", half=True)             # OpenVINO FP16 (suffix picks the format)
det.export(format="onnx", dynamic=True)        # -> runs/export/model.onnx
det.export("m.onnx", opset=18, verify=False)   # kwargs pass to the deploy layer
det.export("m.onnx", nms_free=True)            # an NMS-free graph, or an error
```

Formats are `Exporter` classes in the `lofop.registries.EXPORTERS` registry (`onnx`,
`openvino`, `litert`/`tflite`, `torch_export`, `torchscript`; plugins add more). The
format comes from `format=`, an `ExportConfig`, or the suffix. Options a format cannot
honour (`half`/`int8` for ONNX, `dynamic` for LiteRT) raise an error naming the formats
that can. Exports store the class names, image size, task and output contract, which
`LOFOP("model.onnx")` reads back. The exported graph contains network + box decoding;
finish inference torch-free with `lofop.deploy.postprocess_dense` for dense models or
`lofop.deploy.postprocess.select_slots` for NMS-free ones (LF-DETR, `lf-detr-seg`,
`lofop-q-*`, and the CNN models with `nms_mode="one_to_one"`). The CNN models export a dense
graph by default; `nms_free=True` exports their one-to-one branch as an NMS-free graph, and
fails with a `LofopError` for a model that has none (`-v1`). See [docs/deploy.md](deploy.md).

## Weights: `save()` / `checkpoint=`

```python
det.save("weights.pt")                                  # weights + architecture + names
det2 = LOFOP("weights.pt")                              # rebuilds the same detector
det3 = Detector("lofop-s", num_classes=2, checkpoint="weights.pt")   # or name the architecture
```

Checkpoints from `save()`, `train()` and `lofop train` (LOFOP 1.3+) record the model config,
class names and image size, so a bare path reopens them. Weights-only files and older
checkpoints need the architecture named, with `checkpoint=`. `checkpoint=` also accepts
Trainer checkpoints (`best.pt`/`last.pt`); EMA weights win when present.

`LOFOP("lofop-n.pt")` (or `"lofop-n.onnx"`, or `LOFOP("lofop-n", pretrained=True)`) uses
the local file when it exists, else the cache `~/.cache/lofop/weights/`, else downloads
it from the hub repository `tedo001/LOFOPV1-WEIGHTS` with a SHA-256 check. Weights not
uploaded yet raise `LofopError`. See `lofop.weights` and SDK_BOOK chapter 5;
`scripts/publish_weights.py` publishes a trained checkpoint.

## Performance: `optimize()`

```python
det.optimize()    # channels_last CPU inference: measured 1.57x forward at 640px
```

Chainable and in-place; see `LofopDetect.optimize_for_inference` for the measurement details.

## Device and precision

```python
det = LOFOP("lofop-s").cuda().half().eval()   # chainable, like a torch module
det.to("cuda:1"); det.cpu().float()
```

Inputs follow the model's device and dtype, and results are always float32. `half()` is
lossy: `float()` converts back but does not restore the rounded weights. `train()` and
`export()` use FP32 weights. `cuda()` without CUDA raises `LofopError`. On an exported
`OnnxModel` the device and precision are fixed when it is opened, so these methods raise
a `LofopError` that says to pass `device=` / `providers=` or to export with `half=True`.

## Introspection

```python
det.summary()          # Keras-style layer table + params, GFLOPs, FP16/INT8 edge size
det.summary(show_trainable=True, ascii=True)   # extra Trainable column, plain ASCII rules
det.name, det.task, det.fused   # "lofop-s", "detect", False
det.num_parameters     # e.g. 21_845_919 for "lofop-ex" at 80 classes (fewer after fuse())
det.model              # the underlying LofopDetect torch module
det.class_names        # label names used by consumers of predict()
repr(det)              # Detector(classes=2, parameters=..., device=cpu, image_size=640)
```

## Errors

Everything raises `lofop.LofopError` subclasses with structured context — an unknown variant
name lists the valid ones, a bad `class_names` length reports both sizes, and so on. One
`except LofopError` catches all framework failures.

## Complete example: train on your own data, ship an engine

```python
from lofop import Detector

det = Detector("lofop-ex", num_classes=3,
               class_names=["helmet", "vest", "person"])

metrics = det.train(
    data_format="yolo", train_source="site_data/",
    epochs=150, batch_size=16, lr=0.01,
    checkpoint_dir="runs/safety",
)
print(f"mAP@50: {metrics.map50:.3f}" if metrics else "trained (no val set)")

det.save("safety_weights.pt")
det.export("safety.onnx")                    # portable
det.export("safety.xml", fp16=True)          # OpenVINO deployment (Intel)

for hit in det.predict("cctv_frame.jpg", score_threshold=0.4):
    for box, score, label in zip(hit.boxes, hit.scores, hit.labels):
        print(det.class_names[label], round(score, 2), [round(v) for v in box])
```
