# Changelog

All notable changes to LOFOP are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.3.4] - not yet released

**A security release: update as soon as you can.** 1.3.3 and older are affected.
[SECURITY.md](SECURITY.md) lists what LOFOP checks and what it cannot.

**Not a drop-in update:** it needs newer versions of PyTorch and other libraries. **On an Intel Mac,
`pip` keeps installing the affected 1.3.3 without an error**, because PyTorch 2.10 has no packages
for it; `lofop version` shows what you have. After the update:

- If you use the compiled C++ or CUDA ops, run `build_native()` once.
- If you exported ONNX models with onnxscript before 0.5.7, export them again.

### Security

- **Downloading `coco128` could overwrite any file of the user.** It used plain `http` without a
  checksum, and the names in the annotation file became file names unchecked, so anyone on the
  network path could write, for example, `~/.bashrc`. An annotation file could also copy local
  files into the dataset. COCO now comes over `https`, COCO and VOC archives must match a pinned
  checksum, and names or addresses that leave the dataset directory are refused.
- **Old library versions broke LOFOP's promise that a checkpoint cannot run code.** The minimum
  versions rise: torch 2.10, torchvision 0.25, transformers 5.10, rfdetr 1.13, onnx 1.22, onnxscript
  0.5.7, onnxruntime 1.18, opencv-python-headless 4.8.1.78, pillow 13.0 (12.3 on Python 3.10). The
  GPU Docker image moves from PyTorch 2.4.1 to 2.14.1.
- **The C++ SDK could read outside its memory with a damaged ONNX model**, and could be made to
  allocate gigabytes by a damaged model or image file. Both are refused now. `lofop.runtime`
  raises a clear `LofopError` for the same files instead of an `IndexError`.
- **Converting a COCO dataset to YOLO or VOC could copy a private file** (such as an SSH key) into
  the result, when the annotation file named it. Only pictures are copied.
- **A `.jpg` that is really another format is refused.** Pillow goes by content, so a renamed
  PostScript file could start Ghostscript. LOFOP opens JPEG, PNG, BMP, GIF, TIFF, WebP, PPM, AVIF and
  JPEG 2000.
- The Hugging Face token is no longer sent over `http`, neither after a redirect nor to a hub mirror
  on another machine.
- The login and the tokens in a camera or stream address no longer appear in error messages and file
  names, also for addresses LOFOP cannot open, such as `rtsps://` or one without a scheme. When
  LOFOP cannot tell where a password ends, it shows `***` instead of the address.
- An OCR model can no longer point at a recognizer file outside its own folder.
- The CI and release workflows run pinned actions and verify what they download, and a release waits
  for the test suite. The Arch package verifies its source.

### Fixed
- **An ONNX export could be wrong without an error.** The check after the export accepted a model
  that outputs NaN, and onnxscript before 0.5.7 can write such files: two layers that read the same
  input got the same bias. The check now refuses NaN and infinite outputs, and onnxscript 0.5.7 is
  the minimum.
- **A resumed training run could replace `best.pt` with a worse epoch**, when it was stopped right
  after its best epoch: `last.pt` recorded the best result of the epoch before. A checkpoint that
  could not be written (a full disk, for example) no longer counts as the best result either.
- **The optional CUDA ops can match the Python ops to the last bit**: `build_native(cuda=True)` now
  turns off fused multiply-add, as the C++ build does. This was not tested on a GPU.
- **A compiled ops library from an older LOFOP version stayed in use after an upgrade** and could
  give that version's results. Its name now holds a checksum of the C++ sources. After an upgrade
  that changes them, LOFOP logs a warning and uses the Python ops until you run `build_native()`.
- The manual's command for PyTorch with CUDA installed PyTorch 2.5 at most, which LOFOP no longer
  accepts. It now names the CUDA 12.6 packages.

## [1.3.3] - 2026-12-23

**Not a drop-in update, despite the small version step:** two model families and TensorRT export
are gone, and the CNN models decode with NMS again. See *Removed* and *Changed*.

### Licence correction for 1.3.2
- **LOFOP 1.3.2 listed DEIMv2 (`deim-n`) as Apache-2.0. That was wrong.** The DEIMv2 License covers
  its code, architecture and weights and allows **non-commercial use only**. Treat a
  model you fine-tuned from `deim-n` the same way. Do not use either commercially without permission
  from the DEIMv2 authors; `dfine-n` (Apache-2.0) is the closest replacement. No other release
  offered DEIMv2, and LOFOP's own code never contained any of it.

### Removed
- **LF-BACKV3** (`lf-backv3-t`, `lf-backv3-s`): its DINOv3 weights are under Meta's DINOv3
  License, not Apache-2.0 or MIT.
- **DEIMv2** (`deim-n`), because of its licence (see above).
- Both names now raise a `ModelError` that gives the reason and an alternative
  (`lofop.zoo.EXCLUDED_FAMILIES`). LOFOP 1.3.2 still opens checkpoints trained with them.
  Every model `LOFOP(...)` offers is now Apache-2.0 or MIT, checked by a test.
- **TensorRT export** (`format="tensorrt"`, `.engine` files), the `tensorrt` extra (also from
  `lofop[edge]`), `export_tensorrt`, `build_engine_from_onnx` and `TensorRTExporter`. TensorRT
  is under NVIDIA's proprietary licence. On NVIDIA GPUs run the ONNX export with ONNX Runtime:
  `LOFOP("model.onnx", device="cuda")`. The old names raise a `LofopError` that says so; an
  exporter registered under them by a plugin still works. INT8 export goes with it, since no
  other built-in format had it; the `int8` option stays for plugin formats.

### Changed
- **The CNN models decode with NMS by default** (`nms_mode="greedy"`). 1.3.2 decoded
  `lofop-n/s/m/ex` and `lofop-mb-n/s` without it. On our small benchmark (synthetic shapes, 3
  seeds) the same weights score 0.926 mAP@50 with NMS and 0.841 without; no COCO result exists
  yet. NMS-free decoding stays: `LOFOP(..., nms_mode="one_to_one")` or
  `export(..., nms_free=True)`.
  - A detection checkpoint from 1.3.2 now returns the detections of its NMS branch. Pass
    `nms_mode="one_to_one"` when loading it to keep the old ones.
  - Files exported earlier keep their own output format and are decoded as before.
  - New checkpoints record the mode, so a model set to `one_to_one` reloads that way.
- **`lofop-seg`, `lofop-pos` and their `s` / `ex` sizes can run NMS-free**, like the detectors.
  They train a one-to-one head branch with its own mask-coefficient or keypoint tower
  (`VertexHead(one_to_one=True)` is new; losses `o2o_mask`, `o2o_kpt`), which
  `nms_mode="one_to_one"` predicts and exports with alone (`output_format: query`). Their
  inference parameter counts do not change. Checkpoints saved earlier load and decode with NMS
  as before. The `-v1` configs are unchanged.
- An exported NMS-free pose model needs this version of `lofop.runtime`; older versions
  return its boxes without keypoints.

- **The documentation says plainly that `pretrained=True` does not work yet for the native models**:
  none has been trained on COCO and the weights repository is empty.
- **The published methods behind the native models are credited** in the README, `NOTICE` and the
  design document: YOLOv10, TOOD, BiFPN, RepVGG, ConvNeXt, Generalized Focal Loss, CIoU and others.

### Fixed
- **PyTorch 2.16 removed TorchScript** (`torch.jit.trace`, `save`, `load`), so the TorchScript export
  and RF-DETR's OpenVINO export failed with it. `format="torchscript"` keeps working up to PyTorch 2.15;
  on 2.16 its error recommends `torch_export` or `onnx`. RF-DETR reaches OpenVINO through its ONNX
  export there. All other formats work on 2.16 for every family.
- **The weights hub check stopped at the hub's own redirect.** Hugging Face answers the repository
  name with a redirect to its lower-case form, so a missing file gave "HTTP 404" instead of "not
  uploaded yet", and a downloaded file would not have been compared with the SHA-256 the hub reports.
- **Pose training crashed on an image whose objects have no keypoints** ("Target size must be the
  same as input size"), so one unlabelled person stopped the run. Such objects now train their
  boxes only. A dataset without any keypoints, or with another number of them than the model
  predicts, gets an error that says what to change.
- Training options a model does not have gave a raw Python error or nothing at all: TrOCR ignored
  `resume=` and `devices=`, and under `torchrun` RT-DETR, D-FINE and the OCR models trained one
  separate copy per process into the same folder. `resume`, `devices`, `device="0,1"` and
  `torchrun` are now refused where they cannot work, with the alternative in the message. TrOCR
  warns about other options it does not have.
- **D-FINE could not be exported to LiteRT**, although the tables listed it: the converter has no
  counterpart for a size check inside the model, and the LiteRT runtime none for a sort. Both are
  now left out of the graph; the file returns the numbers of PyTorch.
- TrOCR training did not report its checkpoints or an early stop (`checkpoint.saved`,
  `train.stopped`), so `lofop.mlops` recorded none.
- Evaluating a segmentation model kept the full-size masks of every image in memory until the
  end, too much for a dataset like COCO. They are now compared and dropped image by image.
- **RT-DETR and D-FINE trained on phone photos lying on their side**: training ignored the EXIF
  rotation tag that prediction applies, so the boxes did not match the picture. Training now
  opens images like the native models do. RF-DETR gets an upright copy of such photos, because
  older rfdetr releases ignore the tag as well (`<output_dir>/dataset/upright`).
- A dense export did not say which NMS settings its model uses, so a model with its own
  `nms_iou` or `max_detections` returned other detections from `LOFOP("model.onnx")` than from
  PyTorch. The file now records both and the runtime uses them unless you pass your own.
- Exporting to OpenVINO (OCR models included) overwrote and then deleted an
  `.onnx` file of the same name. The intermediate ONNX file now lives in a scratch folder
  (`lofop.deploy.exporters.intermediate_onnx`).
- Exporting RT-DETR and D-FINE could fail at random with "ONNX outputs diverge": their query
  selection picks differently on near-tied scores. Verification now tries up to five random
  inputs for these models; a wrong graph still fails on all of them.
- **COCO crowd regions** (`iscrowd`) were trained on and scored as if each were one object. They
  are now left out of every training target (native models, RT-DETR / D-FINE, OCR), and
  evaluation ignores them as COCO does: a detection inside a crowd of its class counts neither
  as right nor as wrong. mAP on data with crowds rises to what pycocotools reports.
  RF-DETR still receives the flag, and `rfdetr-seg-*` training no longer refuses COCO files
  because a crowd has no polygon. `BoxAnnotation.is_crowd` is new; the unaugmented
  `DetectionTorchDataset` adds `crowd_boxes` / `crowd_labels` for images with crowds.
- **Multi-GPU training stopped with an error after a batch without objects**, for every native
  model: the box outputs (and mask or keypoint outputs) got no gradient, and
  DistributedDataParallel fails on the next step. These loss terms now start from a zero that
  is connected to those outputs (`lofop.models.losses.connected_zero`). Losses and gradients of
  batches with objects are bit-for-bit the same.
- **The NMS-free (one-to-one) branch learned the wrong class scores.** Its targets are soft (the
  IoU of the box), but it trained with the focal loss, which is smallest away from a soft
  target: 0.3 settled at 0.12 and 0.7 at 0.88. Soft targets now train with the Quality Focal
  Loss (`lofop.models.quality_focal_loss`). Hard targets (the one-to-many branch, the `-v1`
  configs, LF-DETR) are unchanged. On the small fixed benchmark (6 seeds) mAP stays the same
  within the noise, 0.848 against 0.856 mAP@50, and F1 at confidence 0.25 drops from 0.714 to
  0.676 because scores have a new meaning: choose the threshold again after training.
- mAP uses the exact recall points of pycocotools. A class whose recall lands exactly on a point
  such as 7/10 scored up to 0.009 AP too high.
- **Six COCO classes of the pretrained RT-DETR and D-FINE models scored 0 AP.** Those
  checkpoints use the VOC names ("motorbike", "aeroplane", "sofa", "pottedplant",
  "diningtable", "tvmonitor"), and `evaluate()` matches classes by name. Both spellings now
  match, also when fine-tuning keeps the pretrained rows of shared classes. On 500 val2017
  images `dfine-n` moves up by about 5 points of AP.

- **FLOPs left out attention.** `count_flops`, `summary()` and the model tables counted
  convolutions and linear layers only. They now count the matrix products too: `lf-detr-n` is
  9.3 G (was 6.0), `lf-detr-s` 20.3 (14.4), `lf-detr-ex` 95.3 (62.4), `lf-detr-seg` 11.5 (8.2).
  CNN models change by 0.1 G at the most.
  This holds on every supported PyTorch: before 2.15 its counter skips the CPU's fused
  attention kernel, so LOFOP counts with that kernel off.
- **Multi-GPU training failed when the evaluation on rank 0 took over 10 minutes.** The other
  processes waited in an NCCL operation, which gives up after that time. They now wait over the
  CPU (gloo), also while rank 0 saves checkpoints.
- **Exporting a trained model could fail with "ONNX outputs diverge"** although the file was
  right. A box edge near pixel 0 is the difference of two numbers in the hundreds, so it carries
  their rounding (about 0.0003 px), and the check compared it with the edge's own tiny size. Boxes
  and keypoints are now compared at the scale of the image, with a limit of 0.064 px at 640 px;
  scores as before.
- **16-bit images were cut off at 255**, so an X-ray, thermal or depth picture became almost pure
  white in training and prediction. Their full range is now scaled to 8 bits. A picture that uses
  only a small part of the range (12-bit cameras) gives one warning, because it stays dark.
- **`.pt` and `.onnx` models accepted different arrays** (RGBA only the first, float and uint16
  only the second). Both now take gray, gray + alpha, RGB and RGBA arrays of uint8, uint16, bool
  or float (0-1 or 0-255), with the same pixels (`lofop.data.pixels`). Values without a known
  scale are refused instead of guessed.
- **The C++ SDK ignored the NMS settings stored in the model** and always used IoU 0.6 and 300
  detections. It now reads both, like the Python runtime. `Options::nms_iou` and
  `Options::max_detections` default to a negative value, "from the model"; your own values still
  win. `Detector::nms_iou()` and `max_detections()` return what is in effect, and a custom
  `Engine` can state both.
- **`lofop train --config` refused options that `train()` takes**, `recipe` among them. It now runs
  the same code as `LOFOP(...).train(...)`, so `training:` accepts every option.
- `lofop evaluate --model` failed for native models. It now takes a variant name or a `.pt` file;
  `--size` and `--num-classes` default to the model's own.
- **Wrong input ended in a raw Python error.** A missing, damaged or unsafe checkpoint, a broken
  image, a GPU that is not there, a misspelled training option, an `image_size` that is not one
  number or that the model cannot run at: each now gives one `LofopError` that says what to do, and
  the command line prints it as a single line. `model.train("coco128")` works too, with the data
  first.
- Training a model with more classes than the dataset kept only placeholder names; the dataset's
  names are now used for the classes it has.
- **Converting COCO to YOLO or VOC turned crowd regions into ordinary objects.** Those formats
  cannot mark them, so they are left out, with a warning.
- CI did not run on pull requests, because its trigger named a branch that does not exist.
- `LICENSE` lacked the end of the standard Apache-2.0 text, so GitHub did not recognise it. The
  terms are unchanged.

### Faster
- **Mosaic training images load about three times faster**: 36 instead of 12 images per second on
  one 2.1 GHz Xeon core (COCO photos, 640 px, `recipe="coco"` augmentation), and 32 instead of 11
  without a recipe. The four images are now joined as 8-bit pixels and converted once at the end.
  Boxes, masks and keypoints are the same; pixels differ by at most two of 255 brightness levels.

### Added
- **Hugging Face models load at a fixed commit** (`lofop.hub_revisions`): RT-DETR, D-FINE,
  Grounding DINO and TrOCR stay the files LOFOP was tested with, whatever happens to their
  repositories. `revision="main"` or another commit opens a different version.
- **`format="torch_export"`** (alias `pt2`): a `.pt2` file written by `torch.export`, for every native
  model, RT-DETR, D-FINE, RF-DETR and `lofop-ocr-*`. It carries the class names, image size, task and
  output format, and is reloaded and compared with the model like the other exports.
- **A table of what each model family can do** (`lofop.capabilities`, in the README and the SDK
  Book): train, evaluate, predict, track, export formats, run tracking, resume, multi-GPU,
  `lofop.runtime` and the C++ SDK. The tests run every claim on small random models, the export
  formats with their real converters where those are installed.
- `benchmarks/run_jrtip_eval.py`: runs a model in PyTorch, ONNX Runtime, OpenVINO, LiteRT and the
  C++ SDK and compares their raw outputs, detections, COCO mAP, latency and memory.
- One pipeline test per trainable family (`tests/models/test_pipelines.py`): train an epoch,
  evaluate, export, reload the export, predict with both, find the run in `lofop.mlops`.
- **Mask AP for segmentation models** (`lofop-seg`, `lf-detr-seg`, `rfdetr-seg-*`), which were
  scored on their boxes only. `evaluate()` and every training epoch return `mask_map50` and
  `mask_map50_95`; `protocol="coco"` adds `mask_map75` and the three sizes and gives exactly the
  numbers of pycocotools' `segm` evaluation. The fields are `None` for box models and for
  datasets without outlines. Run history, TensorBoard, `lofop evaluate` and
  `benchmarks/coco_eval.py` show them.
- COCO run-length masks (crowd regions, brushed objects) are read, kept when saving COCO files
  and used as they are in scoring and training (`BoxAnnotation.mask_rle`, `lofop.data.masks`).
  Before, such an object trained as if its whole box were the mask.
- RF-DETR training reports every batch, epoch and checkpoint (`train.batch_end`,
  `train.epoch_end`, `checkpoint.saved`), so `lofop.mlops` records its history, and
  `stop_training()` stops it after the current batch. Before, LOFOP saw only the start and the
  end, and the stop request was ignored without a word. This uses PyTorch Lightning's callback
  entry point (`lofop.mlops.lightning`), not rfdetr internals, and needs rfdetr 1.6 or newer
  (`lofop[detr-train]` now asks for it). Older releases still train; there `stop_training()`
  raises an error that says why it cannot stop the run.
- **`benchmarks/quality_benchmark.py --seeds 0 1 2 --jobs 3`** trains once per seed and scores
  the same weights with and without NMS; `--train-images` sets the amount of data. Over 3 seeds
  `lofop-n` reaches 0.841 ± 0.019 mAP@50 NMS-free and 0.926 ± 0.017 with `nms_mode="greedy"`;
  with four times the data 0.938 and 0.980 (`docs/lofop-detect.md`, section 2.7).
- **`eval_interval`** for `train()` of native models, RT-DETR, D-FINE and RF-DETR, for `Trainer`
  and `lofop train --eval-interval`: evaluate every N epochs, and always after the last one.
- **Faster validation, same results.** The matching runs on the whole dataset at once: 5,000
  images with 300 detections each take 2 s instead of 234 s (one CPU thread). Images load in
  worker processes: the trainer uses its `workers`, and `evaluate()` has a `workers` option
  that defaults to up to 4 for 64 images or more, where that is safe.
- **The official COCO protocol**: `evaluate(data, protocol="coco")` for native models and
  adapters, and `lofop evaluate --protocol coco`. Scores count from 0.001, at most 100
  detections per image, in original pixels; the result adds `map75`, `map_small`,
  `map_medium` and `map_large`. pycocotools computes it when it is installed (new extra
  `lofop[coco]`); LOFOP's own evaluator gives the same numbers without it, and
  `metrics.evaluator` names the one used. The default protocol is unchanged.
- `benchmarks/coco_eval.py` measures the numbers to publish. It insists on pycocotools and
  records versions, commit and settings.
- COCO files keep the `area` of their objects (`BoxAnnotation.mask_area`), which decides
  between small, medium and large; writing COCO files no longer replaces it by the box area.
- **Training recipes.** `train(..., recipe="coco")` (from scratch, large data) or
  `recipe="finetune"` (from trained weights) applies tested settings per model family
  (`lofop.training.recipes`). CNN detectors get SGD with Nesterov momentum 0.937. Query
  detectors (`lf-detr-*`, `lofop-q-*`) get AdamW at 2e-4 and gradient clipping at 0.1;
  their backbone trains at the full rate with `"coco"` and at 0.1x with `"finetune"`. Both get weight decay on convolution and linear weights only,
  mosaic, random zoom and shift, mixup and stochastic depth scaled by model size,
  copy-paste for segmentation, and mosaic and mixup off for the final epochs. Keywords
  passed to `train()` still win; `recipe_options` replaces single values; checkpoints
  record the recipe. Without `recipe`, training is unchanged.
- `Trainer` options `momentum`, `nesterov`, `no_decay_norm_bias`, `backbone_lr_scale`
  and `clip_grad_norm` (the defaults keep the previous optimizer), and
  `lofop.training.parameter_groups`.
- `DetectionTorchDataset` options `affine_scale`, `affine_translate`,
  `mixup_probability` and `copy_paste_probability` (off by default), with the
  augmentations `random_affine`, `mixup_targets` and `copy_paste` in
  `lofop.training.augment`. They carry boxes, masks and keypoints.
- `lofop.training.augment.full_scale_mosaic`: the recipes' mosaic. Four images keep their
  size on a canvas twice as wide, then one random zoom, shift and crop follows, so objects
  appear at 0.5-1.5 times their normal size (`recipe="coco"`). The first version of the
  recipes halved every image first, which kept objects at 0.25-0.75. `mosaic`,
  `mosaic_targets` and plain `strong_augment=True` are unchanged.
- `lofop.training.attach_drop_path(model, rate)`: stochastic depth on the backbone's
  residual blocks as removable forward hooks, with no new parameters and no effect at
  inference or export.
- `benchmarks/recipe_ablation.py`: trains one model with the plain defaults, the full
  recipe, and the recipe with one part removed at a time, and reports mAP, precision,
  recall, latency and training time in one table.

- `scripts/generate_zoo_table.py` lineups: a doc whose start marker reads
  `<!-- zoo-table:start:core -->` gets only the Phase 1 core rows (`CORE_MODELS`,
  plus native OCR); the plain marker keeps the full table.

- **v2.1 opt-in variants of the Phase 1 core models.** `lofop-n-v21`, `lofop-s-v21`,
  `lofop-seg-v21`, `lf-detr-n-v21`, and the query-count variants `lf-detr-n-q150` /
  `lf-detr-n-q100`. FLOPs at 640 px, attention included: `lofop-n` 8.9 to 7.2 G, `lofop-s`
  19.8 to 16.4 G, `lofop-seg` 11.3 to 8.5 G, `lf-detr-n` 9.3 to 5.8 G. These options leave
  the v2 models as they were (checked against checkpoints saved before the change).
- `ApexHead(norm="bn", light_cls=True, o2o_grad_scale=...)`: head towers with shared
  convolutions and one batch-norm per pyramid level (`LevelConvNormAct`, `LevelTower`),
  which `fuse()` folds into plain convolutions; a depthwise-separable classification
  tower; and a scaled, rather than fully detached, one-to-one gradient. `LofopDetect`
  takes `o2o_weight`.
- **NMS-free segmentation**: `StencilHead(one_to_one=True)` adds a one-to-one coefficient
  tower, trained on the one-to-one assignment, so `LofopSegment` with an NMS-free head
  predicts and exports masks with no NMS. `StencilHead` also takes `norm` and `light`.
- `LumenHead(cross_attention_levels=[1, 2])`: decoder cross-attention on the P4/P5 tokens
  only.
- `lf-detr` loads `lf-detr-n`.
- `benchmarks/core_sanity.py`: short coco128 convergence check of the core models.
  `benchmarks/parity_gate.py`: `fuse()`, ONNX Runtime, OpenVINO (f32) and TFLite against
  PyTorch, as raw output differences and matched detections.

### Changed
- The licence guardrail accepts MIT as well as Apache-2.0. `lofop.zoo.PERMISSIVE_LICENSES`
  names the two licences and `lofop.zoo.is_permissive_license()` checks a licence string
  (SPDX id or common spelling). An RF-DETR model that reports MIT now loads; one that
  reports any other licence, and every rfdetr[plus] size, is still refused. The README licence table lists the OCR adapters (PP-OCR and docTR
  Apache-2.0, TrOCR MIT).
- **README: Phase 1 lineup.** The README's Model Zoo table and model listings now show
  only the four core edge models (`lofop-n`, `lofop-s`, `lofop-seg`, `lf-detr-n`) and
  native OCR; the third-party adapter rows are unchanged. Every other variant still loads
  by name and stays in the SDK Book's full table. The Roadmap describes Phase 1. The
  segmentation example uses `lofop-seg`.

### Fixed
- `LOFOP("model.xml")`, `LOFOP("model.tflite")` and `LOFOP("model.torchscript")` now
  say that those exports run in OpenVINO, LiteRT and LibTorch, and point to the `.onnx`
  export, instead of failing with "Unknown model" and a list of variant names.
- The native detectors' `evaluate()` takes `conf=` and `verbose=` like the adapter and
  OCR models', so one `model.evaluate(data, conf=..., verbose=False)` call works for
  every family; it raised `TypeError` on `lofop-*` and `lf-detr-*` models before. The
  defaults keep the previous scores.
- The SDK Book said strong augmentation did not support segmentation and pose; it does
  (masks and keypoints move with their objects).

### Security
- Loading a `.pt` file that carries the LOFOP OCR checkpoint marker no longer unpickles
  arbitrary objects: the OCR loader now reads checkpoints with `weights_only=True`, like
  every other LOFOP checkpoint loader, and refuses a crafted file with a `ModelError`
  instead of running the code inside it. Genuine OCR checkpoints load as before.

## [1.3.2] - 2026-12-14

### Added
- **LF-BACKV3: DINOv3 foundation backbones.** `LFBackV3` (`backbone/LFBackV3`,
  `lofop/models/lf_backv3.py`) wraps Meta's DINOv3 ConvNeXt and ViT models
  from `transformers` and returns the stride-8/16/32 pyramid every LOFOP neck
  reads (ConvNeXt stages 2/3/4; three ViT layers turned into a simple pyramid),
  with ImageNet normalization inside the graph and `freeze_backbone` for fast
  few-shot fine-tuning. Two ready models on DeltaFusionV2 and the NMS-free
  ApexHead: `lf-backv3-t` (DINOv3 ConvNeXt-Tiny, pure CNN, 30.20M) and
  `lf-backv3-s` (DINOv3 ViT-S/16, 23.95M), with `train`, `evaluate`, `predict`,
  `summary` and `export` (ONNX tagged `output_format: query`, decoded without
  NMS by the runtime and the C++ SDK). Checkpoints record the exact DINOv3
  architecture, so a saved model rebuilds offline. **Built with DINOv3**: the
  weights are under Meta's DINOv3 License, not Apache-2.0; LOFOP downloads
  them from the gated Hugging Face repositories on use, logs a one-time
  "Built with DINOv3" notice when they load, and explains how to accept the
  licence when a download is refused. NOTICE, README and SDK_BOOK document
  the licence split.
- **Open-vocabulary detection with Grounding DINO.** `grounding-dino-tiny` and
  `grounding-dino-base` (Apache-2.0, `transformers`
  `AutoModelForZeroShotObjectDetection`) via the new `GroundingDINOModel`
  adapter. `LOFOP.predict()` takes `text_prompts` (a phrase, `"."`-separated
  phrases, or a list): the prompts become the class names of standard
  `Results`, so `classes=`, per-class `conf=`, `save`, `show` and `track`
  work unchanged. `evaluate()` prompts with the dataset's class names.
  Fixed-class models refuse `text_prompts`; Grounding DINO refuses `train()`
  and `export()` with directions. CLI: `lofop predict --text-prompts ...`.
- `lofop.list_models()` gains the `lf-backv3` and `grounding-dino` families.
- **`train()` and `evaluate()` for the RT-DETR and RF-DETR adapters.**
  `LOFOP("rtdetr-l").train(data=...)` fine-tunes on any dataset LOFOP reads
  (hub name, COCO / YOLO / VOC `data:` YAML, or `Dataset` objects). RT-DETR
  trains in LOFOP's own loop: AdamW with a lower backbone learning rate,
  warmup and cosine decay, gradient clipping, CUDA mixed precision, a val
  pass per epoch, early stopping (`patience`), `freeze_backbone`,
  `stop_training()` and the `train.*` events; `best/` and `last/` reload with
  `LOFOP("rtdetr-l", weights=...)`. New classes get new class heads, keeping
  the trained rows of classes the model already knew. RF-DETR trains with
  rfdetr's own trainer (`pip install "lofop[detr-train]"`) on a dataset LOFOP
  writes in rfdetr's layout, without copying images. Training runs on CUDA;
  CPU training needs an explicit `device="cpu"`.
- `evaluate()` on either family scores with LOFOP's COCO-protocol evaluator,
  matching predicted classes to the dataset's by name, so a COCO model scores
  on any dataset with COCO class names and every number compares directly
  with a native model's.
- CLI: `lofop train --model rtdetr-l --data ...` and
  `lofop evaluate --model rfdetr-small [--weights ...] --data ...`.
- **OCR.** `Results.texts` holds one recognized string per box; `to_dict()`,
  `to_json()` (UTF-8 kept), `plot()` and the new `Results.text` (lines in
  reading order) carry it. Every OCR model runs behind `LOFOP(...)` with the
  same `predict` / `evaluate` / `export`:
  - **Native `lofop-ocr-n` (1.20M) and `lofop-ocr-s` (3.49M)**: a SwiftNetV2 /
    RidgeNetV2 backbone with a Differentiable Binarization text detector and a
    lightweight CTC line recognizer (`LofopOCR` in `@MODELS`, configs in
    `lofop/configs/ocr/`). `train()` learns both from any LOFOP dataset whose
    boxes carry `attributes["text"]` (COCO `text` / `utf8_string` fields now
    load into it); `export()` writes a detector and a recognizer
    (`<name>.onnx` + `<name>.rec.onnx`, also OpenVINO, TensorRT, LiteRT and
    TorchScript) that `LOFOP("<name>.onnx")` runs without PyTorch.
  - **`rapidocr` / `ppocr-v3` / `ppocr-v4`** (PP-OCR, Apache-2.0, via
    `rapidocr-onnxruntime`): torch-free end to end; exports to LOFOP's OCR
    contract (ONNX, OpenVINO).
  - **`doctr-mobile` / `doctr-resnet50`** (Apache-2.0, via `python-doctr`):
    exports to ONNX / OpenVINO.
  - **`trocr-small` / `trocr-base`** (MIT, via `transformers`): line reading,
    optionally behind any detector (`detector="rapidocr"`); `train()`
    fine-tunes on dataset text lines.
  - `evaluate()` returns `OCRMetrics`: box mAP@50:95 / mAP@50 plus word
    accuracy, character error rate and end-to-end precision / recall / F1.
  - `pip install "lofop[ocr]"` installs the optional OCR libraries;
    `generate_text_dataset()` writes a synthetic OCR dataset.
- **D-FINE and DEIMv2 adapters** (Apache-2.0, via `transformers`):
  `dfine-n|s|m|l|x` and `deim-n`, with the same `train()`, `evaluate()`,
  `predict()`, `track()` and `export()` as RT-DETR. The DINOv3-based DEIMv2
  sizes (`deim-s|m|l|x`) are refused with a `ModelError` explaining their
  licence, as the rfdetr[plus] models are.
- `rfdetr-seg-xlarge` and `rfdetr-seg-2xlarge` (Apache-2.0).
- **One lifecycle for every family.** Adapter `train()` takes `batch=` (as
  native models do) and adapter `evaluate()` takes `batch_size=`;
  `Detector.evaluate()` takes `data=`. RF-DETR now also exports to
  TorchScript, so `export(format="onnx" | "tensorrt" | "openvino" | "litert"
  | "torchscript")` works across the detector families.
- **Model Zoo & Benchmark table** in `README.md` and `SDK_BOOK.md`, generated by
  `scripts/generate_zoo_table.py`: measured parameters and FLOPs for every
  native variant, and the authors' published COCO numbers for the adapters.
- **NMS-free CNN detectors (consistent dual assignment).** `ApexHead(nms_free=True)`
  adds a one-to-one branch (`OneToOneBranch`: its own towers and prediction
  convolutions) beside the head's one-to-many towers. Training supervises the
  one-to-many branch with `TaskAlignedAssigner` as before and the one-to-one
  branch with the new `assigner/OneToOneAssigner`: one location per box, ranked
  by the same alignment metric on the branch's own predictions
  (`OneToOneAssigner.consistent_with`), matched without conflicts by
  `lofop.ops.optimal_assignment`, with the box's IoU as the class target. A
  config can name its own with `one_to_one_assigner:`. The one-to-one branch
  learns on detached features, so only the one-to-many supervision shapes the
  backbone and neck. `compute_losses()` adds its terms as `o2o_cls`, `o2o_box`,
  `o2o_quality` (and `o2o_dfl`) and sums them into `total`. Inference runs only
  the one-to-one branch and keeps its top-scoring locations (scores at or above
  the threshold, at most `max_detections`): no NMS. Design and measurements:
  `docs/lofop-detect.md` section 2.7.
- `nms_mode="one_to_one"` on `LofopDetect` (validated; `"greedy"`, `"soft"` and
  `"free"` decode the one-to-many branch with NMS), the `LofopDetect.nms_free`
  property and `LofopDetect.inference_parameters()`.
- NMS-free CNN exports carry `output_format: query` and `nms_free: true` in
  their contract, so `lofop.runtime` and the C++ SDK (`Decoding::Auto`) decode
  them with no NMS; PyTorch, the runtime and the C++ SDK return the same
  detections (`tests/test_cross_path_parity.py`). `export(..., nms_free=False)`
  writes the dense graph with NMS instead.
- **`compile()`** on `LOFOP(...)` models that run on PyTorch: `torch.compile`
  for prediction, chainable (`LOFOP("lofop-s").cuda().half().eval().compile()`),
  `Detector.compiled`. RT-DETR, D-FINE and DEIMv2 compile their network for
  prediction only; training and export use the plain network. Exported
  models, RF-DETR and the OCR models raise an explanation.

### Changed
- **`lofop-n`, `-s`, `-m`, `-ex`, `lofop-mb-n` and `-mb-s` are NMS-free by
  default** (`head: {nms_free: true}` in `lofop-detect/base.yaml`;
  `nms_mode` defaults to `"one_to_one"`). On the fixed 30-epoch benchmark the
  one-to-one branch scores 0.865 mAP@50 / 0.675 mAP@50:95 with no NMS, against
  0.959 / 0.726 for the one-to-many branch with NMS: it learns from one
  positive per object and needs a longer schedule (`docs/lofop-detect.md`
  section 2.7). `nms_mode="greedy"` keeps NMS on the one-to-many branch.
  Segmentation, pose and the `-v1` models keep the single-branch head and NMS;
  `LofopSegment` and `LofopPose` refuse an NMS-free head. Checkpoints saved
  before the change load with a warning and decode with `nms_mode="greedy"`,
  as they did.
- Parameter counts in the zoo table and docs are the parameters inference uses
  (`inference_parameters()`); training holds the one-to-one branch too
  (`lofop-n` +0.23M, `-s` +0.46M, `-m` +0.76M, `-ex` +1.60M, `-mb-n` +0.23M,
  `-mb-s` +0.46M). The deployed graph is the same size as before.
- `Detector.predict()` and the query models' `predict()` call the model through
  `__call__`, so `compile()` applies to them.
- PyTorch is the runtime for every `LOFOP(...)` source except an exported
  `.onnx` file (variant names, YAML configs, `.pt` checkpoints and
  `nn.Module`s open a `Detector`); `.onnx` files open the torch-free
  `OnnxModel`. Documented and tested.
- The DEIMv2 licence-guardrail message now names LF-BACKV3 as LOFOP's own,
  explicitly labelled DINOv3 family; `deim-s|m|l|x` stay refused.

### Fixed
- ONNX export verification compares values above 1 relatively
  (`lofop.deploy.onnx_export.scaled_difference`), so pixel boxes are held to
  float32 precision at their size; scores and probabilities are compared
  absolutely as before. A one-rounding-step difference at about 1,000 px
  (1.2e-4) failed the 1e-4 check on some CPUs. TorchScript verification uses
  the same measure.
- D-FINE and DEIMv2 ONNX graphs carry their sine position embeddings as
  float32 constants instead of transformers' float64 arithmetic, which ONNX
  Runtime before 1.24 cannot run (`Cos`, `Sin`); exports run on Python 3.10.
- `onnxscript` is a dependency, so exports use PyTorch's `torch.export`-based
  ONNX exporter as documented instead of always falling back to the legacy
  one.

## [1.3.1] - 2026-12-13

### Added
- **Stop and resume training without losing anything.** `Trainer.request_stop()`
  (thread-safe) ends a run after the current epoch, or after the current
  optimizer step with `immediate=True`, and emits `train.stopped`.
  `Detector.stop_training()` does the same for a `train()` call running on
  another thread, and `train(..., resume=True)` (or a checkpoint path)
  continues it. Checkpoints now also hold the learning-rate schedule, the AMP
  grad scaler, the early-stopping counters, the sample-order seed and the
  position inside the epoch. Each epoch's order is drawn from that seed, so a
  run resumed mid-epoch sees exactly the batches it had left; a resumed run
  ends with the same weights as an uninterrupted one. Checkpoints from earlier
  releases still resume (their schedule restarts, as before).
- **`train.batch_end` event** after every batch: `epoch`, `batch`, `batches`,
  per-term `losses` (`total`, `cls`, `box`, `quality`, `dfl`), `lr`, `images`,
  `seconds` and CUDA `memory_mb`. It costs nothing unless something listens.
- **Training hooks**: `Trainer(target_hook=..., loss_hook=...)`, also through
  `Detector.train(...)`. The target hook can rewrite a batch's targets (for
  example, adding a teacher's detections); the loss hook can add terms (for
  example, distillation) inside the autocast region.
- `Trainer(seed=...)` and `Detector.trainer` (the latest run's trainer).
  Tests: `tests/training/test_stop_resume.py`.
- **Publishing from Python**: `lofop.weights.build_release` (fuse, save,
  export, check both files reproduce the model, SHA-256), `update_manifest`,
  `upload_release` and `file_sha256`, with progress callbacks.
  `scripts/publish_weights.py` now calls them, so applications can publish
  without the repository's scripts.

### Changed
- The training order is drawn per epoch from `Trainer(seed=...)`, which
  defaults to PyTorch's initial seed, so `torch.manual_seed` still makes runs
  reproducible.
- `ModelEvents.listeners()` includes the parent bus's subscribers.

## [1.3.0] - 2026-12-13

### Added
- **Pretrained weights hub.** New torch-free module `lofop.weights`:
  `LOFOP("lofop-n.pt")`, `LOFOP("lofop-n.onnx")` and
  `LOFOP("lofop-n", pretrained=True)` look for the local file, then the cache
  `~/.cache/lofop/weights/`, then download from the Hugging Face Hub
  repository `tedo001/LOFOPV1-WEIGHTS`. Downloads resume and are verified with
  SHA-256 (against `lofop/configs/weights.json` when the release lists the
  file, else the hub's own hash). A file the hub does not have yet raises a
  `LofopError` that says so; an unreachable hub says how to work offline.
  Configuration: `LOFOP_HUB_URL` (default `https://huggingface.co`),
  `LOFOP_HUB_REPO`, `LOFOP_HUB_REVISION`, `LOFOP_WEIGHTS_DIR`, and `HF_TOKEN`
  for a private repository. `Detector(..., pretrained=True)` is new.
  `download_file(..., headers=)` sends extra request headers.
- **`scripts/publish_weights.py`**: fuse a trained checkpoint, save
  `<variant>.pt`, export `<variant>.onnx`, check both reproduce the model,
  print their SHA-256, optionally record them in the manifest
  (`--update-manifest`), and upload both with `huggingface_hub.HfApi`
  (`--no-upload` for a dry run, `--unfused` for a trainable `.pt`).
  Tests: `tests/test_weights_hub.py` (a local hub server; no network needed).
- **ONNX export uses PyTorch's `torch.export`-based exporter** (audit A15).
  From opset 18 (the default), `export("model.onnx")` writes the graph with
  `dynamo=True`: smaller graphs (268 nodes for `lofop-n` against 680), no
  deprecation warning, and dynamic batch / height / width for every model.
  If that exporter fails or its graph does not verify, export falls back to
  the legacy exporter and logs why. Opsets below 18 use the legacy exporter;
  `export(..., exporter="dynamo" | "legacy")` forces one (no fallback). The
  dense export wrapper now decodes boxes in one batched op, so a dynamic
  graph no longer fixes the batch size. Tests:
  `tests/deploy/test_onnx_exporter_choice.py`.
- **Strong augmentation for segmentation and pose; pose flip** (audit A22).
  `strong_augment=True` no longer raises for mask or keypoint targets: mosaic
  moves masks and keypoints with their objects (`mosaic_targets`). Pose data
  is flipped when the dataset names its keypoints: `left_*` and `right_*`
  trade places (`keypoint_flip_index`, `flip_targets`), or pass
  `DetectionTorchDataset(..., flip_index=[...])`. `Category.keypoint_names`
  carries COCO `categories[].keypoints` through loading and saving.
- **Keras-style `model.summary()`.** `Detector.summary()` now prints a boxed
  table (`┏━┳━┓` header, `├─┼─┤` between rows) under
  `Model: "lofop-s" (detect, input: (1, 3, 640, 640), device: cpu, fused: no)`.
  Columns are `Layer (type)` as `name (ClassName)`, `Output Shape` with `None`
  for the batch dimension (several outputs are listed one per line) and a
  right-aligned `Param #` with thousands separators. The footer gives total,
  trainable and non-trainable parameters with their byte size, then
  `Compute: X GFLOPs | Edge Size: X MB (FP16) / X MB (INT8)`. Terminals that
  cannot encode box-drawing characters get an ASCII table (`=` / `-` rules);
  `summary(ascii=True)` forces it. `summary(show_trainable=True)` adds a
  `Trainable` column. `OnnxModel.summary()` uses the same layout and stays
  torch-free.
- The torch-free renderer behind both: `lofop.core.table`
  (`render_summary_table`, `format_bytes`, `stream_supports_unicode`).
  `ModelSummary` gains `task`, `fused`, `parameter_bytes`, `trainable_bytes`,
  `size_mb_fp16`, `title()`, `footer()` and `render(ascii=, show_trainable=)`;
  `summarize_model()` takes `name=`, `task=` and `fused=`.
- `Detector.name` (the canonical variant name, e.g. `"lofop-s"` for
  `"lofop-detect-s"`), `Detector.task` and `Detector.fused`. Checkpoints store
  `model_name`, so a reloaded model keeps its name. `lofop.zoo.public_name()`.
- **`RepConv`** structural re-parameterization (`lofop.models.RepConv`): a
  3x3 Conv+BN, a parallel 1x1 Conv+BN and an identity BN branch during
  training, merged by `fuse()` into one 3x3 convolution (outputs match to
  < 1e-4). New helpers `lofop.models.reparameterize`,
  `lofop.models.blocks.is_fused` and `has_branches`. `DeltaFusionV2(rep=True)`
  and `WeightedFuse(rep=True)` use it for the fusion refinements and the
  stride-2 bottom-up downsamples; the 1x1 laterals stay plain. `rep: false`
  checkpoints load into `rep: true` models with identical outputs.
- **`TaskAlignedAssigner`** (`lofop.models.TaskAlignedAssigner`): positives
  are each box's `top_k` locations by `score^alpha * IoU^beta`, conflicts go
  to the best-overlapping box, and `soft_labels=True` turns the normalised
  alignment into the classification target. New `assigner` registry group
  (`lofop.registries.ASSIGNERS`, which also holds `DynamicTopKAssigner`) and
  `LofopDetect(assigner=...)`.
- **Fluent device and precision methods** on `LOFOP` / `Detector`: `to(device)`,
  `cuda()`, `cpu()`, `half()`, `float()` and `eval()`, each returning the model.
  Inputs follow the model's device and dtype, results stay float32, and
  `train()` / `export()` use FP32 weights. A missing GPU raises `LofopError`.
  RT-DETR supports all of them. RF-DETR supports the device methods and
  `eval()`; its `half()` points to `export(half=True)`. `OnnxModel` raises a
  `LofopError` explaining how to choose its device or precision instead.
- **Real-time options on `predict()` and `track()`**: `show=True` (an OpenCV
  window; `q`, `Esc` or closing it ends the stream), `classes=` (names or
  indices) and `vid_stride=` (every n-th frame of a video, stream or camera;
  skipped frames are grabbed, not decoded). The digit string `"0"` opens
  webcam 0. New torch-free `lofop.runtime.display.Viewer`; without OpenCV's
  GUI build `show=True` raises a `LofopError` naming `opencv-python`.
- `Results.show()` (Pillow's image viewer) and
  `Results.save_crop(save_dir="runs/crops")`, which writes each detection to
  `<save_dir>/<class>/<stem>.jpg` without overwriting.
- **`lofop predict` CLI upgrade** (audit A19). `--model` takes a variant name,
  config, `.pt` or `.onnx`. `--source` takes several images, folders, videos,
  a webcam index or RTSP/HTTP streams. New options: `--conf`, `--classes`,
  `--vid-stride`, `--save`, `--save-dir` and `--show`. Results stream as they
  arrive, and Ctrl+C stops cleanly. An `.onnx` model runs without PyTorch and
  refuses `--checkpoint` / `--num-classes`. `--config` and `--score-threshold`
  remain as aliases.
- **Video decoding is exercised in CI** (audit A26): `tests/sdk/test_realtime.py`
  writes real MP4 files with OpenCV and decodes them through `predict()` (all
  frames and strided), the ONNX runtime and the CLI. Camera and RTSP sources
  and the display window are covered with stand-ins.

- **Dataset hub** (`lofop.data.hub`, torch-free). `DATASETS` registers
  `coco`, `coco128`, `objects365` and `voc` from
  `lofop/configs/data/*.yaml`; `DATASETS.register(...)` adds your own.
  `download_dataset(name, root="~/.cache/lofop/datasets", splits=("train",
  "val"))` downloads with HTTP range resume (a `.part` file survives an
  interrupted run), retries with backoff, logs progress, verifies optional
  md5/sha256, extracts zip and tar archives with path-traversal checks, and
  converts VOC and Objects365 to COCO JSON. `$LOFOP_DATASETS_DIR` changes
  the root and `mirror=` replaces the download host.
- **Hub names wherever data is read**: `train(data="coco128")`,
  `evaluate("coco")`, `preview_batch(data="coco128")` and the CLI accept a
  name. `coco128` downloads on first use (270 MB); the large datasets ask
  you to run `lofop dataset download --name <name>` first. Training
  configs may say `data: {dataset: coco}`.
- **`lofop dataset list` and `lofop dataset download --name coco`**
  (`--splits`, `--root`, `--mirror`, `--keep-archives`, `--retries`,
  `--force`). `lofop evaluate --data coco --split val` evaluates on a hub
  dataset or YAML spec; `--format` / `--source` remain.
- **NMS-free instance segmentation: `LofopDETRSegment`** (`lf-detr-seg`,
  `lf-detr-s-seg`, `lf-detr-ex-seg`; also `lfdetr-seg`). LF-DETR's decoder
  queries predict mask coefficients with a small MLP, combined with a
  `StencilHead` prototype map. The mask loss uses the set matcher's
  assignments. Exports are query graphs with `boxes`, `scores`,
  `query_index`, `coefficients` and `prototypes`; `lofop.runtime` assembles
  the masks, and the C++ SDK reads the boxes.
- **`export(..., nms_free=True)`** asserts the exported graph needs no NMS
  (LF-DETR, LofopQuery, RT-DETR and RF-DETR) and raises `LofopError` for a
  dense model; `nms_free=False` refuses an NMS-free model.
- **Contrastive denoising (CDN) training for LumenHead and SlateHead**
  (`lofop.models.denoising`). Noised copies of the ground truth, positive
  and negative groups, are decoded alongside the matching queries behind an
  attention mask and supervised directly (`dn_cls`, `dn_box`, `dn_giou`).
  Options: `denoising_queries`, `denoising_box_noise`,
  `denoising_label_noise`. Training-only: predictions, exports and
  inference speed are unchanged.
- `StencilHead(dense_coefficients=False)` and `StencilHead.prototypes()`;
  `lofop.deploy.postprocess.slot_order`; `lofop.models.DecoderOutputs`.
- **The C++ SDK reads the model's own class names and input size** (audit
  A24), so C++ inference is as zero-config as `lofop.runtime.Detector`:
  - `Engine::class_names()` (default empty); the ONNX Runtime engine reads
    the `lofop.class_names` metadata the exporter stores. `Detector` uses
    them when `Options::class_names` is empty (an explicit list still
    wins); `Detector::class_names()` reports the names in effect.
  - `Options::image_size = 0` now means: the graph's fixed input shape,
    else its `lofop.image_size` metadata (dynamic-shape exports), else 640
    -- the precedence `lofop.runtime.Detector` already used.
  - `lofop::parse_json_string_list` / `lofop::parse_json_positive_int`
    (`cpp/src/metadata.cpp`): dependency-free readers for the JSON values
    `json.dumps` writes, `\uXXXX` escapes and surrogate pairs decoded to
    UTF-8. Compiled with or without ONNX Runtime.
  - C ABI: `lofop_detector_num_classes` and `lofop_detector_class_name`.
  - `lofop_parity_dump` prints each detection's resolved name; the
    cross-language parity test exports a model with non-ASCII, spaced class
    names and asserts C++ returns the same names as Python, and that a
    dynamic-shape export runs at its stored `image_size` in C++.
- `lofop.training.EVAL_SCORE_THRESHOLD` (0.05) and
  `lofop.training.evaluation_threshold(model)`, a context manager that lowers
  a model's threshold for the duration of an evaluation and restores it.
- `tests/test_threshold_parity.py`: the boundary and default on every path.
- **LF-DETR, LOFOP's native NMS-free transformer family** (`lf-detr-n`,
  `lf-detr-s`, `lf-detr-ex`; also `lfdetr-*` / `LF-DETR-*`), in
  `lofop/models/lf_detr.py` with configs `lofop/configs/lofop-detect/lf-detr-*.yaml`.
  - `backbone/LumenNet`: convolutional stages at fine strides, transformer
    stages (`LumenBlock`: depthwise-conv position signal, self-attention,
    MLP) at stride 32 (`n`, `s`) or strides 16 and 32 (`ex`).
  - `neck/LumenEncoder`: a transformer encoder with 2-D sine positions over
    the stride-32 tokens, then top-down and bottom-up convolutional fusion.
  - `head/LumenHead`: encoder-side query selection (every pyramid location
    proposes an anchor-relative box and class score; the best 300 seed the
    decoder) and decoder layers that refine each box in logit space.
  - `model/LFDETR`, a `LofopQuery`: one-to-one matched focal + L1 + GIoU
    losses on the selected proposals and every decoder layer; `predict`
    thresholds and sorts with no suppression.
  - Attention is plain MatMul/Softmax (`lofop.models.lf_detr.Attention`), so
    the network exports with symbolic token counts to every target.
  - 2.22M / 6.16M / 23.86M parameters at 80 classes; measured CPU latency
    at 640 px (fused, 4 threads) 130 / 230 / 845 ms.
- **NMS-free export and decoding** (LF-DETR and `lofop-q-*`).
  - `QueryExportWrapper`: `boxes` (B, Q, 4) xyxy input pixels and `scores`
    (B, Q, C) per query slot, contract `output_format: query`,
    `preprocess: letterbox`. LF-DETR graphs add `query_index`, the selected
    pyramid locations.
  - Export verification replays the runtime's query selection
    (`ExportModule.reference`): it first checks that the selection is a valid
    top-k under torch's own scores (within 1e-3 logits, no repeats), then
    compares every output. Near-tied proposals that rank differently in ONNX
    Runtime and PyTorch no longer fail verification, and a genuinely wrong
    selection still does.
  - Torch-free decoding: `lofop.deploy.postprocess.select_slots` (each slot's
    best class, threshold, stable sort, cap; no NMS), used by
    `lofop.runtime.Detector` for letterboxed query graphs.
  - C++ SDK: `lofop::Decoding {Auto, Nms, NmsFree}` in `Options` (`decoding`
    in the C ABI's `lofop_options`, 0 = auto), `Engine::output_format()`, and
    `Detector::nms_free()`. The ONNX Runtime engine reads
    `lofop.output_format` from the graph, so LF-DETR exports decode without
    NMS automatically.
  - `tests/test_cross_path_parity.py` requires PyTorch, the Python runtime
    and the C++ SDK to return the same LF-DETR detections (measured: boxes
    2.3e-5 px, scores 8e-8 apart).
- `lofop.list_models()` gains an `lf-detr` family.
- **Apache-2.0 RT-DETR and RF-DETR behind `LOFOP(...)`** (`lofop/models/adapters.py`).
  - RT-DETR through `transformers`: `rtdetr-l`, `rtdetr-x`, `rtdetr-v2-s`,
    `rtdetr-v2-m`, `rtdetr-v2-l` (plus `rtdetr-r18/r34/r50/r101` and
    `rtdetr-v2-x`). `rtdetr-l`/`-x` load the `PekingU/rtdetr_r50vd` /
    `rtdetr_r101vd` checkpoints, the transformers releases closest in size
    and accuracy to the paper's L/X models. `weights=` loads a fine-tuned
    checkpoint instead.
  - RF-DETR through `rfdetr`: `rfdetr-nano`, `-small`, `-medium`, `-large`
    and `rfdetr-seg-nano`, `-small`, `-medium`, `-large`.
  - Both support `predict` (including `stream`, `save`, per-class `conf`),
    `track` and `export`, and return the unified `Results` (`boxes`,
    `scores`, `labels`, `names`, `masks`, `speed`, `plot`, `save`,
    `to_supervision`).
  - **Licence guardrail.** The rfdetr[plus] models (`rfdetr-atto`, `-femto`,
    `-pico`, `-xl`, `-2xl`) are under Roboflow's Platform Model License, so
    they are refused with a `ModelError` that names the Apache-2.0
    alternatives. The check runs on the name before any model library is
    imported, again on the rfdetr class, and again on the licence the
    loaded model reports.
  - Exports run on the torch-free runtime. An RT-DETR export goes through
    LOFOP's own exporters; an RF-DETR export uses rfdetr's exporters (ONNX,
    TensorRT, OpenVINO, LiteRT) and gets LOFOP's metadata added. Verified
    with a real (randomly initialised) RF-DETR Nano and Seg-Nano: the
    runtime reproduces the PyTorch boxes, scores and masks.
- **Two-pillar model names** (`lofop/zoo.py`, torch-free).
  - Detection: `lofop-n`, `lofop-s`, `lofop-m`, `lofop-ex`.
  - Segmentation: `lofop-seg` (alias `lofop-n-seg`), `lofop-s-seg`,
    `lofop-ex-seg`.
  - Pose: `lofop-pos` / `lofop-pose` (alias `lofop-n-pose`), `lofop-s-pose`,
    `lofop-ex-pose`.
  - Every `lofop-detect-*` name and short form (`s`, `n-seg`) still works.
  - `LOFOP("lofop-n.pt")` / `LOFOP("lofop-n.onnx")` load the file when it
    exists. Otherwise they build the variant from its config and log that
    its weights are untrained.
  - `lofop.list_models()` lists every accepted name. `LOFOP()` now defaults
    to `lofop-s`.
- **Segmentation and pose export (audit finding A11).**
  - ONNX graphs for `lofop-seg` add `coefficients` and `prototypes`
    outputs; graphs for `lofop-pos` add decoded `keypoints`.
  - The torch-free runtime builds masks and skeletons for the detections NMS
    keeps, so `LOFOP("seg.onnx")` returns `Results.masks` and
    `LOFOP("pose.onnx")` returns `Results.keypoints`.
  - Measured against PyTorch: masks identical pixel for pixel, keypoints and
    boxes within 3e-5 px.
  - The NMS-free `q-*` variants still cannot be exported.
- **New exporters in the `EXPORTERS` registry.**
  - `openvino`: IR from the verified ONNX graph, with FP16 weights via
    `half`.
  - `litert` (alias `tflite`): through `litert-torch` (formerly
    `ai-edge-torch`).
  - `torchscript`: traced and checked against the eager model; LibTorch C++
    can load it.
  - Formats are also inferred from the suffixes `.xml`, `.tflite` and
    `.torchscript`.
- **Self-describing exports.** Every export records `class_names`,
  `image_size`, `task`, `version` and a preprocessing/output contract:
  - in ONNX `metadata_props`;
  - in OpenVINO `rt_info`;
  - in a TorchScript `lofop.json` extra file;
  - in a `<name>.lofop.json` file next to a LiteRT model.

  The runtime reads the contract, so one `OnnxModel` serves LOFOP dense
  graphs (letterbox + NMS) and DETR query graphs (stretch resize + top-k),
  including the export's own detection cap.
- Torch-free helpers in `lofop.deploy.postprocess`: `select_dense`,
  `assemble_masks`, `unletterbox_keypoints` and `postprocess_query`.
  `lofop.runtime.detector.stretch_image` matches torch's bilinear resize to
  1e-7.
- `lofop.deploy.exporters.prepare_export` resolves `export()` arguments the
  same way for every model family.
- `Detector(..., class_names=[...])` sizes the head from the names when
  `num_classes` is not given.
- **`LOFOP(...)`, one entry point for every model.** It is exported lazily
  from `lofop`, so `import lofop` stays torch-free.
  - A variant name, config, or `.pt` checkpoint returns a PyTorch `Detector`.
  - An exported `.onnx` file returns an `OnnxModel` on the torch-free
    runtime. A subprocess test with torch blocked shows this path never
    imports PyTorch.
  - Both are `LOFOP` instances and share one `predict`/`track`
    implementation.
  - A TensorRT `.engine` path raises an error that points to ONNX Runtime's
    TensorRT provider.
- **`Results`**: one result type for PyTorch, ONNX and tracking output, in
  the torch-free `lofop.deploy.postprocess`. `Detections` is now an alias,
  and the existing fields are unchanged.
  - New fields: `class_names`, `orig_shape`, `speed` (`preprocess_ms`,
    `inference_ms`, `postprocess_ms`, measured on both paths), `orig_img` and
    `source`.
  - New helpers: `names`, `xyxy`, `confidence`, `class_id` (numpy views),
    `select`, `filter_by_class`, `to_dict`, `to_json`, `plot` and `save`.
  - `to_supervision()` now carries class names.
- `predict` changes:
  - `stream=True` returns a lazy generator.
  - New sources: folders, glob patterns, videos and stream URLs (via OpenCV
    when installed), HWC arrays, and N-image batch tensors, which now give N
    results. Previously a batch tensor silently gave one.
  - Per-class thresholds: `conf={"person": 0.5}` or `conf={0: 0.5}`, with
    `conf=0.3` as the single-threshold form.
  - `model(source)` is the same as `model.predict(source)`.
  - Source expansion is `lofop.runtime.sources.iter_sources`.
- Self-describing checkpoints. `Detector.save()`, `Detector.train()` and
  `lofop train` now store the model config, class names and image size next
  to the weights. `LOFOP("best.pt")` / `Detector.load("best.pt")` rebuild
  the model from the file alone. New `Trainer(checkpoint_extra=...)`.
- `TrainConfig`: a typed dataclass of every training option, with defaults
  that a test keeps equal to `Trainer`'s.
  - `train()` takes a `TrainConfig`, flat keywords, or both.
  - Aliases: `imgsz`, `batch`, `project`.
  - New `data=` argument: a `Dataset`, or a `data:` mapping / YAML, as in
    training configs.
- `train()` adopts the dataset's class names when the model still has
  placeholder names. A dataset with more classes than the head now fails up
  front with a `ModelError`, instead of an `IndexError` mid-epoch.
- `add_callback(event, fn)` on every model. Each model has its own event
  bus, which forwards to `lofop.EVENTS`, so run tracking and TensorBoard
  still see every model. Prediction emits `predict.start`,
  `predict.result` and `predict.end`.
- **`EXPORTERS` registry** (`lofop.registries`), with `Exporter` and
  `ExportConfig` in the torch-free `lofop.deploy.exporters`.
  - Built-in formats: `onnx` and `tensorrt` (alias `engine`). Plugins
    register more, such as OpenVINO or LiteRT.
  - New signature: `Detector.export(path=None, *, format=None, half=None,
    int8=None, dynamic=None, config=None, **kwargs)`. An option a format
    cannot honour is rejected before any work starts, and the error names
    the formats that can.
  - The CLI's `export --format` lists the registered formats.
- ONNX exports store `class_names` and `image_size` in the file's metadata
  (`export_onnx(metadata=...)`). `lofop.runtime.Detector` reads them, so
  exported models name their detections without setup.
- `lofop.runtime.Detector.predict_results()` returns `Results`. Its
  `predict()` also accepts PIL images and HWC uint8 arrays.
- `OnnxModel.summary()` lists the graph's inputs, outputs, parameter count,
  opset and file size.
- **LOFOP-Detect v2 architecture**, now the default for `n`, `s`, `ex`,
  `mb-n`, `mb-s` and the seg/pose variants:
  - `backbone/RidgeNetV2`: a 4x4 patchify stem, Fused-MBConv stages at
    strides 4/8 and NeXt-block stages (7x7 depthwise, layer scale) at
    strides 16/32, with structured geometric widths.
  - `backbone/SwiftNetV2`: channel-split shuffle units (shuffle exported as
    one ONNX `Gather`) and hard-swish inverted residuals with hard
    squeeze-excite, for the `mb-*` edge variants.
  - `neck/DeltaFusionV2`: SPPF on C5, `PulseAttention` on stride 32, and
    BiFPN-style learnable normalized fusion weights.
  - `ApexHead(reg_max=16)`: decoupled classification and regression towers
    (`cls_width`, `reg_width`) and distribution-based box regression.
    `reg_max=0`, the default, is the v1 head with unchanged state-dict keys.
  - `lofop.models.ciou_loss` and `lofop.models.dfl_loss`. `LofopDetect`
    takes `box_loss="giou"|"ciou"` and `dfl_weight`, and reports a `dfl`
    term when the head regresses distributions.
- New variant **`m`** (`lofop-detect-m`, 11.0M parameters). The family is
  `mb-n` 0.91M, `mb-s` 3.46M, `n` 1.79M, `s` 5.12M, `m` 11.00M and `ex`
  21.69M.
- `LofopDetect.fuse()`, `LofopQueryDetect.fuse()` and `Detector.fuse()` fold
  Conv2d + BatchNorm2d pairs (and the NeXt layer scale) in place for
  deployment. Helpers: `lofop.models.fuse_conv_bn` and `fuse_modules`.
- `Trainer` scaling options, all settable from a config's `training:`
  section:
  - `grad_accum_steps` for gradient accumulation. A short final group is
    scaled by its own size, and the scheduler counts optimizer steps.
  - Multi-GPU DDP under `torchrun`: a `DistributedSampler`, evaluation and
    checkpoints on rank 0, and the early-stopping metric broadcast to every
    rank.
  - `sync_batchnorm`: SyncBatchNorm on multi-GPU CUDA, reverted when `fit()`
    returns.
  - `close_mosaic_epochs`, which turns mosaic off for the final epochs and
    emits a `train.close_mosaic` event.
  - `find_unused_parameters`.
- `configs/train/coco.yaml`, a COCO recipe for one GPU or `torchrun`.
- `python -m lofop` runs the CLI, so `torchrun -m lofop train ...` works.
- `Detector.summary(input_size=None, depth=2)`: prints and returns a
  Keras-style table of the model's submodules (class, output shapes,
  parameters, trainable/frozen) from one dummy pass on the detector's
  device. The footer gives total, trainable and non-trainable parameters,
  estimated GFLOPs, and weight size at FP32 and INT8. The pass goes through
  `predict`, so segmentation and pose heads are included. The structured
  form is `lofop.utils.summarize_model` / `ModelSummary`.
- `Detector.preview_batch(...)`: validates a dataset (warning on any issue),
  builds the same `DetectionTorchDataset` that `train()` would, and renders
  one augmented batch with its ground-truth boxes and class names (masks
  and keypoints for task variants) as an image grid.
- `Detector.predict(..., save=True, save_dir="runs/predict", show_labels=True,
  show_conf=True)`: draws results (boxes, captions, masks, keypoints) onto
  copies of the original images and writes them without ever overwriting a
  file. The path is returned as the new `Detections.save_path` field.
  Calls without `save=True` behave exactly as before.
- `lofop.data.draw_masks`, `draw_keypoints` and `tile_images`;
  `draw_boxes(show_labels=...)`; `lofop.training.tensor_to_image` (the
  inverse of `image_to_tensor`, NumPy-free).
- `count_flops` takes `(height, width)` sizes and a `forward=` callable, and
  builds its dummy input on the model's device (it was always created on
  the CPU, which failed for CUDA models).
- `lofop.ops.letterbox_geometry`, `nonempty_boxes` and `DEFAULT_PAD_VALUE`;
  `lofop.training.torch_data.letterbox_image` / `letterbox_tensor`;
  `lofop.runtime.Detector(pad_value=...)`.
- `cpp/tests/parity_dump.cpp` (`lofop_parity_dump`, built with ONNX
  Runtime), driven by the cross-path parity test.
- `lofop.core.DependencyError` (a `LofopError` and an `ImportError`) and
  `missing_dependency()`, the standard missing-extra error.
- `scripts/check_version_sync.py` also checks `cpp/CMakeLists.txt` and
  `lofop::kVersion`, so the C++ SDK version cannot drift again.
- `lofop.ops.class_offset_boxes`, the shared class-separation shift (usable
  to make `soft_nms` class-aware).

### Changed
- **`LOFOP("lofop-n.pt")` and `LOFOP("lofop-n.onnx")` load hub weights** when
  no such file exists locally (see Added): they used to build an untrained
  `lofop-n` with a warning (`.pt`) or route `.onnx` to the PyTorch model. A
  variant that is not uploaded yet raises `LofopError`; `LOFOP("lofop-n")`
  still builds an untrained model. `.onnx` names now always open on the
  torch-free runtime.
- The audit reports moved from the repository root to `docs/audits/`.
- **v2 LOFOP-Detect configs** (`lofop-n` ... `lofop-ex`, `-seg`, `-pos`) now
  train with `neck.rep: true` and `assigner/TaskAlignedAssigner`
  (`soft_labels: false`). Until `fuse()` the RepConv branches add parameters
  (`lofop-n`: 1,811,423 while training, 1,785,183 merged); exports and fused
  models carry none of them. v1 configs keep `DynamicTopKAssigner`.
  On the fixed benchmark (`benchmarks/quality_benchmark.py`, 30 CPU epochs,
  paired runs against 1.3.0 at 1 and 4 threads): mAP@50 0.913 / 0.923 ->
  0.942 / 0.944 and best F1 0.894 / 0.904 -> 0.898 / 0.909; mAP@50:95
  moved 0.694 -> 0.706 at 1 thread and 0.728 -> 0.687 at 4 threads (1.3.0
  alone spans 0.694-0.728 across thread counts on this small benchmark, so
  that metric shows no clear change either way). Scores run higher: the best-F1
  threshold rises from 0.70 to 0.80-0.85, and at `conf=0.25` there are about
  2.2 false positives per image instead of 0.7-0.9 (with higher recall).
  Raise `conf` when precision matters. COCO has not been measured.
- ONNX export merges RepConv branches on a copy of the model, so the
  exported graph has the same operators as a plain model and the model you
  hold stays trainable. `fuse()` merges them in place.
- `summary()` output changed layout (see Added): the old `Input:` /
  `Trainable` text lines are gone, and output shapes print `None` for the
  batch dimension. `Detector.summary()` gains `ascii=`.
- README, SDK_BOOK, MANUAL and the docs use the current SDK throughout:
  canonical names (`lofop-s`, `lofop-seg`, ...), `LOFOP(...)` and `data=`.
  Benchmark tables label models with their canonical names.
- `write_new_image` moved to `lofop.deploy.postprocess`. `lofop.api` still
  exports it.
- `lofop predict`: `--num-classes` and `--size` default to the model's own.

- `lf-detr-*` and `lofop-q-*` configs now train with denoising queries
  (200 and 100), so their loss dicts gain `dn_cls`, `dn_box` and `dn_giou`.
  Older checkpoints load unchanged; the denoising weights (7.8k parameters
  for `lf-detr-n`) are dropped from exports.
- `coco128` is built from the official COCO annotations and images (the
  first 128 train2017 images by id), not from a third-party archive.
- `Detector.evaluate(val_data, batch_size=8, split="val")` accepts a hub
  name, YAML path or data mapping as well as a `Dataset`.
- **One confidence rule everywhere: default 0.25, kept when `score >=
  threshold`** (audits A21, A27).
  - The PyTorch dense detector (`LofopDetect`, and the shipped
    `base.yaml` / `base-v1.yaml` configs every `lofop-detect-*` variant
    inherits) defaulted to 0.05 while `lofop.runtime` and the C++ SDK used
    0.25, so the same model returned more boxes in Python than once
    exported. All three now default to 0.25. Set
    `detector.model.score_threshold` (or pass `conf=`) for the old behaviour.
  - The decode kernels (`decode_dense` and `soft_nms` in C++, CUDA and the
    Python fallbacks), `LofopDetect` / `LofopQuery` / `LFDETR.predict`,
    `postprocess_query` and the RF-DETR adapter kept scores strictly above
    the threshold, while the per-class filter kept scores equal to it. Every
    path now keeps a score equal to the threshold. Only a score exactly on
    the threshold changes outcome.
  - Evaluation is unaffected: `Trainer.evaluate` and `Detector.evaluate`
    score at `EVAL_SCORE_THRESHOLD` (0.05, the cut they used before), since
    mAP integrates over the low-confidence tail that the 0.25 inference
    default hides. Reported mAP is unchanged.
- Version 1.3.0 across `pyproject.toml`, `lofop/version.py`, the C++ SDK
  (`project(lofop VERSION ...)`, `lofop::kVersion`) and the docs (audit A25:
  the code reported 1.2.2 while the docs described 1.3 behaviour).
- **`lofop.ops.assignment.optimal_assignment` solves rectangular matrices
  directly** (shorter side as rows) instead of padding them square: O(n^2 m)
  for n <= m. Matching 3 objects to 300 queries drops from about 0.3 s per
  call to under a millisecond, which is what makes LF-DETR (and the
  `lofop-q-*` variants) practical to train; results stay exactly optimal
  (checked against brute force, ties included).
- `LofopQuery.predict` sorts with a stable sort, so equal scores keep slot
  order exactly as the runtimes do; `LofopQuery` accepts the head types in
  `_HEAD_TYPES` (`LFDETR` widens it to `LumenHead`).
- The `lofop-q-*` variants are now exportable (previously `export` raised).
- **`pip install lofop` installs the whole framework.** The default install
  now includes `torch`, `torchvision`, `onnx`, `onnxruntime`,
  `opencv-python-headless`, `numpy`, `transformers` and `rfdetr`.
  - Optional extras: `edge` (TensorRT, OpenVINO, LiteRT), `tensorrt`,
    `openvino`, `litert`, `tensorboard`, `supervision`, `dev`.
  - The `models`, `deploy` and `tracking` extras still exist but are empty,
    so existing install commands keep working.
  - Imports stay lazy: `import lofop` and `LOFOP("model.onnx")` never load
    torch, transformers or rfdetr. A subprocess test enforces this.
- **Python 3.10 or newer is required** (rfdetr needs it; Python 3.9 has been
  end-of-life since October 2025). CI now tests 3.10, 3.11, 3.12 and 3.13.
  This replaces the 3.9 job, which could no longer start on GitHub's runners
  (audit finding A23).
- `runtime.Detector`/`OnnxModel` `max_detections` defaults to the cap stored
  in the export, else 300.
- ONNX export verification compares every graph output, not just boxes and
  scores.
- `Detector(num_classes=..., image_size=...)` now default to `None`. They
  still mean 80 classes and 640 px unless a checkpoint provides values.
- `lofop export --format onnx --fp16` now fails with a clear error. It used
  to ignore the flag silently, because FP16 applies to TensorRT only.
- **Migration: the default configs are now v2.** The LOFOP 1.2 models are
  frozen as `-v1` configs (`n-v1`, `s-v1`, `ex-v1`, `mb-n-v1`, `mb-s-v1`,
  `n-seg-v1`, ...; `base.yaml` became `base-v1.yaml`).
  - Checkpoints from 1.2 hold weights only, so they load with the `-v1` name:
    `Detector("s-v1", checkpoint="best.pt", num_classes=N)`.
  - `ex-seg` and `ex-pose` now use width 160, to match the v2 `ex` neck.
- **Training and PyTorch inference now letterbox**, with the same kernel as
  `lofop.runtime` and the C++ SDK. `DetectionTorchDataset` and
  `Detector.predict` used to stretch images to a square, so a model trained
  in Python saw different pixels when served by the runtime or the C++ SDK.
  Every path now feeds the network byte-identical input for the same image,
  and boxes, masks and keypoints move through the same geometry.
  `tests/test_cross_path_parity.py` (and a new `parity` CI job) runs one
  exported model through all three inference paths: boxes agree within
  3e-5 px, scores within 1e-7. *Migration:* checkpoints trained before this
  change learned stretched geometry; fine-tune or retrain them to recover
  full accuracy under letterboxing.
- `lofop.ops.letterbox` returns a float32 `array.array` instead of a Python
  `list` of 3 x size x size floats. It indexes and iterates like before,
  and `numpy.frombuffer` / `torch.frombuffer` view it without a copy.
  Code that compared the result to a `list` with `==` must wrap it in
  `list(...)`.

### Fixed
- **Fused models could not be reloaded or safely retrained** (audit A31).
  `LOFOP("lofop-n").fuse().save("m.pt")` wrote weights without batch-norm or
  RepConv branch keys, and `LOFOP("m.pt")` failed with a raw `RuntimeError`.
  Checkpoints now record `fused`, and loading fuses the rebuilt model first;
  fused checkpoints written before this are recognised by their keys.
  `train()` on a fused model raises a `LofopError` (the `Trainer` a
  `ValueError`) instead of silently training without batch-norms. A
  checkpoint that fits no architecture raises `ModelError`. New helper
  `lofop.models.blocks.has_folded`. Tests: `tests/sdk/test_fused_checkpoints.py`.
- **EXIF orientation was ignored** (audit A12). A phone photo tagged "rotate
  90°" was predicted sideways. `lofop.runtime.Image.load`, `predict()`,
  plots, crops, the YOLO reader and dataset previews now apply the tag. For
  training images, the annotation's recorded width x height decides, so
  datasets labelled on the stored pixels keep working. New torch-free module
  `lofop.data.orientation` (`open_image`, `open_sample_image`,
  `oriented_size`). The C++ SDK reads PPM / PGM (no EXIF); `stb_image` builds
  ignore the tag as before. Tests: `tests/data/test_orientation.py`.
- **Scheduler tests stepped the scheduler before the optimizer** (audit A14),
  which PyTorch warns skips the first learning rate. The tests now step in
  training order, and pytest turns that warning into an error.

- **The quality benchmark scored detections at the deployment threshold**
  (audit A29). `benchmarks/quality_benchmark.py` collected predictions at
  0.25 after 1.3.0 raised the default, so its mAP was not comparable with
  `evaluate()`. `_collect_predictions` now runs under
  `lofop.training.evaluation_threshold` (0.05), restoring the model's
  threshold afterwards. Regression test: `tests/utils/test_quality_benchmark.py`.
- **The C++ SDK silently mis-decoded RT-DETR / RF-DETR exports** (audit A30):
  it returned no detections with exit code 0. The ONNX Runtime engine now
  reads `lofop.preprocess`, `lofop.box_format`, `lofop.box_units` and
  `lofop.score_kind` at load time and throws `lofop::Error` (NULL plus
  `lofop_last_error()` in the C ABI) for any contract it cannot decode:
  stretch preprocessing, `cxcywh` boxes, normalised units or logits. The
  message names the reason and points to `lofop.runtime`. Graphs that state
  none of these entries load as before. New: `lofop::ModelContract`,
  `lofop::parse_model_contract`, `lofop::unsupported_contract`,
  `lofop::parse_json_object_string`. Tested in `cpp/tests/test_lofop.cpp`
  and end-to-end in `tests/test_cross_path_parity.py`.

- **Mask assembly was far too slow at full resolution.** `assemble_masks`
  and the query decoder in `lofop.deploy.postprocess` resampled prototypes
  with one three-operand `einsum`, which NumPy evaluates in
  O(K·Y·X·h·w): 300 masks at 640x480 took minutes. A two-step matmul
  (`_resample`, float64) gives the same masks (max difference 9e-13) in
  0.3 s. This affected the dense `-seg` runtime as well.
- **`configs/train/coco.yaml` could not train**: COCO keeps train and val
  images in separate folders, but the recipe had one `image_root`. It now
  reads `dataset: coco`, and training configs accept per-split
  `train_image_root` / `val_image_root`.
- **A token for a download followed the redirect to storage.** `download_file`
  (`lofop.data.hub`) kept the `Authorization` header when a server redirected
  to another host, as model hubs do for every large file: the token leaked to
  the storage host, which can also reject the request. The header now stays
  on the original host.
- **ONNX export left a stray `<name>.onnx.data` file.** The `torch.export`
  exporter (new in this release) wrote weights to a side file, then LOFOP
  rewrote the graph with its metadata inline, leaving an unused copy of the
  weights next to it. The graph is now written self-contained.
- DDP training reduced gradients outside the `DistributedDataParallel`
  forward: the trainer called `model.module.compute_losses` directly, which
  bypasses DDP's per-step bookkeeping, so gradient synchronization was not
  guaranteed. The loss now runs through the wrapped module.
- Letterbox parity is now exact rather than approximate. The Python
  fallback computed the scale in float64 where the C++ kernel uses float32,
  so some sizes got a different content extent: a 448x7 image at 416 px was
  7 px tall in Python and 6 px in C++. The fallbacks (a new vectorised NumPy
  one and the pure Python one) now repeat the kernel's arithmetic step for
  step and match it byte for byte. `unletterbox_boxes` likewise computes in
  float32 on every tier. Native builds (Python and CMake) disable
  fused multiply-add so ARM64 matches x86-64 exactly.
- `letterbox` is fast without the native library: about 28 ms for 1080p to
  640 px on the NumPy path (7 ms native), where the old list-based path
  allocated 1.2 million Python floats per image. `lofop.runtime` views the
  buffer with no per-element conversion.
- Detections that lie entirely in the letterbox padding map to zero-area
  boxes after clamping; `Detector.predict`, `lofop.runtime` and the C++ SDK
  now drop them instead of returning degenerate boxes.
- Class-aware NMS no longer misses duplicates of high class ids. Classes
  were separated by adding a fixed `1e7 * class_id` to box coordinates before
  the float32 NMS kernels, where float32 spacing reaches 16 px at class 14
  and 64 px at class 79. Same-class duplicates with IoU 0.82 then survived
  NMS for 39 of the 80 COCO class ids. Affected `LofopDetect.predict`
  (greedy and soft modes, including the seg/pose variants),
  `postprocess_dense`, `lofop.runtime.Detector`, and the C++ SDK. All paths
  now shift each class into a band sized to the boxes themselves, numbered
  by the class's rank among those present and computed in float64, and the
  paths hand the kernel bit-identical coordinates.
- `from lofop import Detector` (and `import lofop.models` /
  `lofop.training`) without PyTorch now raises `DependencyError` naming
  `pip install "lofop[models]"` and pointing at the torch-free
  `lofop.runtime.Detector`, instead of a bare `ModuleNotFoundError`.
- The C++ SDK reported version 1.2.1 (`lofop_version()`, CMake project);
  it now matches the package at 1.2.2.
- The numpy-blocking dependency-hygiene test used the
  `find_module`/`load_module` import protocol, which Python 3.12 dropped, so
  it failed on 3.12+. It now uses a `find_spec` finder.

### Removed
- `lofop.ops.boxes.CLASS_OFFSET`. A fixed offset cannot be precise in
  float32; use `class_offset_boxes` instead.

## [1.2.2] - 2026-09-15

### Added
- NMS-free detection: `lofop-detect-{q-n,q-s}` variants (`model/LofopQuery`
  + `head/SlateHead`). A fixed slate of query slots is matched one-to-one
  with ground truth during training (`PivotMatcher`), so inference emits at
  most one box per object and runs **no suppression pass at all** -- no IoU
  loop, no score decay, no peak test.
- Tracking: `lofop.tracking` -- `MotionEstimator` (constant-velocity Kalman
  filter over `[cx, cy, w, h]` and velocities, written from the estimator
  equations), IoU association built on LOFOP's native C++/CUDA kernel, and
  `LofopTracker`, a confidence-tiered tracker with track lifecycle
  management. Exposed through `Detector.track()`.
- Ops: `lofop.ops.assignment` -- exact `optimal_assignment` (shortest
  augmenting path) and `greedy_assignment`, in pure Python with no scipy.
- Backbone: `backbone/SwiftNet`, an inverted-residual edge backbone with
  squeeze-excite on the deepest stages and ReLU6 for clean INT8
  quantisation. Variants `mb-n`, `mb-s`, and `mbq-n`.
- Ecosystem: `Detections.to_supervision()` and
  `lofop.tracking.from_supervision()` bridge to the supervision library
  through its public API; no supervision code is vendored.
- Data: `Detections.tracker_ids` carries persistent identities.
- Packaging: `lofop[tracking]` and `lofop[supervision]` extras. numpy,
  scipy and supervision are never imported at module scope, so a stock
  `pip install lofop` is unaffected; missing extras raise `LofopError`
  naming the exact install command.
- Project: a `NOTICE` file recording that LOFOP contains no third-party
  source, and `tests/test_dependency_hygiene.py`, which fails the build on
  a module-scope optional import, an undeclared extra, or a copyleft
  marker anywhere in the package.

### Changed
- ONNX/TensorRT export raises a clear error for the query variants; dense
  export is unchanged.
### Added
- C++ inference SDK (`cpp/`): `lofop::Detector`, `lofop::Image`,
  `lofop::Detection`, and a pluggable `lofop::Engine` (ONNX Runtime backend
  included), plus a flat C ABI (`lofop/lofop_c.h`) for Go/Rust/C#/Java
  bindings. Builds with CMake and any C++17 compiler; ONNX Runtime is a
  compile-time option, so the library and its tests build without it.
- Torch-free Python inference runtime (`lofop.runtime`): `Detector`,
  `Detection`, and `Image` mirroring the C++ types, running an exported
  `model.onnx` through ONNX Runtime with no PyTorch import.
- Shared image preprocessing (`lofop/csrc/preprocess.cpp`,
  `lofop.ops.letterbox` / `unletterbox_boxes`): aspect-preserving resize with
  padding and its exact inverse, defined once in C++ and bound by both
  runtimes, with a pure Python reference for compiler-free installs. Parity
  between kernel and reference is asserted to float32 epsilon in CI.
- CI: the C++ SDK is built and tested on Linux, Windows, and macOS.

### Changed
- The native ops library now compiles from multiple translation units
  (`box_ops.cpp` + `preprocess.cpp`); previously built libraries still load,
  as new symbols are bound behind `hasattr` guards.

## [1.2.1] - 2026-07-31

### Added
- Instance segmentation: `lofop-detect-{n,s,ex}-seg` variants
  (`model/LofopSegment` + the prototype-based `head/StencilHead`). Trains
  from COCO polygon annotations (or plain boxes as a fallback) through the
  same SDK/CLI, and `predict` attaches per-detection masks.
- Pose estimation: `lofop-detect-{n,s,ex}-pose` variants (`model/LofopPose`
  + the offset-based `head/VertexHead`, `num_keypoints` configurable).
  Trains from COCO keypoint annotations; `predict` attaches per-detection
  `(x, y, visibility)` keypoints.
- Data: `BoxAnnotation` optionally carries `segmentation` polygons and
  `keypoints`; the COCO adapter round-trips both. `DetectionTorchDataset`
  gains `include_masks` / `include_keypoints` targets.
- Ops: `soft_nms` (gaussian/linear score decay, C++ kernel + verified
  Python reference) and `decode_dense` (native dense best-class decode,
  zero-copy for numpy/tensor inputs); `postprocess_dense(soft=True)`
  enables Soft-NMS on the torch-free deployment path.
- Ops: optional CUDA tier (`build_native(cuda=True)`, needs nvcc) for
  pairwise IoU and dense decode on NVIDIA GPUs; `backend()` now reports
  `cuda`/`native`/`python`, always falling back cleanly.
- Inference: selectable duplicate-removal via `nms_mode` on every model and
  `Detector` -- `"greedy"` (default, unchanged), `"soft"` (Soft-NMS score
  decay), or `"free"` (NMS-free 3x3 peak selection: pure tensor math, no
  suppression loop).

### Changed
- ONNX export raises a clear error for segmentation/pose models (their
  export lands in a later release); detection export is unchanged.

## [1.1.3] - 2026-07-16

### Added
- MLOps: `lofop.mlops` local experiment tracking -- `with track(root):`
  records every training run (settings, environment, per-epoch history,
  best/final metrics, checkpoints) as plain JSON via the event bus, plus
  `lofop runs list/show/compare` CLI. Torch-free registry; no trainer
  changes; original implementation.
- Training: original strong-augmentation recipe (2x2 mosaic + color
  jitter, tensor-native, no external augmentation library) behind an
  opt-in `strong_augment` flag on `DetectionTorchDataset`,
  `Detector.train`, and the training config (`data.strong_augment`).
  Defaults unchanged: existing runs and benchmarks are unaffected.

## [1.1.2] - 2026-07-15

### Added
- CLI: `lofop predict` (image inference), `lofop evaluate` (dataset metrics),
  and `lofop doctor` (environment and backend diagnostics).
- Evaluation: F1 score, per-class precision/recall, and a class confusion
  matrix, exposed on `DetectionMetrics` (all backward-compatible defaults).
- Data: torch-free visualization (`draw_boxes`, `render_sample`,
  `visualize_dataset`) and the `lofop dataset show` command.
- Training: config-driven learning-rate schedulers (`warmup_cosine`,
  `warmup_linear`, `constant`, `step`), opt-in early stopping
  (`patience`/`min_delta`), and an optional `TensorBoardHook`.
- Benchmarking: CSV/JSON export (`render_csv`, `render_json`, `write_reports`)
  and a peak-memory column; `lofop benchmark --results-dir` and a consolidated
  `benchmarks/run_suite.py` runner.
- Deployment: dynamic-shape ONNX export (`export_onnx(..., dynamic=True)` /
  `lofop export --dynamic`) with symbolic batch/height/width axes, verified at
  two resolutions.
- Packaging: `tensorboard` optional-dependency extra; a version-sync check
  (`scripts/check_version_sync.py`) wired into CI.
- Testing: `pytest-cov` with a CI-enforced coverage floor (~90% measured).
- Project: CONTRIBUTING, SECURITY, CODE_OF_CONDUCT, issue/PR templates.

## [0.1.0]

### Added
- Core engine: registry/hub, YAML config (inheritance + interpolation), event
  bus, plugin manager, structured logging, typed exceptions.
- LOFOP-Detect anchor-free detector with `n`/`s`/`ex` variants.
- Native C++ box ops (IoU/NMS) with a pure-Python fallback, cross-platform.
- Data subsystem: COCO/YOLO/VOC adapters, conversion, validation, statistics.
- Training: AMP, EMA, checkpoints/resume, COCO-protocol evaluator, DDP path.
- Deployment: verified ONNX export, TensorRT (FP16/INT8), torch-free
  post-processing.
- Python SDK (`Detector`) and the `lofop` CLI.
- Packaging for PyPI (wheel/sdist) and AUR; CI and release workflows.

[Unreleased]: https://github.com/welldropp/LOFOP/compare/v1.3.4...HEAD
[1.3.4]: https://github.com/welldropp/LOFOP/compare/v1.3.3...v1.3.4
[1.3.3]: https://github.com/welldropp/LOFOP/compare/v1.3.2...v1.3.3
[1.3.2]: https://github.com/tedo001/LOFOP/compare/v1.3.1...v1.3.2
[1.3.1]: https://github.com/tedo001/LOFOP/compare/v1.3.0...v1.3.1
[1.3.0]: https://github.com/tedo001/LOFOP/compare/v1.2.2...v1.3.0
[1.2.2]: https://github.com/tedo001/LOFOP/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/tedo001/LOFOP/compare/v1.1.3...v1.2.1
[1.1.3]: https://github.com/tedo001/LOFOP/compare/v1.1.2...v1.1.3
[1.1.2]: https://github.com/tedo001/LOFOP/compare/v0.1.0...v1.1.2
[0.1.0]: https://github.com/tedo001/LOFOP/releases/tag/v0.1.0
