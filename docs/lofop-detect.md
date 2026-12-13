# LOFOP-Detect: Design Document

LOFOP-Detect is the flagship detector of the LOFOP framework. This document records every
architectural decision with its trade-offs. It is an original design; the sections below explain
each component on its own terms.

## 1. Design principles

Four principles shape the detector, each chosen for a concrete engineering reason:

1. **Attention only where it is cheap.** Self-attention cost is quadratic in token count, so LOFOP
   applies global attention only to the lowest-resolution feature map (stride 32) and uses
   convolutions for cross-scale fusion everywhere else. Attention buys image-level context exactly
   where tokens are fewest, at negligible cost.
2. **Quality-aware scoring.** Classification confidence and localization quality often disagree in
   dense detectors. The head has an explicit quality branch trained to predict IoU, and inference
   scores are the geometric mean of classification and quality, so confident boxes are also
   well-localized.
3. **Dense head + NMS, not query matching.** LOFOP keeps a dense prediction head and finishes with
   non-maximum suppression rather than a fixed set of learned queries. Recall is unbounded and the
   export graph stays simple and portable (see the head decision below).
4. **Prediction-aware training strategy.** Strong augmentation, EMA weights, cosine learning-rate
   decay, and dynamic label assignment carry much of the accuracy; these live in the training
   engine, not baked into the model.

## 2. Architecture

```
image (B,3,H,W)
  -> RidgeNetV2 / SwiftNetV2 backbone   C3 (H/8)   C4 (H/16)   C5 (H/32)
  -> DeltaFusionV2 neck                 P3 (H/8)   P4 (H/16)   P5 (H/32)
       [SPPF + attention on C5, learnable normalized fusion weights]
  -> ApexHead (decoupled, DFL)          per-level: class logits, ltrb distance
                                        distributions, quality logit
  -> decode + C++ batched NMS (inference)  /  DynamicTopKAssigner + losses (training)
```

Every block is a registry entry (`backbone/RidgeNetV2`, `neck/DeltaFusionV2`, `head/ApexHead`,
`model/LofopDetect`), so each is swappable from YAML without touching the others.

**v2 and v1.** LOFOP 1.3 makes the v2 blocks the default for every `n`/`s`/`m`/`ex`/`mb-*`
config (and the seg/pose variants built on them). The LOFOP 1.2 architecture is kept,
unchanged, under `-v1` names (`n-v1`, `s-v1`, `ex-v1`, `mb-n-v1`, `mb-s-v1`, `n-seg-v1`, ...),
so checkpoints trained on 1.2 still load. Those checkpoints hold weights only, so name the
architecture: `Detector("n-v1", checkpoint="best.pt", num_classes=N)`. Checkpoints written by
LOFOP 1.3 also record their config and class names, and `LOFOP("best.pt")` rebuilds them
directly. Sections 2.1-2.5 describe the
v1 components; section 2.6 describes what v2 changes.

### 2.1 Backbone: RidgeNet

**What:** a stem that downsamples 4x, then four stages of `RidgeBlock`s at strides 4/8/16/32.
A `RidgeBlock` is a residual inverted bottleneck: 7x7 depthwise convolution (spatial mixing) ->
pointwise expansion with SiLU (channel mixing) -> pointwise projection.

**Why it exists:** large depthwise kernels give small-object-friendly receptive fields at a
fraction of the FLOPs of dense 3x3 stacks, and the inverted-bottleneck shape is a strong
FLOPs/accuracy trade for CNNs.
**Advantages:** cheap large receptive field; exports cleanly (plain convs); width/depth scaling
gives a model family (`n`/`s`/`m`) from one implementation.
**Disadvantages:** depthwise convs have lower arithmetic intensity than dense convs, so GPU
utilization is lower at equal FLOPs; no pretrained weights yet (must train from scratch until
published checkpoints exist).
**Performance notes:** channels-last memory format and fused SiLU help on GPU; the 7x7 depthwise
is the layer to watch in TensorRT profiles.

### 2.2 Neck: DeltaFusion

**What:** 1x1 lateral projections bring C3/C4/C5 to one width. The stride-32 map passes through
`PulseAttention` -- single-head global self-attention over its (H/32 x W/32) tokens. Then a
top-down pass (nearest upsample + learnable softmax fusion gates) and a bottom-up pass (stride-2
conv + gates) produce P3/P4/P5.

**Why it exists:** small objects need fine resolution (P3) with semantic context from deeper
levels; large objects need P5 with global context. The two passes move information both ways; the
attention block injects image-level context where tokens are fewest.
**Advantages:** attention cost stays negligible as image area grows (it never touches the big
maps); learnable gates let training decide how much each direction contributes per level.
**Disadvantages:** two passes add latency over a single top-down FPN (~1.4x neck cost); global
attention on P5 still costs O(N^2) in tokens, noticeable above 1280px inputs.
**Performance notes:** at 640px, P5 is 20x20 = 400 tokens -- the attention is trivially cheap; the
upsample/concat traffic dominates, which is why gates use scalars, not per-pixel maps.

### 2.3 Head: ApexHead (anchor-free, quality-aware, NMS-based)

**What:** shared classification and regression towers (grouped-norm convs) applied to every
pyramid level; per location it predicts class logits, ltrb distances to box edges (softplus,
scaled by a learnable per-level scale and the stride), and a quality logit trained against the
IoU between the predicted box and its assigned ground truth. Inference score =
sqrt(sigmoid(cls) * sigmoid(quality)); decoding keeps top candidates per level and runs LOFOP's
native C++ class-aware NMS.

**Why anchor-free:** anchors add hyperparameters (sizes, ratios, per-dataset retuning) that
enterprise users should not have to own; point-based ltrb regression covers tiny-to-huge objects
through the pyramid itself.
**Why a dense head + NMS:** removing NMS via a fixed set of learned queries couples recall to the
query budget (dense scenes can exhaust it), converges slower, and produces export graphs (top-k
gather chains) that are harder to run on edge runtimes. A dense head plus LOFOP's
200x-accelerated native NMS keeps export trivially portable and recall unlimited.
**Advantages:** simple, robust, exportable; the quality branch closes the cls/loc mismatch that
plagues dense heads.
**Disadvantages:** NMS is a hyperparameter (IoU threshold) and a latency term; crowded same-class
scenes are the known weakness.
**Performance notes:** towers are shared across levels (parameter- and cache-friendly); decode
cost is dominated by NMS, which is exactly the op moved to C++.

### 2.4 Label assignment: DynamicTopKAssigner

**What:** for each ground-truth box, candidate locations are points inside the box that also lie
within a center-prior radius (2.5 strides of the box center). Candidates are ranked by a cost that
combines classification score and IoU of the *current* predictions; each GT takes its top-k
candidates, where k is derived per-GT from the sum of its top IoUs (few good candidates -> small
k). Conflicts resolve to the lowest-cost GT.

**Why it exists:** fixed geometric assignment (e.g. "center 3x3") wastes supervision on poorly
matching points and starves small objects. Prediction-aware dynamic assignment lets the model's
own quality decide which points train as positives, which measurably helps small objects.
**Advantages:** adapts to object size automatically; no per-dataset anchor tuning.
**Disadvantages:** assignment depends on predictions, so early training is noisier; the center
prior is a hyperparameter (2.5 strides).
**Performance notes:** cost matrices are (num_gt x num_points-in-prior), computed with no_grad;
negligible next to the forward pass.

#### TaskAlignedAssigner (v2 default)

v2 configs use `assigner/TaskAlignedAssigner` instead. Candidates are the locations inside each
box (optionally narrowed by `center_radius`, in strides); a box too small to contain any
location takes its nearest one. Each candidate is ranked by the alignment metric
`t = score^alpha * IoU^beta` (defaults `alpha=1`, `beta=6`, so localisation quality dominates),
and each box keeps its `top_k` (13) best. A location claimed by several boxes goes to the box it
overlaps most. `assign` returns `(assigned, iou_targets, alignment)`; with `soft_labels=True` the
classification target of a positive is `t / max_t * max_IoU` per box instead of 1.

The v2 configs set `soft_labels: false`: the IoU-quality branch already ties confidence to box
tightness, and soft targets measured about 0.03 mAP@50:95 lower on the fixed benchmark
(`benchmarks/quality_benchmark.py`). Assigners live in the `assigner` registry, so a config can
swap them with `assigner: {type: assigner/DynamicTopKAssigner}`.

### 2.5 Losses

- **Classification:** sigmoid focal loss (gamma=2, alpha=0.25) over all locations -- dense heads
  are extremely class-imbalanced and focal weighting is the standard, well-understood fix.
- **Box:** GIoU loss on positives -- scale-invariant (small boxes are not out-shouted by big
  ones) and supplies gradients even for non-overlapping predictions.
- **Quality:** BCE against the IoU of the predicted box with its assigned GT on positives, plus a
  gently weighted calibration term pushing background quality toward 0 (sigmoid^2-modulated BCE,
  weight 0.25; quality bias initialized low). Without it, background quality is unsupervised and
  the fused score `sqrt(cls * quality)` inflates weak classifications into false positives.
  Measured on the fixed benchmark (`benchmarks/quality_benchmark.py`): FP/image at conf 0.25
  cut 2.81 -> 1.22 with recall unchanged and mAP@50 +2.2 points. Full-weight background
  supervision was tried first and REJECTED: it cost ~4 mAP by letting thousands of easy negatives
  compete with the few positives for the quality branch's gradient budget.
- Total: `cls + 2.0 * giou + quality`, normalized by positive count (batch-averaged).

### 2.6 v2 architecture

#### RidgeNetV2 (`backbone/RidgeNetV2`, flagship)

**What:** a 4x4 stride-4 patchify stem (conv + BatchNorm), then four stages at strides
4/8/16/32. The two high-resolution stages use **Fused-MBConv** blocks: one dense 3x3 conv that
expands the channels, then a 1x1 projection, with a residual when shapes allow. The two deep
stages enter through a 2x2 stride-2 conv + BatchNorm and stack **NeXt blocks**: 7x7 depthwise
conv + BatchNorm -> 1x1 expand -> SiLU -> 1x1 project, scaled by a per-channel layer scale
(initialised at 1e-6) and added to the input. A NeXt block has one norm and one activation.
Stage widths follow a structured geometric rule, `round8(base_width * 2^i)`, so a variant is
named by `base_width` and `depths` alone.

**Why it exists:** at high resolution, depthwise convs are memory-bound and a dense 3x3 is
faster on real hardware at equal accuracy; at low resolution, channels are wide and large
depthwise kernels buy receptive field cheaply. Using each block where it is efficient beats one
block everywhere.
**Advantages:** faster early stages on GPUs and NPUs; few normalization/activation layers in the
deep stages; every BatchNorm folds into the conv before it (see `.fuse()` below).
**Disadvantages:** Fused-MBConv has more parameters per FLOP in early stages than a depthwise
block; the layer scale makes the deep stages train slowly in the first epochs.

#### SwiftNetV2 (`backbone/SwiftNetV2`, ultra-edge)

**What:** a 3x3 stride-2 stem, then two stages of **channel-split shuffle units** and two stages
of **hard inverted residuals**. A stride-1 shuffle unit splits the channels 50/50, passes one
half through untouched and the other through 1x1 -> 3x3 depthwise -> 1x1, concatenates the
halves and shuffles them so the next unit mixes both. A stride-2 unit runs a depthwise shortcut
and the main branch on the whole input. The shuffle is a fixed channel permutation applied with
`index_select` (a single ONNX `Gather`), not a reshape/transpose pair, so it exports with dynamic
batch and image size on every runtime tested. The deep stages are MobileNet-style inverted
residuals with hard-swish and a hard-sigmoid squeeze-excite; the early stages use ReLU6.

**Why it exists:** on the smallest devices memory traffic dominates. The split unit touches half
the channels per block, and hard activations are cheap and INT8-friendly.
**Disadvantages:** the narrow branches limit capacity, so `mb-*` trades accuracy for latency.

#### DeltaFusionV2 (`neck/DeltaFusionV2`)

**What:** C5 first passes through **SPPF** (1x1 reduce, three chained 5x5 max-pools, concatenate,
1x1 merge), which gives receptive fields of 5/9/13 at the cost of one pooling kernel, then
through `PulseAttention` as in v1. Fusion is BiFPN-style: every merge point combines its inputs
with learnable non-negative weights normalized as `w_i / (sum(w) + eps)`, followed by a 3x3
conv. P4 fuses three inputs (lateral C4, the top-down path and the bottom-up path from P3).

**Why:** normalized weights are cheaper than softmax gates and let training decide how much each
resolution contributes; SPPF is the cheapest way to widen the receptive field of the deepest
level.

With `rep: true` (the v2 default) the 3x3 refinement after every weighted fusion and the stride-2
bottom-up downsamples are `RepConv` blocks: a 3x3 Conv+BN, a parallel 1x1 Conv+BN and (when
shapes allow) an identity BN branch, summed before the activation. The extra branches give the
optimiser easier paths during training; `fuse()` folds all three into one 3x3 convolution, so
the deployed graph costs exactly what a plain 3x3 conv costs. The 1x1 lateral projections stay
plain `ConvNormAct`, because making them 3x3 would add compute that fusion cannot remove. The
dense branch keeps the `ConvNormAct` parameter names, so `rep: false` checkpoints load into a
`rep: true` model with silent (zero-gain) extra branches and identical outputs.

#### Decoupled distribution head and losses

`ApexHead(reg_max=16, cls_width=..., reg_width=...)` keeps separate classification and regression
towers (decoupled branches, each with its own width) and predicts each ltrb distance as a
**distribution** over `reg_max + 1` bins, in stride units. The distance is the distribution's
expectation, so the decoded output (pixels) is identical in form to v1 and the decode/NMS path is
unchanged. `reg_max=0` (the default) is the v1 head with exactly the v1 parameters and
state-dict keys.

Losses for v2 configs (`box_loss: ciou`):

- **CIoU** (`lofop.models.ciou_loss`): GIoU's overlap term plus a centre-distance penalty
  (squared centre distance over the squared diagonal of the enclosing box) and an aspect-ratio
  consistency term. The aspect-ratio weight is treated as a constant, so its gradient pushes
  only on `v`.
- **Distribution Focal Loss** (`lofop.models.dfl_loss`): the target distance falls between two
  bins; DFL is cross-entropy against both, weighted by proximity, which concentrates the
  distribution around the true edge. Targets are clamped just below `reg_max`.
- Total: `focal + box_weight * ciou + dfl_weight * dfl + quality` (`dfl` appears in the loss
  dictionary only when the head regresses distributions).

#### Deployment fusion: `.fuse()`

`LofopDetect.fuse()` (and `Detector.fuse()`) folds every `Conv2d + BatchNorm2d` pair in place, and
the NeXt layer scale into its projection conv, and merges every `RepConv` into a single 3x3
convolution. It switches the model to eval mode and returns it.
The fused model gives the same detections as the unfused one (tests check relative error
< 1e-4 on all six variants, v1 configs, seg and pose). Fuse before ONNX export for a smaller,
faster graph. ONNX export merges `RepConv` branches on a copy even without `.fuse()`, so the
exported graph never carries training-only branches. Group norms in the head are not folded.

## 3. Model family and config

Sizes are pure config -- same code, different widths/depths. Parameter counts measured at 80
classes:

| Variant | Backbone | Widths / depths | Neck / head width | Params |
|---|---|---|---|---|
| `lofop-mb-n` | SwiftNetV2 | 24/48/96/192, 1/3/3/1 | 64 | 0.91M |
| `lofop-mb-s` | SwiftNetV2 | 32/64/128/256, 2/4/4/2 | 96 | 3.46M |
| `lofop-n` | RidgeNetV2 | base 32, 1/2/3/1 | 64 | 1.79M |
| `lofop-s` | RidgeNetV2 | base 48, 1/2/3/2 | 96 | 5.12M |
| `lofop-m` | RidgeNetV2 | base 64, 2/3/6/2 | 128 | 11.00M |
| `lofop-ex` | RidgeNetV2 | base 80, 2/3/7/3 | 160 (3 head convs) | 21.69M |

The LOFOP 1.2 (v1) family stays available: `n-v1` 1.31M, `s-v1` 3.84M, `ex-v1` 20.12M,
`mb-n-v1` 0.89M, `mb-s-v1` 3.39M.

Exact counts per class-count via `benchmarks/bench_detect.py`. Counts are the deployed (fused) graph; while
training, the v2 neck's RepConv branches add a little (26,240 weights for `lofop-n`).

Configs live in `lofop/configs/lofop-detect/` and build through the registry:
`HUB.build(cfg.model)` returns a ready `LofopDetect`.

## 4. Training at scale

`Trainer` (and the `training:` section of a config) supports:

- **Gradient accumulation** -- `grad_accum_steps: N` runs N micro-batches per optimizer step;
  each micro-batch loss is divided by the size of its group (a short final group is scaled by
  its own size), so the step applies the mean gradient of `batch_size * N` images. The learning
  rate schedule counts optimizer steps, not micro-batches.
- **Multi-GPU DDP** -- launch the same command under `torchrun`; the trainer joins the process
  group (NCCL on CUDA, Gloo on CPU), shards data with a `DistributedSampler`, wraps the loss
  computation in `DistributedDataParallel` (so gradients are reduced through the DDP forward),
  skips gradient synchronization on non-final accumulation micro-batches, and evaluates and
  checkpoints on rank 0 only; the early-stopping metric is broadcast to every rank.
  `batch_size` is per process.
- **SyncBatchNorm** -- `sync_batchnorm: true` (default) converts BatchNorm to SyncBatchNorm under
  multi-GPU CUDA training, and converts it back when `fit()` returns, so the trained model fuses
  and exports like any other.
- **Close mosaic** -- `close_mosaic_epochs: K` sets the training set's mosaic probability to 0
  for the final K epochs, so the model finishes on images that look like inference inputs.

`configs/train/coco.yaml` is a ready COCO recipe (300 epochs, batch 16 x 4 accumulation,
mosaic closed for the last 15 epochs):

```bash
python -m lofop train --config configs/train/coco.yaml                         # one GPU
torchrun --nproc_per_node 8 -m lofop train --config configs/train/coco.yaml    # 8 GPUs
```

## 5. Pluggable alternative models

The registry makes any additional detector a plug-in, not a fork: a plugin can register a new
`model/<Name>` (e.g. wrapping an external implementation with its own license and weights) and
every LOFOP tool -- configs, CLI, trainer -- works with it unchanged. LOFOP itself ships only its
own model code.

## 6. Benchmark protocol

What can be measured without training: parameter counts and forward latency via
`benchmarks/bench_detect.py`. What accuracy requires: full training on a real dataset with EMA +
cosine schedule, then mAP / mAP-small / latency on GPU hardware. Until that run exists, no accuracy
claims are made -- the protocol is documented so results are reproducible, not asserted.

## 7. Improvement backlog

Ordered by expected return: denoising-style auxiliary supervision adapted to dense heads, backbone pretraining, quality-aware
NMS (Soft-NMS variant in the C++ kernel), INT8-calibration-friendly activation clipping.
