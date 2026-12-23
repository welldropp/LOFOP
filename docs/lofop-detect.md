# LOFOP-Detect: Design Document

LOFOP-Detect is the flagship detector of the LOFOP framework. This document records every
architectural decision with its trade-offs. It is an independent implementation that combines
published methods; the sections below explain each component on its own terms, and
[section 8](#8-published-methods) credits the papers behind them.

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
3. **Dense head, not query matching.** LOFOP keeps a dense prediction head rather than a fixed set
   of learned queries, so recall is not tied to a query budget and the export graph stays simple and
   portable (see the head decision below). The CNN detectors drop non-maximum suppression without
   queries: a second, one-to-one branch of the same dense head learns to fire once per object
   (consistent dual assignment, section 2.7), so inference is a top-k over locations. NMS stays
   available on the one-to-many branch.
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
     one-to-many + one-to-one branches  distributions, quality logit
  -> inference: one-to-many branch, decode + C++ batched NMS (nms_mode "greedy", the default)
                or one-to-one branch, decode + top-k, no NMS (nms_mode "one_to_one")
     training:  TaskAlignedAssigner (one-to-many) + OneToOneAssigner (one-to-one), losses summed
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
v1 components; section 2.6 describes what v2 changes; section 2.7 describes the one-to-one branch
that lets the CNN detectors run without NMS.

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
is the layer to watch in GPU profiles.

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

This section describes the head's one-to-many branch, which NMS decodes. The `n`/`s`/`m`/`ex`/`mb-*`
configs, with their segmentation and pose variants, add a one-to-one branch that
`nms_mode="one_to_one"` decodes with no NMS (section 2.7); by default they decode as described
here, like the `-v1` models.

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
(`benchmarks/quality_benchmark.py`, with the focal loss of LOFOP 1.3.2). Assigners live in the `assigner` registry, so a config can
swap them with `assigner: {type: assigner/DynamicTopKAssigner}`.

### 2.5 Losses

- **Classification:** sigmoid focal loss (gamma=2, alpha=0.25) over all locations -- dense heads
  are extremely class-imbalanced and focal weighting is the standard, well-understood fix.
  Soft targets (the one-to-one branch, section 2.7) use the Quality Focal Loss instead.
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

### 2.7 NMS-free inference: consistent dual assignment

**What:** the CNN detectors (`n`, `s`, `m`, `ex`, `mb-n`, `mb-s`; `head: {nms_free: true}` in
`base.yaml`) give `ApexHead` a second set of towers and prediction convolutions, the
*one-to-one branch* (`OneToOneBranch`), of exactly the shape of the head's own towers, which
become the *one-to-many branch*. Training runs both on the same pyramid features:

- **one-to-many**: supervised as before by `TaskAlignedAssigner` (13 positives per box). Its dense
  gradients are the only ones that reach the neck and backbone.
- **one-to-one**: supervised by `OneToOneAssigner`, which gives each ground-truth box exactly one
  location. It ranks locations by the *same* alignment metric `score^alpha * IoU^beta`, with the
  same `alpha`, `beta` and centre radius (`OneToOneAssigner.consistent_with(assigner)`), computed
  from the one-to-one branch's own predictions. It keeps each box's 8 best candidates and solves
  the assignment as a bipartite matching, so no location serves two boxes. When every box's
  favourite location is distinct, that is already the optimum and the solver is skipped. The
  positive's class target is its box's IoU (`soft_labels=True`), even though the one-to-many
  branch trains with hard targets. These soft targets train with the Quality Focal Loss,
  `|target - p|^2 * BCE` (`lofop.models.quality_focal_loss`), which is smallest exactly at the
  target. Up to LOFOP 1.3.2 they used the focal loss, which is not: a target of 0.3 settled at
  0.12 and one of 0.7 at 0.88.

`compute_losses` sums both: the one-to-many terms keep their names and the one-to-one terms
appear as `o2o_cls`, `o2o_box`, `o2o_quality` (and `o2o_dfl`), all inside `total`.

With `nms_mode="one_to_one"`, inference and export run **only the one-to-one branch** (the
default, `"greedy"`, runs only the one-to-many branch, with NMS). Detections are its top-scoring
locations: per location its best class, scores `>= score_threshold`, sorted stably from the
highest, at most `max_detections`. There is no NMS and no IoU threshold. The ONNX graph is the
backbone, neck and one-to-one branch with the decode and that top-k, and its contract says
`output_format: query`, `nms_free: true`, so `lofop.runtime` and the C++ SDK
(`Decoding::Auto`) take its slots as final, with no NMS either. The three paths agree
detection for detection (`tests/test_cross_path_parity.py`).

**Why consistent:** with a different matching cost the two branches would disagree about which
location is best: the one-to-many supervision would make one location the most confident and the
one-to-one supervision would train another, against the grain of the features both read. With
one metric, a location that ranks first for a box ranks first in both branches' terms; the
one-to-one branch learns to fire there and stay quiet on the neighbours, which carry the
duplicates NMS would otherwise remove.
**Why detached features:** the one-to-one branch learns on `feature.detach()`, so its sparse
supervision (one positive per box) never reaches the backbone or neck. Measured: letting it
through left mAP@50 unchanged and cost 2.2 points of mAP@50:95 on the one-to-one branch (table
below).
**Why its own towers:** giving the one-to-one branch only its own prediction convolutions on the
one-to-many towers' (detached) features was tried: the shared features are trained to make 13
neighbouring locations agree, so the one-to-one branch cannot tell its location from theirs
(8 to 13 points of mAP@50 lower, two to four times the duplicates).
**Why its own ranking:** ranking the one-to-one candidates with the one-to-many branch's predictions
instead of its own was tried too. The one-to-many branch scores its 13 positives almost alike, so
its favourite jumps between neighbours from step to step; the one-to-one branch learned to fire on
all of them (1,236 duplicates). Ranked by its own predictions, the choice reinforces itself and
stays put.
**Why soft targets:** with a single positive per box, a class target equal to the box's IoU is what
makes the best-localized location the confident one. Hard targets measured 1.5 points of
mAP@50 lower with 65% more duplicates; one run each, so the mAP difference is within noise and
the duplicate count is the clearer signal.
**Why bipartite:** a box's favourite location can be contested in crowded scenes; greedy
resolution can leave a box without a location it could have had. When two boxes want the
same location, the exact solver (`lofop.ops.optimal_assignment`) matches all boxes to their 8
best candidates each, which keeps it small (about 18 ms for 80 boxes on CPU).

**Advantages:** no NMS, no IoU threshold and a fixed post-processing cost at inference; the
exported graph needs no NMS operator and every runtime decodes it the same way; crowded
same-class scenes are not thinned by an IoU threshold.
**Disadvantages:** training costs one more head forward/backward and a second assignment per
image; the one-to-one branch learns from one positive per box, so it needs a longer schedule
than the one-to-many branch before it catches up (measured below).
**Cost:** the branch adds the head's tower and prediction weights while training (`n` +0.23M,
`s` +0.46M, `m` +0.76M, `ex` +1.60M, `mb-n` +0.23M, `mb-s` +0.46M). Inference uses one branch,
so the deployed graph has the same parameter count as before; `LofopDetect.inference_parameters()`
lists the parameters the chosen decode uses.

**Measured** on the fixed benchmark protocol: synthetic shapes, 128 train / 32 val images at
128px, `n.yaml`, CPU, mAP from 0.05 confidence; duplicates are same-class pairs with IoU > 0.6
at confidence >= 0.25 over the 32 val images. Each row trains `n` once for 30 epochs (seed 0)
and scores the one-to-one branch with no NMS. The first row is the shipped design; each other
row changes what it names. The rows with soft targets were measured with the focal loss of
LOFOP 1.3.2; the Quality Focal Loss is compared below.

| One-to-one branch | mAP@50 | mAP@50:95 | Duplicates |
|---|---:|---:|---:|
| **own towers, detached features, own ranking, soft targets (shipped)** | **0.865** | **0.675** | **26** |
| hard targets | 0.850 | 0.669 | 43 |
| hard targets, 90 epochs | 0.834 | 0.677 | 14 |
| hard targets, features not detached | 0.850 | 0.647 | 22 |
| hard targets, towers shared with the one-to-many branch | 0.774 | 0.594 | 90 |
| towers shared with the one-to-many branch | 0.734 | 0.578 | 96 |
| hard targets, ranked by the one-to-many branch's predictions | 0.549 | 0.456 | 1,236 |
| ranked by the one-to-many branch's predictions | 0.542 | 0.442 | 875 |
| hard targets, background quality weight 1.0 (instead of 0.25) | 0.765 | 0.605 | 38 |
| score = class probability alone (instead of sqrt(class * quality)) | 0.858 | 0.669 | 60 |

Across these runs the one-to-many branch, which none of the changes touch, scored 0.93 to 0.97
mAP@50, so differences of a point or two are run-to-run noise; the large gaps are not.

**With or without NMS.** Each seed trains one model and scores the same weights through both
branches (`python benchmarks/quality_benchmark.py --seeds 0 1 2 --jobs 3`), mean and standard
deviation over 3 seeds:

| | one-to-one branch, no NMS (`nms_mode="one_to_one"`) | one-to-many branch + NMS (`nms_mode="greedy"`, the default) |
|---|---:|---:|
| mAP@50 | 0.841 ± 0.019 | 0.926 ± 0.017 |
| mAP@50:95 | 0.665 ± 0.018 | 0.707 ± 0.007 |
| best F1 | 0.782 ± 0.027 | 0.902 ± 0.019 |
| recall at confidence 0.25 | 0.860 ± 0.017 | 0.957 ± 0.025 |
| precision at confidence 0.25 | 0.564 ± 0.023 | 0.500 ± 0.011 |
| false positives per image at confidence 0.25 | 1.44 ± 0.16 | 2.06 ± 0.05 |

NMS wins both mAPs on every seed. It does not cost speed here: removing the duplicates among
1,000 candidate boxes takes about 1 ms on one CPU thread, and `lofop-n` itself about 150 ms at
640 px.

More data narrows the gap. The same three seeds with 512 training images
(`--train-images 512`), scored on the same 32 images and on 256 others:

| 512 training images | mAP@50, no NMS | mAP@50, greedy | mAP@50:95, no NMS | mAP@50:95, greedy |
|---|---:|---:|---:|---:|
| 32 validation images | 0.938 ± 0.013 | 0.980 ± 0.001 | 0.800 ± 0.012 | 0.823 ± 0.003 |
| 256 validation images | 0.977 ± 0.002 | 0.991 ± 0.002 | 0.857 ± 0.004 | 0.872 ± 0.006 |

NMS still wins on every seed, by 1.5 points on the larger validation set.

**The class loss of the soft targets**, same protocol, mean and standard deviation over 6
seeds. F1 is at confidence 0.25.

| Loss | mAP@50, no NMS | mAP@50:95, no NMS | F1, no NMS | mAP@50, greedy | mAP@50:95, greedy |
|---|---:|---:|---:|---:|---:|
| focal (LOFOP 1.3.2) | 0.856 ± 0.021 | 0.666 ± 0.019 | 0.714 ± 0.024 | 0.935 ± 0.031 | 0.713 ± 0.021 |
| Quality Focal Loss (now) | 0.848 ± 0.018 | 0.665 ± 0.014 | 0.676 ± 0.027 | 0.916 ± 0.016 | 0.701 ± 0.014 |

The mAP differences are within the noise: the correct loss does not raise mAP on this small
benchmark. F1 at the fixed 0.25 confidence is lower on every seed, because the scores mean
something else now (a target of 0.3 is learned as 0.3, no longer as 0.12); choose the
confidence threshold again for a newly trained model.

**Reading the numbers honestly.** On this short protocol the NMS-free branch is 7 points of
mAP@50 and 4 points of mAP@50:95 behind the one-to-many branch with NMS (6 seeds), and in the
single run of the first table it still emits about 0.8 duplicate pairs per image at confidence
0.25. The second branch does not hurt the one-to-many branch: 0.959 / 0.726 in that run,
against 0.968 / 0.714 for the single-branch head in an earlier run of the protocol. One
positive per object is a slow teacher: three times the epochs cut the
duplicates from 43 to 14, while mAP@50 did not rise because 128 training images overfit by then
(the one-to-many branch fell to 0.931 as well). Published results for consistent dual assignment
train for hundreds of epochs on COCO-scale data, where the one-to-one branch closes most of the
gap; LOFOP has not run that experiment yet, so no COCO claim is made here. These measurements are
why `nms_mode="greedy"` is the default.

**Choosing the mode:** both branches are always trained, so the other one is a setting away, with
no retraining: `nms_mode="one_to_one"` (or `"soft"`, `"free"`) on the model or
`LOFOP(..., nms_mode=...)`. Checkpoints remember it. `export(..., nms_free=True)` writes the
NMS-free graph of a model in any mode, and `nms_free=False` the dense graph with the NMS
contract. `nms_mode="one_to_one"` on a head without the branch raises.

**Older weights:** a checkpoint saved before the branch existed (every key present except
`head.one_to_one.*`) loads with a warning and `nms_mode="greedy"`, decoding exactly as before.
LOFOP 1.3.2 decoded its detection models with the one-to-one branch and did not record the mode,
so those checkpoints now decode with NMS; `LOFOP("best.pt", nms_mode="one_to_one")` restores it.
`ApexHead(nms_free=False)` stays the constructor default, so the `-v1` configs and every head
built without `nms_free: true` are unchanged.

**Segmentation and pose** use the same head. `StencilHead` and `VertexHead` take
`one_to_one: true`, which adds a second mask-coefficient or keypoint tower on the same detached
features, supervised at the one-to-one positives (`o2o_mask`, `o2o_kpt`). The one-to-one
location that detects an object therefore also carries its mask or skeleton. `LofopSegment` and
`LofopPose` refuse an NMS-free head whose mask or keypoint head lacks that tower.

## 3. Model family and config

Sizes are pure config -- same code, different widths/depths. Parameter counts measured at 80
classes:

| Variant | Backbone | Widths / depths | Neck / head width | Params | + training-only branch |
|---|---|---|---|---|---|
| `lofop-mb-n` | SwiftNetV2 | 24/48/96/192, 1/3/3/1 | 64 | 0.91M | 0.23M |
| `lofop-mb-s` | SwiftNetV2 | 32/64/128/256, 2/4/4/2 | 96 | 3.46M | 0.46M |
| `lofop-n` | RidgeNetV2 | base 32, 1/2/3/1 | 64 | 1.79M | 0.23M |
| `lofop-s` | RidgeNetV2 | base 48, 1/2/3/2 | 96 | 5.12M | 0.46M |
| `lofop-m` | RidgeNetV2 | base 64, 2/3/6/2 | 128 | 11.00M | 0.76M |
| `lofop-ex` | RidgeNetV2 | base 80, 2/3/7/3 | 160 (3 head convs) | 21.69M | 1.60M |

The LOFOP 1.2 (v1) family stays available: `n-v1` 1.31M, `s-v1` 3.84M, `ex-v1` 20.12M,
`mb-n-v1` 0.89M, `mb-s-v1` 3.39M.

Exact counts per class-count via `benchmarks/bench_detect.py`. Counts are the deployed (fused) graph; while
training, the v2 neck's RepConv branches add a little (26,240 weights for `lofop-n`), and the
NMS-free head holds both branches (section 2.7): the last column is the branch inference leaves
out, the one-to-many towers when decoding one-to-one and the one-to-one branch with NMS.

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

Ordered by expected return: a COCO-scale measurement of the NMS-free one-to-one branch against
the one-to-many branch with NMS (section 2.7), denoising-style auxiliary supervision adapted to dense heads, backbone pretraining, quality-aware
NMS (Soft-NMS variant in the C++ kernel), INT8-calibration-friendly activation clipping.

## 8. Published methods

What LOFOP adds is the combination, the implementation and the measurements in this document. The
methods come from these papers:

| Method | Paper | Section |
|---|---|---|
| Consistent dual assignment | Wang et al., *YOLOv10: Real-Time End-to-End Object Detection*, NeurIPS 2024 | 2.7 |
| Task-aligned assignment | Feng et al., *TOOD: Task-aligned One-stage Object Detection*, ICCV 2021 | 2.4, 2.7 |
| BiFPN weighted fusion | Tan et al., *EfficientDet: Scalable and Efficient Object Detection*, CVPR 2020 | 2.6 |
| Structural re-parameterisation | Ding et al., *RepVGG: Making VGG-style ConvNets Great Again*, CVPR 2021 | 2.6 |
| ConvNeXt block, patchify stem | Liu et al., *A ConvNet for the 2020s*, CVPR 2022 | 2.6 |
| Distribution and Quality Focal Loss | Li et al., *Generalized Focal Loss: Learning Qualified and Distributed Bounding Boxes for Dense Object Detection*, NeurIPS 2020 | 2.6, 2.7 |
| CIoU loss | Zheng et al., *Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression*, AAAI 2020 | 2.6 |

Other published ideas the native models use: focal loss (Lin et al., 2017) and GIoU (Rezatofighi et
al., 2019); dynamic top-k assignment as in SimOTA (YOLOX, Ge et al., 2021); Fused-MBConv
(EfficientNetV2, Tan and Le, 2021); channel-split shuffle units (ShuffleNet V2, Ma et al., 2018);
inverted residuals with hard-swish (MobileNetV3, Howard et al., 2019); prototype masks (YOLACT, Bolya
et al., 2019); mosaic augmentation (YOLOv4, Bochkovskiy et al., 2020). LF-DETR builds on set
prediction (DETR, Carion et al., 2020), contrastive denoising and query selection (DINO, Zhang et al.,
2023) and attention on the coarsest level only (RT-DETR, Zhao et al., 2024). `lofop-ocr` uses
Differentiable Binarization (Liao et al., 2020) and CTC (Graves et al., 2006). The tracker's second
matching pass over low-confidence boxes follows ByteTrack (Zhang et al., 2022).
