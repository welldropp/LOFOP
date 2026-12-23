# LOFOP C++ SDK

Run a LOFOP detector from a C++ process, with no Python and no PyTorch in the
deployed artifact.

```cpp
#include <lofop/lofop.hpp>

lofop::Detector model("model.onnx");
for (const auto& hit : model.predict("image.ppm")) {
    std::cout << hit.name << ' ' << hit.confidence << '\n';
}
```

The Python equivalent is the same three types with the same names:

```python
from lofop.runtime import Detector

model = Detector("model.onnx")
for hit in model.predict("image.jpg"):
    print(hit.name, hit.confidence, hit.box)
```

Both consume the same `model.onnx` and return the same detections.

## How the two runtimes stay identical

They are not two implementations. They are two thin bindings over one:

| Stage | Implementation | Used by |
| --- | --- | --- |
| Preprocess (letterbox) | `lofop/csrc/preprocess.cpp` | both |
| Execute the graph | ONNX Runtime | both |
| Dense decode | `lofop_decode_dense` in `lofop/csrc/box_ops.cpp` | both |
| NMS / Soft-NMS (dense models) | `lofop_nms`, `lofop_soft_nms` in `box_ops.cpp` | both |
| Slot ranking (NMS-free models: LF-DETR, `lofop-q-*`) | stable sort by score, cap at `max_detections` -- no suppression | both |
| Class-aware shift | `class_offset_boxes` (Python) / `shift_by_class` (C++), one written spec | both |
| Map boxes back | `lofop_unletterbox_boxes` in `preprocess.cpp` | both |

Python reaches those kernels through `ctypes`; the C++ SDK compiles the same
source files directly. Nothing numerical is written twice, so the runtimes
cannot drift.

The class-aware shift is the one small step written in both languages, because
it runs on data each binding already holds. Its contract is spelled out in
`lofop.ops.class_offset_boxes` and mirrored line for line in
`cpp/src/detector.cpp`: subtract the smallest coordinate, then add
`rank * (max - min + 1)`, where `rank` is the class's position among the
distinct classes present, all in double precision before the float32 cast.
Both suites check that same-class duplicates are suppressed for all 80 COCO
class ids.

Preprocessing additionally has NumPy and pure Python replicas, so LOFOP runs
where no compiler exists. They repeat the kernel's arithmetic step for step
(float32 scale, double sampling, float32 rounding and division), and
`tests/ops/test_preprocess.py` asserts **byte equality** with the kernel
across upscales, downscales, extreme aspect ratios and grayscale input. Golden
values for one test image are pinned in both that file and
`cpp/tests/test_lofop.cpp`. Both builds compile with fused multiply-add off
(`-ffp-contract=off`, `/fp:precise`), so ARM64 matches x86-64 exactly.

PyTorch training and `lofop.Detector.predict` use the same kernel, so the C++
SDK sees exactly the input the model was trained on. Every path also drops a
detection whose box lies entirely in the padding, after mapping it back.

### Cross-language parity test

`tests/test_cross_path_parity.py` exports a model and runs it through
`lofop.Detector`, `lofop.runtime.Detector` and the C++ SDK. Build the SDK with
ONNX Runtime and point the test at its dump tool to include the C++ leg:

```bash
cmake -S cpp -B build -DLOFOP_WITH_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
LD_LIBRARY_PATH=/path/to/onnxruntime/lib LOFOP_CPP_PARITY_DUMP=build/lofop_parity_dump \
  python -m pytest tests/test_cross_path_parity.py
```

CI runs this on every push (the `parity` job). The same file also exports an
LF-DETR model and requires the three paths to agree on its NMS-free decoding.

### NMS-free models (LF-DETR)

LF-DETR (`lf-detr-n`, `-s`, `-ex`) and the `lofop-q-*` variants are
set-prediction models: one box per query slot, trained so that each object
owns one slot. Their graphs have the same `boxes` / `scores` layout as dense
graphs (one row per slot instead of per location; LF-DETR adds a third,
`query_index`, which the SDK ignores) and carry `lofop.output_format = "query"`
in the ONNX metadata. The ONNX Runtime engine reads that entry, and the
detector then takes each slot's best class, keeps scores at or above the
threshold and sorts them -- a stable sort, so equal scores keep slot order -- with **no
NMS**. `Options::decoding` overrides the metadata:

```cpp
options.decoding = lofop::Decoding::Auto;     // default: follow the model
options.decoding = lofop::Decoding::Nms;      // always suppress
options.decoding = lofop::Decoding::NmsFree;  // never suppress
detector.nms_free();                          // what predict() will do
```

A custom `Engine` declares its model's format by overriding
`output_format()` (`"dense"` by default).

## Building

Requires CMake 3.16+ and any C++17 compiler.

```bash
cmake -S cpp -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

That builds and tests the whole pipeline **without ONNX Runtime**. Execution
sits behind the `lofop::Engine` interface, so only loading a `.onnx` by path
needs the backend; everything LOFOP itself implements is exercised through a
stub engine in the test suite.

To run real models, point the build at an
[ONNX Runtime release](https://github.com/microsoft/onnxruntime/releases):

```bash
cmake -S cpp -B build -DLOFOP_WITH_ONNXRUNTIME=ON -DONNXRUNTIME_ROOT=/path/to/onnxruntime
cmake --build build
./build/detect_image model.onnx image.ppm
```

### Build options

| Option | Default | Effect |
| --- | --- | --- |
| `LOFOP_WITH_ONNXRUNTIME` | `OFF` | Enables loading `.onnx` files by path |
| `LOFOP_WITH_STB_IMAGE` | `OFF` | Adds JPEG/PNG decoding via a vendored `stb_image.h` |
| `LOFOP_BUILD_TESTS` | `ON` | Builds the SDK test suite |
| `LOFOP_BUILD_EXAMPLES` | `ON` | Builds `detect_image` |
| `BUILD_SHARED_LIBS` | `OFF` | Shared instead of static library |

## Producing a model

The SDK consumes the same artifact the Python deployment path does:

```bash
lofop export --config lofop/configs/lofop-detect/s.yaml \
             --checkpoint runs/train/best.pt -o model.onnx
```

The exported graph includes box decoding and is verified numerically against
the torch model at export time, so the handoff between languages is a tested
contract rather than an assumption.

Segmentation and pose variants now export to ONNX too (extra `coefficients` /
`prototypes` or `keypoints` outputs after `boxes` and `scores`). The Python
runtime (`LOFOP("seg.onnx")`) assembles their masks and keypoints; the C++ SDK
reads the leading `boxes`/`scores` outputs of any of these graphs and returns
detections only. LF-DETR graphs decode in full (see *NMS-free models* above);
from an NMS-free `lofop-seg`, `lofop-pos` or `lf-detr-seg` graph the C++ SDK returns the
boxes and scores without NMS, and `lofop.runtime` adds the masks or keypoints.
The RT-DETR / RF-DETR / D-FINE exports use a different contract (plain resize with
mean/std, `cxcywh` boxes in normalised units, and logits for RF-DETR) that the
C++ SDK does not implement. Serve those with the Python runtime.

### The model-contract check

The ONNX Runtime engine refuses at load time a graph whose stored contract it
cannot decode, rather than returning wrong boxes. It reads four metadata
entries and accepts a model only when each one is absent or matches what the
SDK implements:

| Metadata | Accepted | Refused (example) |
|---|---|---|
| `lofop.preprocess` `resize` | `letterbox` | `stretch` (RT-DETR, RF-DETR) |
| `lofop.box_format` | `xyxy` | `cxcywh` |
| `lofop.box_units` | `pixels` | `normalized` |
| `lofop.score_kind` | `probabilities` | `logits` (RF-DETR) |

A refused model throws `lofop::Error` (in the C ABI, `lofop_detector_create`
returns NULL and `lofop_last_error()` holds the message), for example:

```text
Cannot run 'rtdetr-l.onnx' with the LOFOP C++ SDK: it expects 'stretch'
preprocessing, but the C++ SDK letterboxes every input. Use lofop.runtime.Detector or LOFOP("rtdetr-l.onnx") in Python, which read
this model's full contract.
```

Every native LOFOP export (dense and LF-DETR) passes. A graph exported before
these entries existed states none of them, and is accepted as before. The check
is `lofop::parse_model_contract` and `lofop::unsupported_contract`
(`cpp/src/metadata.cpp`). It is unit-tested in `cpp/tests/test_lofop.cpp` and
end-to-end in `tests/test_cross_path_parity.py`, which rewrites a real export's
metadata to each refused contract.

## API

### `lofop::Image`

An 8-bit image in row-major HWC layout.

```cpp
// Pixels you already hold -- a decoded frame, a cv::Mat, a camera buffer.
auto image = lofop::Image::from_pixels(mat.data, mat.cols, mat.rows, 3);

// Or read a file. Binary PPM/PGM needs no dependencies; build with
// LOFOP_WITH_STB_IMAGE for JPEG, PNG, and the rest.
auto image = lofop::Image::load("frame.ppm");
```

Decoding deliberately stays out of LOFOP's scope: production callers almost
always already have pixels, and forcing an image-codec dependency on them would
be a cost with no benefit.

### `lofop::Options`

```cpp
lofop::Options options;
options.score_threshold = 0.5f;      // default 0.25
options.nms_iou         = 0.6f;      // default: from the model, else 0.6
options.max_detections  = 300;       // default: from the model, else 300; 0 = no limit
options.image_size      = 0;         // 0 = from the model (see below)
options.pad_value       = 0.447f;    // letterbox fill
options.soft_nms        = false;     // true = Soft-NMS score decay
options.decoding        = lofop::Decoding::Auto;  // NMS or NMS-free, from the model
options.class_names     = {"cat", "dog"};   // empty = the model's own names
```

The defaults match `lofop.runtime.Detector`, so neither side restates them.
A detection is kept when its score is **at or above** `score_threshold`
(`>=`), the rule every LOFOP path uses (PyTorch, `lofop.runtime`, the native
and CUDA kernels).

### Zero-config: names and input size from the model

`Detector::export` (Python) stores `lofop.class_names` and `lofop.image_size`
in the ONNX graph's metadata. The ONNX Runtime engine reads both, so a C++
host needs no side files:

- **Class names.** With `Options::class_names` empty, `Detection::name` comes
  from the model's names; an explicit list still wins.
  `detector.class_names()` returns the names in effect, and a label with no
  name falls back to `"class_<label>"`.
- **Input size.** With `Options::image_size = 0`: the graph's fixed input
  side, else `lofop.image_size` (dynamic-shape exports), else 640 -- the same
  precedence as `lofop.runtime.Detector`.

- **NMS settings.** Unless you set `Options::nms_iou` or
  `Options::max_detections`, the values the model was exported with
  (`lofop.nms_iou`, `lofop.max_detections`) apply, as in the Python runtime.
  `detector.nms_iou()` and `detector.max_detections()` return the values in
  effect. A negative option (the default) means "from the model".

The JSON values are read by the `lofop::parse_json_*` functions
(`cpp/src/metadata.cpp`), which need no JSON
library and decode `\uXXXX` escapes (surrogate pairs included) to UTF-8. A
custom `Engine` supplies them by overriding `class_names()`, `nms_iou()` and
`max_detections()`.

### `lofop::Detection`

`x1`, `y1`, `x2`, `y2` in the source image's own pixels, plus `confidence`,
`label`, and `name`, with `width()`, `height()`, and `area()` helpers.

### `lofop::Engine`

Graph execution is an interface, which is what makes ONNX Runtime a choice
rather than a dependency. Implement it to add a backend — OpenVINO,
or a fixture in your own tests:

```cpp
class MyEngine : public lofop::Engine {
    lofop::DenseOutput run(const float* nchw, std::size_t length) override;
    int input_size() const override;
    std::string backend() const override;
    // Optional: "query" for NMS-free models; "dense" (the default) otherwise.
    std::string output_format() const override;
    // Optional: the model's class names, index = label (default: none).
    std::vector<std::string> class_names() const override;
    // Optional: the model's own NMS settings (default: none stated).
    float nms_iou() const override;
    int max_detections() const override;
};

lofop::Detector detector(std::make_unique<MyEngine>(), options);
```

## The C ABI

`include/lofop/lofop_c.h` exposes the same pipeline through a flat C ABI, for
Go (cgo), Rust (FFI), C# (P/Invoke), and Java (JNI/FFM). No exception ever
crosses the boundary: calls return a status and leave a message in
`lofop_last_error()`.

```c
#include <lofop/lofop_c.h>

lofop_options options;
lofop_options_default(&options);   /* decoding = 0: NMS or NMS-free, from the model */

lofop_detector* det = lofop_detector_create("model.onnx", &options);
if (det == NULL) { fprintf(stderr, "%s\n", lofop_last_error()); return 1; }

const lofop_detection* hits = NULL;
int32_t n = lofop_detector_predict_path(det, "image.ppm", &hits);
for (int32_t i = 0; i < n; ++i) {
    const char* name = lofop_detector_class_name(det, hits[i].label);  /* model's name */
    printf("%s %.3f [%.1f %.1f %.1f %.1f]\n", name ? name : "?", hits[i].confidence,
           hits[i].x1, hits[i].y1, hits[i].x2, hits[i].y2);
}
lofop_detector_free(det);
```

A C ABI rather than pybind11 is a deliberate choice, and the same one
TensorFlow made for `libtensorflow`: it is stable across compilers and Python
versions, needs no build step at install time, and is the only boundary every
other language can bind to.

## What this does not change

Adding the C++ SDK changed nothing about training. `lofop.Detector` — the
PyTorch build/train/export API — is untouched, and `lofop.runtime.Detector` is
a separate class in a separate module reached by a separate import:

```python
from lofop import Detector            # PyTorch: build, train, export
from lofop.runtime import Detector    # ONNX: deploy, no torch
```

The two never shadow each other, and `lofop.runtime` imports no torch at all —
a property the test suite enforces in a clean interpreter, since that is what
lets a deployment image omit PyTorch entirely.

The `cpp/` directory is likewise self-contained: it can be built, shipped, or
deleted without affecting the Python package.
