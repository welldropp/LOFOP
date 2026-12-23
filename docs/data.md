# Data Subsystem Reference

`lofop.data` normalizes annotation formats into one canonical model and provides conversion,
validation, and statistics on top of it. It is torch-free: the only dependency is Pillow (used to
read image sizes for formats that do not store them).

## Canonical model

- `Dataset(name, categories, samples, image_root=...)` -- categories with unique ids/names.
- `Sample(image, width, height, annotations, id)` -- one image; `image` is relative to
  `image_root` when set.
- `BoxAnnotation(bbox, category_id, attributes)` -- boxes are `(x1, y1, x2, y2)` in **absolute
  pixels**; format quirks (COCO xywh, YOLO normalized cxcywh, VOC 1-based) are handled at the
  adapter boundary.

## Formats

Adapters live in the `dataset_format` registry group; plugins can add more.

| Format | `source` / `target` | Layout |
|---|---|---|
| `coco` | annotation JSON file | standard `images`/`annotations`/`categories` arrays |
| `yolo` | dataset root dir | `classes.txt`, `images/`, `labels/*.txt` (normalized cxcywh) |
| `voc`  | dataset root dir | `Annotations/*.xml`, `JPEGImages/` |

Round-trip notes: COCO preserves category/image ids, `iscrowd` and masks (polygons or run lengths);
YOLO and VOC cannot mark crowd regions, so those are left out, with a warning; YOLO reassigns ids to
contiguous 0..N-1 indices (inherent to the format) and reads image sizes from the files; VOC
preserves the `difficult` flag and assigns ids in first-seen order.

## Python API

```python
from lofop.data import load_dataset, save_dataset, convert_dataset
from lofop.data import validate_dataset, compute_stats

ds = load_dataset("coco", "instances_train.json", image_root="train2017/")
save_dataset(ds, "yolo", "out/yolo_root")
ds = convert_dataset("yolo", "root/", "coco", "out.json")   # any registered pair

report = validate_dataset(ds)          # errors block training; warnings advise
if not report.ok:
    for issue in report.errors:
        print(issue)

stats = compute_stats(ds)
print(stats.to_markdown())             # or stats.to_dict() for JSON
```

The validator catches degenerate/out-of-bounds/non-finite boxes, dangling category references,
duplicate image entries, missing image files, and empty datasets. Statistics include per-category
counts, boxes-per-image, COCO-convention small/medium/large breakdown, and image-size counts.

## Dataset hub

`lofop.data.hub` downloads and prepares public datasets by name. Each one is a YAML file in
`lofop/configs/data/`: its download host, the files each split needs, and a builder that
turns the extracted files into COCO JSON.

| Name | Classes | Size | Builder | Implicit download |
|---|---:|---:|---|---|
| `coco` | 80 | 19.3 GB | `coco` (JSON used as-is) | no |
| `coco128` | 80 | 0.27 GB | `coco_subset` (first 128 train2017 images) | yes |
| `voc` | 20 | 2.8 GB | `voc` (XML to COCO JSON) | no |
| `objects365` | 365 | 712 GB | `objects365` (re-points image paths) | no |

```python
from lofop.data import DATASETS, download_dataset, resolve_dataset, expand_data

coco = download_dataset("coco", splits=("val",))       # PreparedDataset
coco.load("val")                                       # canonical Dataset
coco.data_spec()      # {"format": "coco", "val_source": ..., "val_image_root": ...}
expand_data("coco128")                                 # the same, for any data: value
DATASETS.register("my-data.yaml")                      # add your own
```

- **Resume**: a partial download is `<file>.part`; retries and later runs continue it with
  HTTP `Range`. HTTP 408, 425, 429, 500, 502, 503 and 504 and dropped connections are retried with backoff. A
  server that ignores `Range` restarts the file; HTTP 416 restarts it from zero.
- **Integrity**: optional `md5` / `sha256` per file, checked after download.
- **Extraction**: zip, tar and tar.gz; absolute paths, `..` and drive letters are rejected,
  tar links skipped. Archives are deleted afterwards unless `keep_archives=True`.
- **Layout**: `<root>/downloads/<host>/<path>` holds downloads (shared between datasets),
  `<root>/<name>/` the prepared dataset, and `<root>/<name>/lofop.yaml` records its splits.
- **Root**: `root=`, else `$LOFOP_DATASETS_DIR`, else `~/.cache/lofop/datasets`.
- **Implicit downloads**: `resolve_dataset` / `expand_data` (used by `train`, `evaluate` and
  the CLI) download only datasets marked `auto_download` (`coco128`); others raise a
  `DataError` naming `lofop dataset download --name <name>`.

## CLI

```bash
lofop dataset convert  --from coco --source instances.json --to yolo --target out/
lofop dataset validate --format yolo --source dataset_root/          # exit 1 on errors
lofop dataset stats    --format coco --source instances.json -o stats.md [--json]
lofop dataset show     --format coco --source instances.json -o vis/ [--limit N]
lofop dataset list                                     # hub datasets
lofop dataset download --name coco [--splits val] [--root DIR] [--mirror URL]
```

`--image-root` points COCO sources at their image directory so validation can check files (and
`show` can load them). `show` writes one annotated PNG per sample; `lofop.data.draw_boxes` /
`render_sample` / `visualize_dataset` expose the same rendering in code, Pillow-only and torch-free.

## Docker

See [`../docker/README.md`](../docker/README.md): CPU, GPU (CUDA), and ONNX Runtime images, all
with the `lofop` CLI as entrypoint.
