"""LOFOP command-line interface.

Built on argparse rather than a third-party CLI framework so the ``lofop``
command works in every environment the core does (containers, edge devices,
CI) with zero extra dependencies. Commands map one-to-one onto public SDK
functions -- the CLI parses arguments and prints; logic stays in the library.

Current commands::

    lofop version
    lofop dataset convert  --from coco --source ann.json --to yolo --target out/
    lofop dataset validate --format yolo --source dataset_root/
    lofop dataset stats    --format coco --source ann.json [-o stats.md]
    lofop dataset show     --format coco --source ann.json -o vis/ [--limit 10]
    lofop dataset list
    lofop dataset download --name coco [--splits train val] [--root DIR] [--mirror URL]
    lofop train            --config configs/train_shapes.yaml   (data: a section or coco128)
    lofop train            --model rfdetr-small --data data.yaml --epochs 50   (RT-DETR / RF-DETR)
    lofop benchmark        --config lofop/configs/lofop-detect/n.yaml [...] [-o table.md]
    lofop predict          --model best.pt --source photos/ clip.mp4 0 rtsp://cam/live
                           [--conf 0.4] [--classes person car] [--vid-stride 2]
                           [--save] [--save-dir runs/predict] [--show] [--json]
    lofop evaluate         --config lofop-s --checkpoint best.pt --format coco --source val.json
    lofop evaluate         --config lofop-s --checkpoint best.pt --data coco128
    lofop evaluate         --model rtdetr-l [--weights runs/detr/x/best] --data coco128
    lofop export           --config lofop/configs/lofop-detect/s.yaml -o model.onnx
    lofop doctor
    lofop runs {list, show, compare} [--root runs/registry]

``train``, ``benchmark``, ``predict``, and ``evaluate`` need the
``lofop[models]`` extra (PyTorch); torch imports happen inside those handlers
so every other command (including ``doctor``) works without it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from lofop.core.exceptions import LofopError
from lofop.core.logging import configure_logging
from lofop.data import compute_stats, convert_dataset, load_dataset, validate_dataset
from lofop.version import __version__


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level argument parser."""
    parser = argparse.ArgumentParser(prog="lofop", description="LOFOP computer vision framework")
    parser.add_argument("--log-level", default=None, help="log level (default: env or INFO)")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("version", help="print the LOFOP version")

    dataset = commands.add_parser("dataset", help="dataset tools")
    actions = dataset.add_subparsers(dest="action", required=True)

    convert = actions.add_parser("convert", help="convert between annotation formats")
    convert.add_argument("--from", dest="source_format", required=True, help="source format name")
    convert.add_argument("--source", required=True, help="source file or directory")
    convert.add_argument("--to", dest="target_format", required=True, help="target format name")
    convert.add_argument("--target", required=True, help="target file or directory")
    convert.add_argument("--image-root", default=None, help="image directory (COCO sources)")

    validate = actions.add_parser("validate", help="validate a dataset")
    validate.add_argument("--format", dest="format_name", required=True, help="format name")
    validate.add_argument("--source", required=True, help="source file or directory")
    validate.add_argument("--image-root", default=None, help="image directory (COCO sources)")
    validate.add_argument(
        "--no-check-images", action="store_true", help="skip image file existence checks"
    )

    stats = actions.add_parser("stats", help="compute dataset statistics")
    stats.add_argument("--format", dest="format_name", required=True, help="format name")
    stats.add_argument("--source", required=True, help="source file or directory")
    stats.add_argument("--image-root", default=None, help="image directory (COCO sources)")
    stats.add_argument("-o", "--output", type=Path, default=None, help="write markdown report here")
    stats.add_argument("--json", action="store_true", help="print JSON instead of markdown")

    show = actions.add_parser("show", help="draw ground-truth boxes onto dataset images")
    show.add_argument("--format", dest="format_name", required=True, help="format name")
    show.add_argument("--source", required=True, help="source file or directory")
    show.add_argument("--image-root", default=None, help="image directory (COCO sources)")
    show.add_argument(
        "-o", "--output", type=Path, required=True, help="directory to write rendered images",
    )
    show.add_argument("--limit", type=int, default=None, help="render at most this many samples")
    show.add_argument("--width", type=int, default=3, help="box outline thickness in pixels")

    actions.add_parser("list", help="list the datasets `dataset download` knows")
    download = actions.add_parser(
        "download", help="download, extract and prepare a public dataset",
    )
    download.add_argument("--name", required=True, help="dataset name (see `dataset list`)")
    download.add_argument("--splits", nargs="+", default=["train", "val"],
                          help="splits to prepare (default: train val)")
    download.add_argument("--root", default=None,
                          help="datasets directory (default: $LOFOP_DATASETS_DIR or "
                               "~/.cache/lofop/datasets)")
    download.add_argument("--mirror", default=None,
                          help="base URL to download from instead of the official host")
    download.add_argument("--keep-archives", action="store_true",
                          help="keep the downloaded archives after extracting them")
    download.add_argument("--retries", type=int, default=5,
                          help="attempts per file; each resumes the partial download")
    download.add_argument("--force", action="store_true",
                          help="prepare again even if already prepared")

    train = commands.add_parser("train", help="train a detector from a training config")
    train.add_argument("--config", default=None, help="training config YAML")
    train.add_argument("--resume", action="store_true", help="resume from last.pt")
    detr = train.add_argument_group("fine-tune an RT-DETR / RF-DETR model (instead of --config)")
    detr.add_argument("--model", default=None, help="rtdetr-l, rfdetr-small, ...")
    detr.add_argument("--weights", default=None, help="start from these weights instead")
    detr.add_argument("--data", default=None, help="dataset-hub name or data YAML")
    detr.add_argument("--epochs", type=int, default=50, help="training epochs")
    detr.add_argument("--batch-size", type=int, default=8, help="images per batch")
    detr.add_argument("--imgsz", type=int, default=None, help="training resolution")
    detr.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    detr.add_argument("--workers", type=int, default=4, help="data-loading processes")
    detr.add_argument("--device", default=None, help="cuda (default), cuda:1, or cpu")
    detr.add_argument("--output-dir", default=None, help="checkpoint folder")
    detr.add_argument("--patience", type=int, default=0,
                      help="stop after this many epochs without a better val mAP (RT-DETR)")
    detr.add_argument("--eval-interval", type=int, default=1,
                      help="evaluate every this many epochs, and after the last one")
    detr.add_argument("--freeze-backbone", action="store_true",
                      help="train only the encoder and decoder")

    bench = commands.add_parser("benchmark", help="measure the LOFOP metric table for models")
    bench.add_argument(
        "--config", action="append", required=True,
        help="model config YAML; repeat for multiple columns",
    )
    bench.add_argument("--size", type=int, default=640, help="benchmark image resolution")
    bench.add_argument("--checkpoint", default=None, help="weights (best.pt/last.pt) to load")
    bench.add_argument("-o", "--output", type=Path, default=None, help="write the table here")
    bench.add_argument(
        "--results-dir", type=Path, default=None,
        help="write results.md, results.csv, and results.json to this directory",
    )

    predict = commands.add_parser(
        "predict", help="detect objects in images, folders, videos, cameras or streams",
    )
    predict.add_argument(
        "--model", "--config", dest="model", required=True,
        help="variant name (lofop-s, lf-detr-n, rtdetr-l, ...), config YAML, "
             ".pt checkpoint, or exported .onnx file (runs torch-free)",
    )
    predict.add_argument("--checkpoint", default=None,
                         help="weights to load into a variant or config")
    predict.add_argument("--num-classes", type=int, default=None,
                         help="classes of an untrained variant (default 80)")
    predict.add_argument(
        "--source", nargs="+", required=True,
        help="images, folders, globs, videos, a camera index (0) or rtsp:// / http(s):// URLs",
    )
    predict.add_argument("--size", type=int, default=None,
                         help="inference resolution (default: the model's)")
    predict.add_argument("--device", default=None, help="cpu, cuda, cuda:1, ...")
    predict.add_argument(
        "--conf", "--score-threshold", dest="conf", type=float, default=None,
        help="confidence threshold (default 0.25)",
    )
    predict.add_argument("--classes", nargs="+", default=None,
                         help="keep only these classes (names or indices)")
    predict.add_argument("--vid-stride", type=int, default=1,
                         help="run on every n-th video/stream frame")
    predict.add_argument("--text-prompts", nargs="+", default=None,
                         help="open-vocabulary models (grounding-dino-tiny/-base): "
                              "the things to detect, e.g. --text-prompts helmet 'safety vest'")
    predict.add_argument("--save", action="store_true",
                         help="write annotated images under --save-dir")
    predict.add_argument("--save-dir", type=Path, default=Path("runs/predict"),
                         help="where --save writes (default runs/predict)")
    predict.add_argument("--show", action="store_true",
                         help="live window; q or Esc stops (needs opencv-python with GUI)")
    predict.add_argument("--json", action="store_true", help="print JSON instead of text")
    predict.add_argument("-o", "--output", type=Path, default=None, help="write JSON results here")

    evaluate = commands.add_parser("evaluate", help="evaluate a detector on a dataset")
    evaluate.add_argument("--config", default=None, help="model config YAML or variant name")
    evaluate.add_argument("--model", default=None,
                          help="an RT-DETR / RF-DETR name (rtdetr-l, rfdetr-small, ...)")
    evaluate.add_argument("--weights", default=None, help="fine-tuned weights for --model")
    evaluate.add_argument("--checkpoint", default=None, help="weights (best.pt/last.pt) to load")
    evaluate.add_argument("--num-classes", type=int, default=80, help="number of object classes")
    evaluate.add_argument("--data", default=None,
                          help="dataset-hub name (coco128, coco, voc, objects365) or data YAML")
    evaluate.add_argument("--split", default="val", help="split of --data to evaluate on")
    evaluate.add_argument("--format", dest="format_name", default=None,
                          help="dataset format name (with --source)")
    evaluate.add_argument("--source", default=None, help="dataset file or directory")
    evaluate.add_argument("--image-root", default=None, help="image directory (COCO sources)")
    evaluate.add_argument("--size", type=int, default=640, help="evaluation resolution")
    evaluate.add_argument("--batch-size", type=int, default=8, help="evaluation batch size")
    evaluate.add_argument("--workers", type=int, default=None,
                          help="image-loading processes (default: chosen by the dataset size)")
    evaluate.add_argument("--protocol", choices=["lofop", "coco"], default="lofop",
                          help="coco: the official COCO protocol, with AP by object size")
    evaluate.add_argument("--json", action="store_true", help="print JSON instead of text")
    evaluate.add_argument("-o", "--output", type=Path, default=None, help="write JSON metrics here")

    runs = commands.add_parser("runs", help="list and compare tracked training runs")
    runs_actions = runs.add_subparsers(dest="action", required=True)
    runs_list = runs_actions.add_parser("list", help="list runs in a registry")
    runs_list.add_argument("--root", type=Path, default=Path("runs/registry"))
    runs_show = runs_actions.add_parser("show", help="show one run's record and history")
    runs_show.add_argument("run_id")
    runs_show.add_argument("--root", type=Path, default=Path("runs/registry"))
    runs_compare = runs_actions.add_parser("compare", help="side-by-side metric table")
    runs_compare.add_argument("run_ids", nargs="+")
    runs_compare.add_argument("--root", type=Path, default=Path("runs/registry"))

    commands.add_parser("doctor", help="report the LOFOP environment and available backends")

    export = commands.add_parser("export", help="export a detector to ONNX, OpenVINO, ...")
    export.add_argument("--config", required=True, help="model config YAML")
    export.add_argument("--checkpoint", default=None, help="weights (best.pt/last.pt) to load")
    export.add_argument(
        "--format", choices=_export_formats(), default="onnx",
        help="export format (any registered exporter)",
    )
    export.add_argument("--size", type=int, default=640, help="input resolution for the graph")
    export.add_argument("--opset", type=int, default=18, help="ONNX opset version")
    export.add_argument(
        "--dynamic", action="store_true",
        help="ONNX: symbolic batch/height/width axes for variable input sizes",
    )
    export.add_argument("--no-verify", action="store_true", help="skip onnxruntime verification")
    export.add_argument("--fp16", action="store_true", help="OpenVINO: store FP16 weights")
    export.add_argument("-o", "--output", type=Path, required=True, help="output path")
    return parser


def _export_formats() -> list[str]:
    import lofop.deploy.exporters  # noqa: F401  (registers the built-in exporters)
    from lofop.registries import EXPORTERS

    return sorted(EXPORTERS)


def _load_kwargs(args: argparse.Namespace) -> dict:
    return {"image_root": args.image_root} if getattr(args, "image_root", None) else {}


def _cmd_convert(args: argparse.Namespace) -> int:
    dataset = convert_dataset(
        args.source_format, args.source, args.target_format, args.target, **_load_kwargs(args)
    )
    print(
        f"Converted {len(dataset)} samples / {dataset.num_annotations} annotations: "
        f"{args.source_format} -> {args.target_format} ({args.target})"
    )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.format_name, args.source, **_load_kwargs(args))
    report = validate_dataset(dataset, check_images=not args.no_check_images)
    for issue in report.issues:
        print(issue)
    print(report.summary())
    return 0 if report.ok else 1


def _cmd_stats(args: argparse.Namespace) -> int:
    dataset = load_dataset(args.format_name, args.source, **_load_kwargs(args))
    result = compute_stats(dataset)
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(result.to_markdown())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result.to_markdown(), encoding="utf-8")
        print(f"Report written to {args.output}", file=sys.stderr)
    return 0


def _cmd_show(args: argparse.Namespace) -> int:
    from lofop.data import visualize_dataset

    dataset = load_dataset(args.format_name, args.source, **_load_kwargs(args))
    paths = visualize_dataset(dataset, args.output, limit=args.limit, width=args.width)
    print(f"Rendered {len(paths)} image(s) to {args.output}")
    return 0


def _cmd_dataset_list(args: argparse.Namespace) -> int:
    from lofop.data import DATASETS
    from lofop.data.hub import dataset_root, prepared_dataset

    print(f"datasets directory: {dataset_root()}")
    for name in DATASETS:
        spec = DATASETS[name]
        prepared = prepared_dataset(name)
        state = f"prepared ({', '.join(sorted(prepared.splits))})" if prepared else "not downloaded"
        auto = ", downloads on first use" if spec.auto_download else ""
        print(f"{name:<12} {spec.size_gb:>7g} GB  {spec.num_classes:>4} classes  "
              f"{state}{auto}")
        print(f"{'':<12} {spec.description}")
    return 0


def _cmd_dataset_download(args: argparse.Namespace) -> int:
    from lofop.data import download_dataset

    prepared = download_dataset(
        args.name, args.root, tuple(args.splits), mirror=args.mirror,
        keep_archives=args.keep_archives, retries=args.retries, force=args.force,
    )
    print(f"{prepared.name} is ready in {prepared.root}")
    for split, files in sorted(prepared.splits.items()):
        print(f"  {split}: {files.annotations} (images: {files.images})")
    print(f"Train on it with: LOFOP('lofop-s').train(data={prepared.name!r})")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    if args.model:
        return _cmd_train_detr(args)
    if not args.config:
        raise LofopError("lofop train needs --config, or --model with --data")
    import lofop.models  # noqa: F401  (registers model components)
    from lofop.core.config import Config
    from lofop.registries import HUB
    from lofop.training import DetectionTorchDataset, Trainer

    cfg = Config.load(args.config)
    model = HUB.build(cfg.model)
    data = cfg.data
    if isinstance(data, str) or "dataset" in data:  # ``data: coco128`` / ``dataset: coco``
        from lofop.data import expand_data

        data = Config(expand_data(data if isinstance(data, str) else data.to_dict()))
    image_size = data.get("image_size", 640)

    def load_kwargs(split: str) -> dict:
        root = data.get(f"{split}_image_root") or data.get("image_root")
        return {"image_root": root} if root else {}

    train_ds = DetectionTorchDataset(
        load_dataset(data.format, data.train_source, **load_kwargs("train")),
        image_size=image_size, augment=True,
        strong_augment=data.get("strong_augment", False),
        include_masks=hasattr(model, "mask_head"),
        include_keypoints=hasattr(model, "keypoint_head"),
    )
    val_ds = None
    if "val_source" in data:
        val_ds = DetectionTorchDataset(
            load_dataset(data.format, data.val_source, **load_kwargs("val")),
            image_size=image_size, evaluation_masks=hasattr(model, "mask_head"),
        )
    record = {
        "format": 1,
        "config": {"model": cfg.model.to_dict()},
        "image_size": image_size,
        "class_names": _class_names(train_ds),
    }
    training = cfg.get("training", Config()).to_dict()
    training.setdefault("checkpoint_extra", {"lofop": record})
    trainer = Trainer(model, train_ds, val_ds, **training)
    if args.resume:
        trainer.resume()
    metrics = trainer.fit()
    if metrics is not None:
        print(f"final: mAP50 {metrics.map50:.4f}, mAP50-95 {metrics.map50_95:.4f}")
    return 0


def _class_names(torch_ds) -> list[str]:
    """Class names in training label order, so checkpoints reopen by name."""
    dataset = torch_ds.dataset
    index_of = torch_ds.class_index
    names = {index_of[c.id]: c.name for c in dataset.categories if c.id in index_of}
    return [names.get(i, str(i)) for i in range(len(index_of))]


def _cmd_benchmark(args: argparse.Namespace) -> int:
    import torch

    import lofop.models  # noqa: F401  (registers model components)
    from lofop.core.config import Config
    from lofop.registries import HUB
    from lofop.utils import benchmark_model, render_table, write_reports

    reports = []
    for config_path in args.config:
        cfg = Config.load(config_path)
        model = HUB.build(cfg.model)
        if args.checkpoint:
            payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            state = payload.get("ema", {}).get("module", payload.get("model", payload))
            model.load_state_dict(state)
        reports.append(benchmark_model(model, Path(config_path).stem, image_size=args.size))
    table = render_table(reports)
    print(table)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(table, encoding="utf-8")
    if args.results_dir:
        written = write_reports(reports, args.results_dir)
        paths = ", ".join(str(path) for path in written.values())
        print(f"Wrote {paths}", file=sys.stderr)
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    import torch

    import lofop.models  # noqa: F401  (registers model components)
    from lofop.core.config import Config
    from lofop.registries import HUB

    cfg = Config.load(args.config)
    model = HUB.build(cfg.model)
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        state = payload.get("ema", {}).get("module", payload.get("model", payload))
        model.load_state_dict(state)

    from lofop.deploy.exporters import ExportConfig, get_exporter

    exporter = get_exporter(args.format)
    config = ExportConfig(
        format=exporter.format, half=args.fp16, dynamic=args.dynamic,
        image_size=args.size, opset=args.opset, verify=not args.no_verify,
    )
    exporter.check(config)
    path = exporter.export(model, args.output, config, image_size=args.size)
    size_mb = path.stat().st_size / 1e6
    print(
        f"Exported {path} ({size_mb:.1f} MB, "
        f"dynamic={args.dynamic}, verified={not args.no_verify})"
    )
    return 0


def _predict_model(args: argparse.Namespace) -> Any:
    """Open ``--model`` with the options that apply to it."""
    from lofop import LOFOP

    exported = Path(str(args.model)).suffix.lower() == ".onnx"
    if exported and (args.checkpoint or args.num_classes):
        raise LofopError("--checkpoint and --num-classes do not apply to an exported "
                         ".onnx model; it carries its own weights and classes")
    options: dict[str, Any] = {"device": args.device, "image_size": args.size}
    if not exported:
        options.update(checkpoint=args.checkpoint, num_classes=args.num_classes)
    return LOFOP(args.model, **{key: value for key, value in options.items() if value})


def _cmd_predict(args: argparse.Namespace) -> int:
    model = _predict_model(args)
    classes = None if args.classes is None else [
        int(item) if item.isdigit() else item for item in args.classes
    ]
    extra = {} if args.text_prompts is None else {"text_prompts": args.text_prompts}
    results = model.predict(
        args.source, conf=args.conf, classes=classes, vid_stride=args.vid_stride,
        save=args.save, save_dir=args.save_dir, show=args.show, stream=True, **extra,
    )
    payload = []
    try:
        for index, result in enumerate(results):
            item = {
                "image": result.source or str(index),
                "boxes": result.boxes,
                "scores": result.scores,
                "labels": result.labels,
                "names": result.names,
            }
            if result.save_path is not None:
                item["saved"] = str(result.save_path)
            payload.append(item)
            if not args.json:  # stream text as it is produced (cameras never end)
                print(f"{item['image']}: {len(result)} detection(s)")
                for box, score, name in zip(result.boxes, result.scores, result.names):
                    coords = ", ".join(f"{value:.1f}" for value in box)
                    print(f"  {name} ({score:.3f}) [{coords}]")
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
    if args.save and payload:
        print(f"Annotated images written to {args.save_dir}", file=sys.stderr)
    if args.json:
        print(json.dumps(payload, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Results written to {args.output}", file=sys.stderr)
    return 0


def _cmd_train_detr(args: argparse.Namespace) -> int:
    from lofop import LOFOP
    from lofop.zoo import is_adapter_name

    if not is_adapter_name(args.model):
        raise LofopError("lofop train --model takes an RT-DETR / RF-DETR name; train LOFOP's "
                         "own models with --config", context={"model": args.model})
    if not args.data:
        raise LofopError("lofop train --model needs --data")
    model = LOFOP(args.model, weights=args.weights, device=args.device)
    metrics = model.train(
        args.data, epochs=args.epochs, batch_size=args.batch_size, imgsz=args.imgsz,
        lr=args.lr, workers=args.workers, device=args.device, output_dir=args.output_dir,
        patience=args.patience, freeze_backbone=args.freeze_backbone,
        **({} if args.eval_interval == 1 else {"eval_interval": args.eval_interval}),
    )
    if metrics is not None:
        print(f"best mAP@50:95 {metrics.map50_95:.4f}  mAP@50 {metrics.map50:.4f}")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    if args.data:
        dataset = args.data
    elif args.format_name and args.source:
        dataset = load_dataset(args.format_name, args.source, **_load_kwargs(args))
    else:
        raise LofopError("lofop evaluate needs --data, or --format with --source")
    options = {} if args.protocol == "lofop" else {"protocol": args.protocol}
    if args.workers is not None:
        options["workers"] = args.workers
    if args.model:
        from lofop import LOFOP

        model = LOFOP(args.model, weights=args.weights)
        metrics = model.evaluate(dataset, split=args.split, verbose=not args.json,
                                 **options)
    elif args.config:
        from lofop import Detector

        detector = Detector(
            args.config, num_classes=args.num_classes, checkpoint=args.checkpoint,
            image_size=args.size,
        )
        metrics = detector.evaluate(dataset, batch_size=args.batch_size, split=args.split,
                                    **options)
    else:
        raise LofopError("lofop evaluate needs --config (a LOFOP model) or --model "
                         "(an RT-DETR / RF-DETR name)")
    result = {
        "map50": metrics.map50,
        "map50_95": metrics.map50_95,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "per_class_ap50": metrics.per_class_ap50,
        "per_class_precision": metrics.per_class_precision,
        "per_class_recall": metrics.per_class_recall,
        "confusion_classes": metrics.confusion_classes,
        "confusion_matrix": metrics.confusion_matrix,
        "protocol": metrics.protocol,
        "evaluator": metrics.evaluator,
    }
    sizes = {"map75": metrics.map75, "map_small": metrics.map_small,
             "map_medium": metrics.map_medium, "map_large": metrics.map_large}
    result.update(sizes)
    masks = {key: getattr(metrics, key) for key in (
        "mask_map50_95", "mask_map50", "mask_map75", "mask_map_small", "mask_map_medium",
        "mask_map_large")}
    if metrics.mask_map50 is not None:
        result.update(masks, per_class_mask_ap50=metrics.per_class_mask_ap50)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"mAP@50    : {metrics.map50:.4f}")
        print(f"mAP@50:95 : {metrics.map50_95:.4f}")
        if metrics.protocol == "coco":
            for key, value in sizes.items():
                label = {"map75": "mAP@75"}.get(key, key.replace("map_", "mAP "))
                print(f"{label:10s}: {'-' if value is None else format(value, '.4f')}")
            print(f"evaluator : {metrics.evaluator}")
        if metrics.mask_map50 is not None:
            print(f"mask mAP@50    : {metrics.mask_map50:.4f}")
            print(f"mask mAP@50:95 : {metrics.mask_map50_95:.4f}")
        print(f"precision : {metrics.precision:.4f}")
        print(f"recall    : {metrics.recall:.4f}")
        print(f"F1        : {metrics.f1:.4f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"Metrics written to {args.output}", file=sys.stderr)
    return 0


def _cmd_runs(args: argparse.Namespace) -> int:
    from lofop.mlops import compare_runs, list_runs, load_run

    if args.action == "list":
        records = list_runs(args.root)
        if not records:
            print(f"No runs under {args.root}")
            return 0
        print(f"{'RUN ID':<22} {'STATUS':<10} {'EPOCHS':<8} {'BEST mAP50':<11} NAME")
        for r in records:
            epochs = f"{r.get('epochs_completed', 0)}/{r.get('epochs_planned') or '?'}"
            best = r.get("best_map50")
            best_str = f"{best:.4f}" if isinstance(best, float) else "-"
            print(f"{r['run_id']:<22} {r.get('status', '?'):<10} {epochs:<8} "
                  f"{best_str:<11} {r.get('name', '')}")
        return 0
    if args.action == "show":
        record, history = load_run(args.root, args.run_id)
        print(json.dumps(record, indent=2))
        if history:
            last = history[-1]
            print(f"history: {len(history)} epochs recorded (last: {json.dumps(last)})")
        return 0
    print(compare_runs(args.root, args.run_ids))
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    import importlib.util
    import platform

    from lofop.ops.native import backend, find_library

    print(f"LOFOP {__version__}")
    print(f"Python {platform.python_version()} ({platform.system()} {platform.machine()})")
    library = find_library()
    print(f"native ops: {backend()}" + (f" ({library})" if library else " (not built)"))
    optional = ["torch", "onnx", "onnxruntime", "PIL", "yaml", "rich"]
    print("optional dependencies:")
    for name in optional:
        found = importlib.util.find_spec(name) is not None
        print(f"  {name:<12}: {'available' if found else 'missing'}")
    if importlib.util.find_spec("torch") is not None:
        import torch

        cuda = torch.cuda.is_available()
        device = torch.cuda.get_device_name(0) if cuda else "cpu only"
        print(f"torch {torch.__version__}: CUDA {'yes' if cuda else 'no'} ({device})")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; returns the process exit code."""
    args = build_parser().parse_args(argv)
    configure_logging(level=args.log_level)
    if args.command == "version":
        print(__version__)
        return 0
    try:
        if args.command == "train":
            return _cmd_train(args)
        if args.command == "benchmark":
            return _cmd_benchmark(args)
        if args.command == "export":
            return _cmd_export(args)
        if args.command == "predict":
            return _cmd_predict(args)
        if args.command == "evaluate":
            return _cmd_evaluate(args)
        if args.command == "doctor":
            return _cmd_doctor(args)
        if args.command == "runs":
            return _cmd_runs(args)
        handlers = {
            "convert": _cmd_convert, "validate": _cmd_validate,
            "stats": _cmd_stats, "show": _cmd_show,
            "list": _cmd_dataset_list, "download": _cmd_dataset_download,
        }
        return handlers[args.action](args)
    except LofopError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
