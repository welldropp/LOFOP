"""Short-schedule ablation of the training recipes: is each part worth keeping?

Trains the same model, from the same seed, under several settings and
reports one table: the plain ``train()`` baseline, the full recipe, and the
recipe with one part removed at a time. A part stays in the recipe only if
removing it lowers mAP. Architecture never changes, so latency must match
across rows; the script measures it to prove that.

Run it on a GPU with a real dataset (a dataset-hub name or a ``data:`` YAML)::

    python benchmarks/recipe_ablation.py --model lofop-n --data coco128 --epochs 50
    python benchmarks/recipe_ablation.py --model lf-detr-n --data my_data.yaml \\
        --variants baseline recipe no-mixup

``--synthetic`` swaps in the shapes dataset for a quick CPU check of the
script itself; its numbers say nothing about real data.

Variants: ``baseline`` (plain train(), flip only), ``baseline-strong``
(plain train() with mosaic + colour), ``recipe`` (the full recipe) and
``no-<part>`` with ``<part>`` one of ``mosaic``, ``affine``, ``mixup``,
``copy-paste``, ``drop-path``, ``nesterov``, ``norm-decay``, ``clip``.
``slow-backbone`` trains the backbone at 0.1x the learning rate.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: What each ``no-<part>`` (and ``slow-backbone``) variant changes in the recipe.
REMOVALS = {
    "no-mosaic": {"mosaic_probability": 0.0},
    "no-affine": {"affine_scale": None},
    "no-mixup": {"mixup_probability": 0.0},
    "no-copy-paste": {"copy_paste_probability": 0.0},
    "no-drop-path": {"drop_path": 0.0},
    "no-nesterov": {"nesterov": False, "momentum": 0.9},
    "no-norm-decay": {"no_decay_norm_bias": False},
    "slow-backbone": {"backbone_lr_scale": 0.1},
    "no-clip": {"clip_grad_norm": None},
}
DEFAULT_VARIANTS = ["baseline", "baseline-strong", "recipe", "no-mosaic", "no-affine",
                    "no-mixup", "no-drop-path", "no-nesterov", "no-norm-decay"]


def load_data(args):
    """(train, val) Datasets."""
    if args.synthetic:
        from lofop.data.synthetic import generate_shapes_dataset

        root = Path(args.output) / "data"
        return (generate_shapes_dataset(root / "train", num_images=48, image_size=128, seed=3),
                generate_shapes_dataset(root / "val", num_images=16, image_size=128, seed=4))
    from lofop.sdk import _load_split

    return _load_split(args.data, "train"), _load_split(args.data, "val")


def latency_ms(detector, images, repeats: int) -> float:
    """Median end-to-end predict() time per image (pre/post-processing included)."""
    import torch

    detector.predict(images[0])  # warm-up
    times = []
    for _ in range(repeats):
        for image in images:
            if detector.device.type == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            detector.predict(image)
            if detector.device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def run_variant(name: str, args, train, val) -> dict:
    import random

    import torch

    from lofop import Detector

    random.seed(args.seed)          # the augmentations draw from Python's random
    torch.manual_seed(args.seed)
    names = [c.name for c in sorted(train.categories, key=lambda c: c.id)]
    detector = Detector(args.model, class_names=names, image_size=args.imgsz,
                        device=args.device)
    options: dict = {"train_data": train, "val_data": val, "epochs": args.epochs,
                     "batch_size": args.batch, "workers": args.workers,
                     "checkpoint_dir": Path(args.output) / name}
    if name == "baseline-strong":
        options["strong_augment"] = True
    elif name == "recipe" or name in REMOVALS:
        options["recipe"] = args.recipe
        options["recipe_options"] = REMOVALS.get(name, {})
    elif name != "baseline":
        raise SystemExit(f"unknown variant {name!r}; choose from baseline, baseline-strong, "
                         f"recipe, {', '.join(REMOVALS)}")
    if args.device == "cpu":
        options["device"] = "cpu"
    start = time.perf_counter()
    detector.train(**options)
    minutes = (time.perf_counter() - start) / 60
    metrics = detector.evaluate(val, batch_size=args.batch)
    images = [str(val.image_path(s)) for s in val.samples[: args.latency_images]]
    return {"variant": name, "map50_95": round(metrics.map50_95, 4),
            "map50": round(metrics.map50, 4), "precision": round(metrics.precision, 4),
            "recall": round(metrics.recall, 4), "train_minutes": round(minutes, 2),
            "latency_ms": round(latency_ms(detector, images, args.repeats), 2)}


def table(rows: list[dict]) -> str:
    base = next((r["map50_95"] for r in rows if r["variant"] == "recipe"), None)
    lines = ["| variant | mAP@50:95 | vs recipe | mAP@50 | P | R | latency ms | train min |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        delta = "" if base is None or r["variant"] == "recipe" else f"{r['map50_95'] - base:+.4f}"
        lines.append(f"| {r['variant']} | {r['map50_95']:.4f} | {delta} | {r['map50']:.4f} | "
                     f"{r['precision']:.4f} | {r['recall']:.4f} | {r['latency_ms']:.2f} | "
                     f"{r['train_minutes']:.1f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="lofop-n")
    parser.add_argument("--data", default="coco128", help="dataset-hub name or data YAML")
    parser.add_argument("--recipe", default="coco", choices=["coco", "finetune"])
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--latency-images", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", default="runs/recipe-ablation")
    parser.add_argument("--synthetic", action="store_true",
                        help="shapes dataset at 128 px: checks the script, not the recipe")
    args = parser.parse_args(argv)
    if args.synthetic:
        args.imgsz = 128
    Path(args.output).mkdir(parents=True, exist_ok=True)
    train, val = load_data(args)
    rows = []
    for name in args.variants:
        print(f"=== {name}", flush=True)
        rows.append(run_variant(name, args, train, val))
        print(json.dumps(rows[-1]), flush=True)
    report = Path(args.output) / "ablation.json"
    report.write_text(json.dumps({"model": args.model, "data": args.data,
                                  "epochs": args.epochs, "rows": rows}, indent=2))
    markdown = table(rows)
    (Path(args.output) / "ablation.md").write_text(markdown + "\n")
    print(markdown)
    print("saved", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
