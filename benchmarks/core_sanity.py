"""Phase 1 convergence sanity check: do the core models learn on coco128?

Trains each model briefly on coco128 (or any data spec) from the same seed and
reports, per model: the training loss of the first and last epochs, mAP
before and after, training time, and a pass/fail verdict. A model passes
when its loss falls clearly (last-3-epoch mean below ``--max-loss-ratio`` of
the first epoch) and its mAP@50 rises above its untrained value. Each run's
EMA weights are saved for ``benchmarks/parity_gate.py``.

This is a smoke test of the training path, not a benchmark: coco128 trains
and validates on the same 128 images, and a few CPU epochs say nothing about
final COCO accuracy. Run on a GPU for longer schedules::

    python benchmarks/core_sanity.py --epochs 30 --imgsz 320 --device cpu
    python benchmarks/core_sanity.py --images 16 --epochs 25 --device cpu   # overfit check
    python benchmarks/core_sanity.py --models lofop-n lofop-n-v21 --epochs 100 --imgsz 640
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

#: The Phase 1 core models and their v2.1 variants.
CORE_MODELS = ["lofop-n", "lofop-n-v21", "lofop-s", "lofop-s-v21", "lofop-seg",
               "lofop-seg-v21", "lf-detr-n", "lf-detr-n-v21"]


def run_model(name: str, args, train, val) -> dict:
    import torch

    from lofop import Detector
    from lofop.registries import EVENTS

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    names = [c.name for c in sorted(train.categories, key=lambda c: c.id)]
    detector = Detector(name, class_names=names, image_size=args.imgsz, device=args.device)
    before = detector.evaluate(val, batch_size=args.batch)
    losses: list[float] = []
    subscription = EVENTS.subscribe(
        "train.epoch_end", lambda event: losses.append(float(event.get("loss"))))
    options = {"train_data": train, "val_data": val, "epochs": args.epochs,
               "batch_size": args.batch, "workers": args.workers,
               "checkpoint_dir": Path(args.output) / name}
    if args.device == "cpu":
        options["device"] = "cpu"
    start = time.perf_counter()
    try:
        detector.train(**options)
    finally:
        EVENTS.unsubscribe(subscription)
    minutes = (time.perf_counter() - start) / 60
    after = detector.evaluate(val, batch_size=args.batch)
    weights = detector.save(Path(args.output) / f"{name}.pt")
    tail = losses[-3:] if len(losses) >= 3 else losses
    ratio = (sum(tail) / len(tail)) / losses[0] if losses and losses[0] else float("nan")
    passed = ratio < args.max_loss_ratio and after.map50 > before.map50
    return {
        "model": name, "epochs": len(losses), "first_loss": round(losses[0], 4),
        "last_loss": round(losses[-1], 4), "loss_ratio": round(ratio, 3),
        "map50_before": round(before.map50, 4), "map50": round(after.map50, 4),
        "map50_95": round(after.map50_95, 4), "train_minutes": round(minutes, 1),
        "losses": [round(x, 4) for x in losses], "weights": str(weights),
        "passed": bool(passed),
    }


def table(rows: list[dict]) -> str:
    lines = ["| model | epochs | loss first → last | last-3 / first | mAP@50 before → after "
             "| mAP@50:95 | train min | verdict |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['epochs']} | {r['first_loss']:.3f} → {r['last_loss']:.3f} "
            f"| {r['loss_ratio']:.2f} | {r['map50_before']:.4f} → {r['map50']:.4f} "
            f"| {r['map50_95']:.4f} | {r['train_minutes']:.1f} "
            f"| {'pass' if r['passed'] else 'FAIL'} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="*", default=CORE_MODELS)
    parser.add_argument("--data", default="coco128", help="dataset-hub name or data spec")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cuda", help="cuda, or cpu (explicit, slow)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--images", type=int, default=0,
                        help="train and validate on the first N images only (an overfit "
                             "check that fits a CPU); 0 = all")
    parser.add_argument("--max-loss-ratio", type=float, default=0.8)
    parser.add_argument("--output", default="runs/core_sanity")
    args = parser.parse_args(argv)

    from lofop.sdk import _load_split

    train, val = _load_split(args.data, "train"), _load_split(args.data, "val")
    if args.images:
        from lofop.data import Dataset

        def first(data):
            return Dataset(data.name, data.categories, data.samples[: args.images],
                           image_root=data.image_root)
        train, val = first(train), first(val)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in args.models:
        print(f"== {name}", flush=True)
        rows.append(run_model(name, args, train, val))
        print(table(rows[-1:]), flush=True)
        (output / "core_sanity.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    text = table(rows)
    (output / "core_sanity.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
