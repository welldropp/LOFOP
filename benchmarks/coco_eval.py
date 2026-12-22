"""Score models on COCO val2017 with the official protocol and pycocotools.

The one way to a LOFOP accuracy number that gets published: every model runs
through ``evaluate(protocol="coco")`` (scores from 0.001, the best 100
detections per image, original pixels) and pycocotools computes AP, AP50,
AP75 and the AP of small, medium and large objects, for a segmentation model
also those of its masks. Without pycocotools the
script stops instead of falling back to LOFOP's own evaluator. The JSON
records what is needed to repeat the measurement.

Usage::

    pip install "lofop[coco]"
    python benchmarks/coco_eval.py runs/train/best.pt dfine-n -o results/coco.json
    python benchmarks/coco_eval.py dfine-n --annotations instances_val2017.json \
        --images val2017 --limit 500
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from lofop import LOFOP, __version__  # noqa: E402
from lofop.data import Dataset, load_dataset  # noqa: E402
from lofop.training.coco import (  # noqa: E402
    COCO_MAX_DETECTIONS,
    COCO_SCORE_THRESHOLD,
    pycocotools_version,
)

COLUMNS = {"AP": "map50_95", "AP50": "map50", "AP75": "map75", "APs": "map_small",
           "APm": "map_medium", "APl": "map_large"}


def _commit() -> str | None:
    """The checked-out commit, marked when the working tree differs from it."""
    try:
        done = subprocess.run(["git", "describe", "--always", "--dirty", "--exclude", "*"],
                              cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip() or None


def _dataset(args: argparse.Namespace) -> Dataset:
    if args.annotations:
        dataset = load_dataset("coco", args.annotations, image_root=args.images)
    else:
        from lofop.sdk import _load_split

        dataset = _load_split(args.data, args.split)
    if args.limit:
        dataset.samples = dataset.samples[: args.limit]
    return dataset


def _numbers(metrics, prefix: str = "") -> dict:
    values = {column: getattr(metrics, prefix + key) for column, key in COLUMNS.items()}
    return {column: None if value is None else round(value, 4)
            for column, value in values.items()}


def score(name: str, dataset: Dataset, device: str | None = None) -> dict:
    """One model's row: its AP numbers (``masks``: those of its masks) and how measured."""
    model = LOFOP(name, **({"device": device} if device else {}))
    start = time.perf_counter()
    metrics = model.evaluate(dataset, protocol="coco")
    return {
        "model": str(name),
        **_numbers(metrics),
        **({} if metrics.mask_map50 is None else {"masks": _numbers(metrics, "mask_")}),
        "evaluator": metrics.evaluator, "image_size": getattr(model, "image_size", None),
        "device": str(getattr(model, "device", "cpu")),
        "seconds": round(time.perf_counter() - start, 1),
    }


def render(result: dict) -> str:
    """The rows as a markdown table, in points of AP as papers print them."""
    lines = ["| Model | " + " | ".join(COLUMNS) + " |", "|---|" + "---:|" * len(COLUMNS)]
    for row in result["models"]:
        for name, scores in ((row["model"], row), (f"{row['model']} (masks)", row.get("masks"))):
            if scores:
                cells = ["-" if scores[c] is None else f"{scores[c] * 100:.1f}" for c in COLUMNS]
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + (
        f"\n\n{result['images']} images of {result['dataset']}; "
        f"{result['models'][0]['evaluator']}; scores from {COCO_SCORE_THRESHOLD}, "
        f"at most {COCO_MAX_DETECTIONS} detections per image."
    )


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", help="model names or checkpoint paths")
    parser.add_argument("--data", default="coco", help="dataset-hub name or data: YAML")
    parser.add_argument("--split", default="val", help="split of --data")
    parser.add_argument("--annotations", help="COCO annotation file, instead of --data")
    parser.add_argument("--images", help="image directory of --annotations")
    parser.add_argument("--limit", type=int, default=0,
                        help="only the first N images (a check, not a COCO result)")
    parser.add_argument("--device", default=None)
    parser.add_argument("-o", "--output", type=Path, help="write the result as JSON")
    args = parser.parse_args(argv)
    if pycocotools_version() is None:
        parser.error('published numbers need pycocotools: pip install "lofop[coco]"')
    dataset = _dataset(args)
    result = {
        "dataset": dataset.name, "images": len(dataset.samples), "protocol": "coco",
        "score_threshold": COCO_SCORE_THRESHOLD, "max_detections": COCO_MAX_DETECTIONS,
        "lofop": __version__, "commit": _commit(), "torch": torch.__version__,
        "python": platform.python_version(),
        "models": [score(name, dataset, args.device) for name in args.models],
    }
    print(render(result))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    main()
