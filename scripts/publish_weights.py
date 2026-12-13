#!/usr/bin/env python3
"""Publish a trained LOFOP checkpoint to the weights hub in one command.

    python scripts/publish_weights.py runs/train/best.pt
    python scripts/publish_weights.py runs/train/best.pt --variant lofop-s --no-upload

Steps:

1. load the checkpoint (``LOFOP(path)``) and fuse it for inference;
2. save ``<variant>.pt`` and export ``<variant>.onnx`` into ``--out-dir``;
3. reload both and check they give the same outputs as the fused model;
4. print each file's SHA-256 (``--update-manifest`` also records them in
   ``lofop/configs/weights.json``, so releases verify downloads against them);
5. upload both files to the hub repository (default ``tedo001/LOFOPV1-WEIGHTS``)
   with ``huggingface_hub.HfApi``. The token comes from ``--token``,
   ``$HF_TOKEN`` or a prior ``huggingface-cli login``.

A fused checkpoint is inference-only: ``train()`` refuses it. Pass
``--unfused`` to publish a ``.pt`` that can be fine-tuned instead (the ONNX
graph is merged either way).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "lofop" / "configs" / "weights.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    from lofop.weights import DEFAULT_HUB_REPO

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path, help="trained .pt (e.g. runs/train/best.pt)")
    parser.add_argument("--variant", help="published name, e.g. lofop-n "
                        "(default: the name recorded in the checkpoint)")
    parser.add_argument("--repo", default=DEFAULT_HUB_REPO, help="hub repository id")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/publish"))
    parser.add_argument("--image-size", type=int, default=None,
                        help="ONNX input size (default: the checkpoint's)")
    parser.add_argument("--unfused", action="store_true",
                        help="publish a trainable (unfused) .pt")
    parser.add_argument("--token", default=None, help="hub token (default: $HF_TOKEN / login)")
    parser.add_argument("--no-upload", action="store_true",
                        help="build and check the files without uploading them")
    parser.add_argument("--update-manifest", action="store_true",
                        help="record the SHA-256 sums in lofop/configs/weights.json")
    return parser.parse_args(argv)


def build(args: argparse.Namespace) -> tuple[str, list[Path]]:
    """Write ``<variant>.pt`` and ``<variant>.onnx``; return the variant and the files."""
    import numpy as np

    from lofop import LOFOP, Detector
    from lofop.core.exceptions import LofopError
    from lofop.zoo import native_variant, public_name

    model = LOFOP(args.checkpoint)
    if not isinstance(model, Detector):
        raise LofopError("publish_weights.py takes a PyTorch .pt checkpoint",
                         context={"checkpoint": str(args.checkpoint)})
    stem = native_variant(args.variant or model.name)
    if stem is None:
        raise LofopError(
            "Name the published variant with --variant (e.g. lofop-n); the checkpoint "
            "does not record a known one", context={"recorded": model.name},
        )
    variant = public_name(stem)
    if not args.unfused:
        model.fuse()
    model.name = variant  # the record a downloaded checkpoint reports
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    pt_path = model.save(out / f"{variant}.pt")
    onnx_path = Path(model.export(out / f"{variant}.onnx", image_size=args.image_size))

    # Both files must reproduce the model that was just published.
    size = args.image_size or model.image_size
    image = (np.random.default_rng(0).random((size, size, 3)) * 255).astype(np.uint8)
    reference = model.predict(image, conf=0.0)[0]
    for path in (pt_path, onnx_path):
        reloaded = LOFOP(path).predict(image, conf=0.0)[0]
        same = reloaded.labels == reference.labels and np.allclose(
            np.asarray(reloaded.boxes, dtype=float).reshape(-1, 4),
            np.asarray(reference.boxes, dtype=float).reshape(-1, 4), atol=1e-2,
        )
        if not same:
            raise LofopError(f"{path.name} does not reproduce the model's detections")
    return variant, [pt_path, onnx_path]


def update_manifest(files: list[Path], checksums: dict[str, str], repo: str) -> None:
    data = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}
    data["repository"] = repo
    data.setdefault("sha256", {}).update({path.name: checksums[path.name] for path in files})
    data["sha256"] = dict(sorted(data["sha256"].items()))
    MANIFEST.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"recorded in {MANIFEST.relative_to(ROOT)}")


def upload(files: list[Path], repo: str, token: str | None, variant: str) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("uploading needs huggingface_hub: pip install huggingface_hub") from exc
    from lofop.version import __version__

    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", exist_ok=True)
    for path in files:
        api.upload_file(
            path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo,
            repo_type="model",
            commit_message=f"Upload {path.name} ({variant}, LOFOP {__version__})",
        )
        print(f"uploaded {path.name} -> https://huggingface.co/{repo}/blob/main/{path.name}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    variant, files = build(args)
    checksums = {path.name: sha256(path) for path in files}
    for path in files:
        print(f"{checksums[path.name]}  {path}")
    if args.update_manifest:
        update_manifest(files, checksums, args.repo)
    if args.no_upload:
        print("--no-upload: files kept in", args.out_dir)
        return 0
    upload(files, args.repo, args.token, variant)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
