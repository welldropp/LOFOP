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
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "lofop" / "configs" / "weights.json"


def sha256(path: Path) -> str:
    from lofop.weights import file_sha256

    return file_sha256(path)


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


def main(argv: list[str] | None = None) -> int:
    from lofop.weights import build_release, update_manifest, upload_release

    args = parse_args(argv)
    release = build_release(args.checkpoint, args.out_dir, variant=args.variant,
                            image_size=args.image_size, fuse=not args.unfused)
    for path in release.files:
        print(f"{release.checksums[path.name]}  {path}")
    if args.update_manifest:
        written = update_manifest(release, MANIFEST, args.repo)
        print(f"recorded in {written.relative_to(ROOT)}")
    if args.no_upload:
        print("--no-upload: files kept in", args.out_dir)
        return 0
    for url in upload_release(release, args.repo, token=args.token):
        print(f"uploaded {url}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
