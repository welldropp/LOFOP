"""Pretrained weights from the LOFOP model hub (torch-free).

``LOFOP("lofop-n.pt")`` and ``LOFOP("lofop-n.onnx")`` resolve their file in
this order:

1. the path itself, when it exists;
2. the weights cache, ``~/.cache/lofop/weights/`` (``$LOFOP_WEIGHTS_DIR``);
3. a download from the hub repository ``tedo001/LOFOPV1-WEIGHTS`` on
   ``https://huggingface.co`` (``$LOFOP_HUB_URL``, ``$LOFOP_HUB_REPO``).

Downloads resume after an interruption and are verified with SHA-256: against
``lofop/configs/weights.json`` when the release lists the file, otherwise
against the hash the hub reports for it. A file the hub does not have yet
raises :class:`~lofop.core.exceptions.LofopError` that says so.

Publishing: :func:`build_release` turns a trained checkpoint into the two hub
files (fused ``<variant>.pt`` and ``<variant>.onnx``, checked against the model)
and :func:`upload_release` uploads them; ``scripts/publish_weights.py`` is the
command-line front end.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lofop.core.exceptions import LofopError
from lofop.core.logging import get_logger

__all__ = [
    "DEFAULT_HUB_REPO",
    "DEFAULT_HUB_URL",
    "Release",
    "build_release",
    "file_sha256",
    "hub_file_url",
    "pretrained_weights",
    "resolve_weights",
    "update_manifest",
    "upload_release",
    "weight_checksums",
    "weights_dir",
]

logger = get_logger(__name__)

DEFAULT_HUB_URL = "https://huggingface.co"
DEFAULT_HUB_REPO = "tedo001/LOFOPV1-WEIGHTS"
_SUFFIXES = (".pt", ".onnx")
_MANIFEST = Path(__file__).resolve().parent / "configs" / "weights.json"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def weights_dir() -> Path:
    """The weights cache: ``$LOFOP_WEIGHTS_DIR``, else ``~/.cache/lofop/weights``."""
    configured = os.environ.get("LOFOP_WEIGHTS_DIR")
    return Path(configured).expanduser() if configured else (
        Path.home() / ".cache" / "lofop" / "weights"
    )


def _hub() -> tuple[str, str, str]:
    url = os.environ.get("LOFOP_HUB_URL", DEFAULT_HUB_URL).rstrip("/")
    repo = os.environ.get("LOFOP_HUB_REPO", DEFAULT_HUB_REPO).strip("/")
    revision = os.environ.get("LOFOP_HUB_REVISION", "main")
    return url, repo, revision


def hub_file_url(filename: str) -> str:
    """Download URL of ``filename`` in the hub repository."""
    url, repo, revision = _hub()
    quoted = urllib.parse.quote(filename)
    return f"{url}/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{quoted}"


def weight_checksums() -> dict[str, str]:
    """The SHA-256 of each released weights file, from ``configs/weights.json``."""
    try:
        data = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    return {str(k): str(v).lower() for k, v in data.get("sha256", {}).items()}


def resolve_weights(model: str | Path) -> Path | None:
    """The local file for ``model``, downloading a hub file when needed.

    Returns:
        The existing path; the cached or downloaded file for a variant name
        with a ``.pt`` / ``.onnx`` suffix (``"lofop-n.pt"``, also older
        aliases such as ``"lofop-detect-n.onnx"``); or ``None`` when
        ``model`` is neither (the caller reports a missing file).

    Raises:
        LofopError: The hub does not have the file yet, cannot be reached,
            or served a file whose checksum does not match.
    """
    path = Path(str(model))
    if path.is_file():
        return path
    suffix = path.suffix.lower()
    suffix = ".pt" if suffix == ".pth" else suffix  # the hub publishes .pt checkpoints
    if suffix not in _SUFFIXES or path.parent != Path("."):
        return None  # a missing path elsewhere is not a hub name
    from lofop.zoo import native_variant, public_name

    stem = native_variant(path.name)
    if stem is None:
        return None
    return pretrained_weights(public_name(stem), suffix)


def pretrained_weights(variant: str, suffix: str = ".pt") -> Path:
    """The cached (or freshly downloaded) hub file ``<variant><suffix>``.

    ``variant`` is a canonical name such as ``"lofop-n"``.
    """
    filename = f"{variant}{suffix}"
    target = weights_dir() / filename
    expected = weight_checksums().get(filename)
    if target.is_file():
        if expected is None or file_sha256(target) == expected:
            return target
        logger.warning("%s does not match its released checksum; downloading it again", target)
        target.unlink()
    return _download(filename, target, expected)


def _download(filename: str, target: Path, expected: str | None) -> Path:
    from lofop.data.hub import download_file

    url = hub_file_url(filename)
    headers = _auth_headers(url)
    hub_hash = _probe(url, filename, headers)
    sha256 = expected or hub_hash
    logger.info("Downloading %s from %s", filename, url)
    try:
        download_file(url, target, sha256=sha256, label=filename, headers=headers)
    except LofopError as exc:
        raise LofopError(
            f"Could not download {filename} from the LOFOP hub: {exc}",
            context={"url": url, "cache": str(target.parent)},
        ) from exc
    if sha256 is None:
        logger.info("%s sha256 %s (no published checksum to compare)", filename,
                    file_sha256(target))
    return target


def _auth_headers(url: str) -> dict[str, str]:
    """The Hugging Face token, unless it would travel unencrypted to another machine."""
    address = urllib.parse.urlsplit(url)
    if address.scheme != "https" and address.hostname not in ("127.0.0.1", "::1", "localhost"):
        return {}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: D102 - keep the first response
        return None


def _head(url: str, headers: dict[str, str]) -> Any:
    """The hub's answer to a ``HEAD``, be it a redirect; other errors raise ``HTTPError``."""
    from lofop.version import __version__

    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": f"lofop/{__version__}", **headers},
    )
    try:
        return urllib.request.build_opener(_NoRedirect).open(request, timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            return exc
        raise


def _probe(url: str, filename: str, headers: dict[str, str]) -> str | None:
    """Check the hub has ``filename``; return the SHA-256 it reports, if any.

    The hub answers a ``HEAD`` on a large file with a redirect to its storage
    and the file's SHA-256 in ``X-Linked-Etag``; that redirect is not followed.
    One without the hash that stays on the hub is: it corrects the spelling of
    the repository name, and says nothing about the file.
    """
    address = url
    try:
        for _ in range(5):
            response = _head(address, headers)
            target = urllib.parse.urljoin(address, response.headers.get("Location") or "")
            same_hub = urllib.parse.urlsplit(target)[:2] == urllib.parse.urlsplit(address)[:2]
            if target == address or not same_hub or response.headers.get("X-Linked-Etag"):
                break
            response.close()
            address = target
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403, 404):
            _, repo, revision = _hub()
            raise LofopError(
                f"{filename} has not been uploaded to the LOFOP hub yet ({repo}, "
                f"revision {revision}; for a private repository set HF_TOKEN). Train "
                f"it, or build the architecture with untrained weights: "
                f"LOFOP({Path(filename).stem!r})",
                context={"url": url, "http_status": exc.code},
            ) from exc
        else:
            raise LofopError(
                f"The LOFOP hub answered HTTP {exc.code} for {filename}",
                context={"url": url},
            ) from exc
    except (urllib.error.URLError, OSError) as exc:
        raise LofopError(
            f"Cannot reach the LOFOP hub to download {filename} "
            f"({getattr(exc, 'reason', exc)}). Copy the file into {weights_dir()} "
            "to use it offline, or set LOFOP_HUB_URL to a mirror",
            context={"url": url},
        ) from exc
    with response:
        etag = (response.headers.get("X-Linked-Etag") or response.headers.get("ETag") or "")
    etag = etag.strip().strip('"').removeprefix("W/").strip('"').lower()
    return etag if _SHA256.match(etag) else None


def file_sha256(path: str | Path) -> str:
    """The SHA-256 of a file, as lowercase hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()



# -- publishing ----------------------------------------------------------------------


@dataclass
class Release:
    """The files :func:`build_release` wrote for one variant."""

    variant: str
    files: list[Path]
    checksums: dict[str, str] = field(default_factory=dict)
    fused: bool = True


def build_release(
    checkpoint: Any,
    out_dir: str | Path,
    *,
    variant: str | None = None,
    image_size: int | None = None,
    fuse: bool = True,
    progress: Callable[[str], None] | None = None,
) -> Release:
    """Write ``<variant>.pt`` and ``<variant>.onnx`` for the hub, and check them.

    Loads ``checkpoint`` (a path, or an already-loaded :class:`lofop.Detector`),
    fuses it unless ``fuse=False`` (a fused ``.pt`` is inference-only;
    unfused, it can be fine-tuned), saves and exports it, reloads both files
    and checks they reproduce the model's detections on a seeded test image,
    then records their SHA-256 sums.

    Raises:
        LofopError: The checkpoint is not a LOFOP PyTorch model, names no
            known variant (pass ``variant``), or a file does not reproduce
            the model.
    """
    import numpy as np

    from lofop import LOFOP, Detector
    from lofop.zoo import native_variant, public_name

    say = progress or (lambda message: None)
    model = checkpoint if isinstance(checkpoint, Detector) else LOFOP(checkpoint)
    if not isinstance(model, Detector):
        raise LofopError("Publishing takes a PyTorch .pt checkpoint",
                         context={"checkpoint": str(checkpoint)})
    stem = native_variant(variant or model.name)
    if stem is None:
        raise LofopError(
            "Name the published variant with --variant (e.g. lofop-n); the checkpoint "
            "does not record a known one", context={"recorded": model.name},
        )
    name = public_name(stem)
    if fuse:
        say("fusing")
        model.fuse()
    model.name = name  # the record a downloaded checkpoint reports
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say(f"saving {name}.pt")
    pt_path = model.save(out / f"{name}.pt")
    say(f"exporting {name}.onnx")
    onnx_path = Path(model.export(out / f"{name}.onnx", image_size=image_size))

    say("checking both files reproduce the model")
    size = image_size or model.image_size
    image = (np.random.default_rng(0).random((size, size, 3)) * 255).astype(np.uint8)
    reference = model.predict(image, conf=0.0)[0]
    for path in (pt_path, onnx_path):
        reloaded = LOFOP(path).predict(image, conf=0.0)[0]
        same = list(reloaded.labels) == list(reference.labels) and np.allclose(
            np.asarray(reloaded.boxes, dtype=float).reshape(-1, 4),
            np.asarray(reference.boxes, dtype=float).reshape(-1, 4), atol=1e-2,
        )
        if not same:
            raise LofopError(f"{path.name} does not reproduce the model's detections")
    files = [pt_path, onnx_path]
    return Release(name, files, {path.name: file_sha256(path) for path in files}, fuse)


def update_manifest(release: Release, manifest: str | Path | None = None,
                    repo: str | None = None) -> Path:
    """Record the release's SHA-256 sums in ``configs/weights.json`` (or ``manifest``)."""
    path = Path(manifest) if manifest is not None else _MANIFEST
    data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    data["repository"] = repo or data.get("repository") or DEFAULT_HUB_REPO
    data.setdefault("sha256", {}).update(release.checksums)
    data["sha256"] = dict(sorted(data["sha256"].items()))
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def upload_release(
    release: Release,
    repo: str = DEFAULT_HUB_REPO,
    *,
    token: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[str]:
    """Upload the release's files to the hub repository; returns their URLs.

    Uses ``huggingface_hub.HfApi`` (``pip install huggingface_hub``); the
    token comes from ``token``, ``$HF_TOKEN`` or a prior ``hf auth login``.
    """
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise LofopError(
            "Uploading needs huggingface_hub: pip install huggingface_hub"
        ) from exc
    from lofop.version import __version__

    say = progress or (lambda message: None)
    api = HfApi(token=token)
    api.create_repo(repo, repo_type="model", exist_ok=True)
    urls = []
    for path in release.files:
        say(f"uploading {path.name}")
        api.upload_file(
            path_or_fileobj=str(path), path_in_repo=path.name, repo_id=repo,
            repo_type="model",
            commit_message=f"Upload {path.name} ({release.variant}, LOFOP {__version__})",
        )
        urls.append(f"https://huggingface.co/{repo}/blob/main/{path.name}")
    return urls
