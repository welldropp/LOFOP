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

``scripts/publish_weights.py`` produces and uploads these files.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from lofop.core.exceptions import LofopError
from lofop.core.logging import get_logger

__all__ = [
    "DEFAULT_HUB_REPO",
    "DEFAULT_HUB_URL",
    "hub_file_url",
    "pretrained_weights",
    "resolve_weights",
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
        if expected is None or _sha256(target) == expected:
            return target
        logger.warning("%s does not match its released checksum; downloading it again", target)
        target.unlink()
    return _download(filename, target, expected)


def _download(filename: str, target: Path, expected: str | None) -> Path:
    from lofop.data.hub import download_file

    url = hub_file_url(filename)
    headers = _auth_headers()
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
                    _sha256(target))
    return target


def _auth_headers() -> dict[str, str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: D102 - keep the first response
        return None


def _probe(url: str, filename: str, headers: dict[str, str]) -> str | None:
    """Check the hub has ``filename``; return the SHA-256 it reports, if any.

    The hub answers a ``HEAD`` on a large file with a redirect to its storage
    and the file's SHA-256 in ``X-Linked-Etag``; the redirect is not followed.
    """
    from lofop.version import __version__

    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": f"lofop/{__version__}", **headers},
    )
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        response = opener.open(request, timeout=30)
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            response = exc
        elif exc.code in (401, 403, 404):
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
