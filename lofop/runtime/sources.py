"""Expand a ``predict`` source into individual images, lazily.

One function, :func:`iter_sources`, turns whatever a caller passes to
``predict``/``track`` -- an image path, a directory, a glob pattern, a video
file or stream URL, an in-memory image or array, a batch tensor, or any
iterable of these -- into a stream of ``(image, name)`` pairs, one image at a
time. Nothing is decoded ahead of use, so a folder of 100k images or an
endless camera stream costs one frame of memory.

Torch-free: arrays and tensors are recognized by shape, not by type. Video
decoding uses OpenCV when it is installed and is the only optional piece.
"""

from __future__ import annotations

import glob
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from lofop.core.exceptions import LofopError

__all__ = ["IMAGE_SUFFIXES", "VIDEO_SUFFIXES", "iter_sources"]

IMAGE_SUFFIXES = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
)
VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"})
_STREAM_PREFIXES = ("rtsp://", "rtmp://", "http://", "https://")
#: Scheme, host with login, and the rest of an address. Also of one that LOFOP cannot
#: open, because the error repeats it. ``C:/photos`` and ``//server/share`` are paths.
_ADDRESS = re.compile(
    r"""(
        [^/\\:]*://                        # rtsp://, also with a typing mistake: p://
        | [a-z][a-z0-9+.-]+:[/\\]+         # rtsp:/, because pathlib drops a slash
        | (?![a-z]:[/\\][^:]*\Z)           # no scheme, but user:password@: not C:/me@home
          [/\\]*(?=[^/\\:]*:.*@)
    )([^/\\?#]*)(.*)""",
    re.IGNORECASE | re.DOTALL | re.VERBOSE,
)


def iter_sources(source: Any, *, vid_stride: int = 1) -> Iterator[tuple[Any, str | None]]:
    """Yield ``(image, name)`` for every image ``source`` stands for.

    ``image`` is a path, a PIL image, a LOFOP runtime image, an HWC uint8
    RGB array (video frames) or a CHW tensor; ``name`` is the file name or
    a ``<video stem>_<frame>`` label, and ``None`` for in-memory inputs.

    Accepted sources:

    * a file path (``str``/``Path``) to an image or a video;
    * a directory -- its images and videos, sorted by name, not recursive;
    * a glob pattern such as ``"frames/*.jpg"``;
    * an ``rtsp://``/``http(s)://`` stream or an integer camera index
      (needs OpenCV);
    * a PIL image, a :class:`lofop.runtime.Image`, an array or tensor; a
      4-D batch (``N x ...``) yields each of its N images;
    * any list, tuple, or iterator of the above (generators stay lazy).

    ``vid_stride`` keeps every n-th frame of video files, streams and cameras
    (frame names keep their original index: ``clip_0``, ``clip_3``, ...).
    Skipped frames are grabbed but not decoded, so a stride also saves the
    decode cost. Images, folders of images and in-memory inputs are never
    skipped.

    Raises:
        LofopError: For a path that does not exist or has no images, or a
            video when OpenCV is not installed.
    """
    vid_stride = int(vid_stride)
    if vid_stride < 1:
        raise LofopError("vid_stride must be at least 1", context={"got": vid_stride})
    if isinstance(source, (str, Path)):
        yield from _iter_path(source, vid_stride)
    elif isinstance(source, int) and not isinstance(source, bool):
        yield from _iter_video(source, f"camera{source}", vid_stride)
    elif getattr(source, "ndim", None) == 4:  # batch array / tensor
        for index in range(int(source.shape[0])):
            yield source[index], None
    elif _is_single_image(source):
        yield source, None
    elif isinstance(source, Iterable):
        for item in source:
            yield from iter_sources(item, vid_stride=vid_stride)
    else:
        raise LofopError(
            "Unsupported predict source",
            context={"type": type(source).__name__},
        )


def _is_single_image(source: Any) -> bool:
    """PIL images, LOFOP runtime images, and 2-D/3-D arrays or tensors."""
    if hasattr(source, "getbands"):  # PIL.Image.Image
        return True
    if hasattr(source, "pixels") and hasattr(source, "channels"):  # lofop.runtime.Image
        return True
    return getattr(source, "ndim", None) in (2, 3)


def _without_secrets(source: str) -> str:
    """``source`` for messages and file names, without anything that may be secret.

    Paths come back unchanged. Of an address, the host and the path up to the first
    ``?``, ``#`` or ``name=value`` remain: cameras take the login before an ``@``
    (``rtsp://user:password@camera/live``) or in the path
    (``rtsp://camera/user=admin&password=...``), and services take a token after ``?``.

    An ``@`` behind the host is either part of a query or the end of a password with
    an unescaped ``/``, ``?`` or ``#``. Which one cannot be known, and each reading
    would show the secret of the other, so then nothing of the address is shown.
    """
    match = _ADDRESS.match(source)
    if match is None:
        return source
    scheme, host, rest = match.groups()
    if "@" in rest:
        return f"{scheme}***"
    path = re.split(r"[?#]|[/\\][^/\\?#]*(?:=|%3D)", rest, flags=re.IGNORECASE)[0]
    return scheme + host.rpartition("@")[2] + path


def _iter_path(source: str | Path, vid_stride: int = 1) -> Iterator[tuple[Any, str | None]]:
    text = str(source)
    if text.startswith(_STREAM_PREFIXES):
        address = _without_secrets(text).split("://", 1)[1]
        name = address.partition("/")[2].rsplit("/", 1)[-1]
        yield from _iter_video(text, name or "stream", vid_stride)
        return
    if text.isdigit() and not Path(source).exists():  # "0": a camera index, as on the CLI
        yield from _iter_video(int(text), f"camera{text}", vid_stride)
        return
    path = Path(source)
    if not path.exists() and any(char in text for char in "*?["):
        matches = sorted(Path(p) for p in glob.glob(text) if Path(p).is_file())
        if not matches:
            raise LofopError(
                "No files match the pattern", context={"pattern": _without_secrets(text)}
            )
        for match in matches:
            yield from _iter_path(match, vid_stride)
        return
    if path.is_dir():
        files = sorted(
            p for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES | VIDEO_SUFFIXES
        )
        if not files:
            raise LofopError("Directory holds no images or videos", context={"path": text})
        for file in files:
            yield from _iter_path(file, vid_stride)
        return
    if not path.is_file():
        raise LofopError("Source not found", context={"path": _without_secrets(text)})
    if path.suffix.lower() in VIDEO_SUFFIXES:
        yield from _iter_video(str(path), path.stem, vid_stride)
        return
    yield path, str(path)


def _iter_video(target: str | int, stem: str, stride: int = 1) -> Iterator[tuple[Any, str]]:
    """Decode every ``stride``-th frame with OpenCV, as RGB uint8 arrays."""
    shown = _without_secrets(str(target))
    try:
        import cv2
    except ModuleNotFoundError as exc:
        raise LofopError(
            "Reading video files, streams or cameras needs OpenCV: "
            "pip install opencv-python-headless (or pass decoded frames instead)",
            context={"source": shown},
        ) from exc
    capture = cv2.VideoCapture(target)
    if not capture.isOpened():
        raise LofopError("Cannot open video source", context={"source": shown})
    try:
        index = 0
        while True:
            if index % stride:
                # grab() advances without decoding: skipped frames are cheap.
                if not capture.grab():
                    break
                index += 1
                continue
            ok, frame = capture.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), f"{stem}_{index}"
            index += 1
    finally:
        capture.release()
