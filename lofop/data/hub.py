"""Dataset hub: download, extract and prepare public datasets by name.

Each dataset is described by a YAML file in ``lofop/configs/data/`` (where its
files live, which splits need which file, and how to turn the extracted files
into COCO-format annotations LOFOP trains on). :data:`DATASETS` holds them::

    from lofop.data import download_dataset

    coco = download_dataset("coco", splits=("val",))
    val = coco.load("val")                 # a canonical lofop.data.Dataset

    LOFOP("lofop-s").train(data="coco128")  # resolves (and fetches) by name

Downloads resume where they stopped: an interrupted file is kept as
``<name>.part`` and continued with an HTTP ``Range`` request, both across
retries within one call and across calls. Archives (zip, tar, tar.gz) are
extracted with path-traversal checks, and deleted afterwards unless
``keep_archives=True``. A prepared dataset records its splits in
``<root>/<name>/lofop.yaml``, so preparing it again is instant.

Torch-free: the hub uses only the standard library and PyYAML.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from lofop.core.exceptions import DataError
from lofop.core.logging import get_logger
from lofop.data.dataset import Category, Dataset, Sample
from lofop.data.manager import load_dataset, save_dataset

logger = get_logger(__name__)

__all__ = [
    "DATASETS",
    "DEFAULT_ROOT",
    "DatasetFile",
    "DatasetRegistry",
    "DatasetSpec",
    "PreparedDataset",
    "SplitFiles",
    "dataset_root",
    "download_dataset",
    "download_file",
    "expand_data",
    "extract_archive",
    "prepared_dataset",
    "resolve_dataset",
]

DEFAULT_ROOT = "~/.cache/lofop/datasets"
_ROOT_ENV = "LOFOP_DATASETS_DIR"
_RECORD = "lofop.yaml"
_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs" / "data"
_CHUNK = 1 << 20
_RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}


def dataset_root(root: str | Path | None = None) -> Path:
    """The datasets directory: ``root``, else ``$LOFOP_DATASETS_DIR``, else the default."""
    chosen = root if root is not None else os.environ.get(_ROOT_ENV) or DEFAULT_ROOT
    return Path(chosen).expanduser()


# -- dataset descriptions -----------------------------------------------------


@dataclass(frozen=True)
class DatasetFile:
    """One file a dataset downloads.

    Attributes:
        path: Path relative to the dataset's ``base_url``.
        splits: The splits that need this file.
        extract: Unpack it after download (zip / tar / tar.gz); ``False``
            keeps it as is (a JSON file, or an archive read in place).
        extract_to: Directory under the dataset root to unpack or place it in.
        size: Human-readable size, for messages only.
        md5, sha256: Optional checksums, verified after download.
        skip_if_exists: Path under the datasets root that makes this file
            unnecessary when it exists (e.g. an already extracted copy).
    """

    path: str
    splits: tuple[str, ...]
    extract: bool = True
    extract_to: str = "."
    size: str = ""
    md5: str | None = None
    sha256: str | None = None
    skip_if_exists: str | None = None


@dataclass(frozen=True)
class DatasetSpec:
    """A downloadable dataset: where its files are and how to prepare them.

    Loaded from a YAML file in ``lofop/configs/data/`` (see the files there
    for the schema); :meth:`from_mapping` builds one from a dict.
    """

    name: str
    title: str
    description: str
    homepage: str
    license: str
    num_classes: int
    base_url: str
    files: tuple[DatasetFile, ...]
    builder: str
    splits: dict[str, dict[str, Any]]
    size_gb: float = 0.0
    auto_download: bool = False
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # A description can come from anywhere: nothing it names may land outside
        # the datasets directory.
        _inside(self.name, "name")
        for item in self.files:
            _inside(item.path, "files.path")
            _inside(item.extract_to, "files.extract_to")
            if item.skip_if_exists:
                _inside(item.skip_if_exists, "files.skip_if_exists")
        for entry in self.splits.values():
            for key in ("annotations", "images"):
                if key in entry:
                    _inside(entry[key], f"splits.{key}")

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> DatasetSpec:
        """Build a spec from a parsed dataset YAML."""
        try:
            name = str(data["name"])
            files = tuple(_expand_files(data["files"]))
            known = {
                "name", "title", "description", "homepage", "license", "num_classes",
                "base_url", "files", "builder", "splits", "size_gb", "auto_download",
            }
            return cls(
                name=name,
                title=str(data.get("title", name)),
                description=str(data.get("description", "")),
                homepage=str(data.get("homepage", "")),
                license=str(data.get("license", "")),
                num_classes=int(data["num_classes"]),
                base_url=str(data["base_url"]),
                files=files,
                builder=str(data["builder"]),
                splits={str(k): dict(v) for k, v in data["splits"].items()},
                size_gb=float(data.get("size_gb", 0.0)),
                auto_download=bool(data.get("auto_download", False)),
                options={k: v for k, v in data.items() if k not in known},
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise DataError(
                f"Invalid dataset description: {exc}", context={"dataset": data.get("name")},
            ) from exc

    def files_for(self, splits: Iterable[str]) -> list[DatasetFile]:
        """The files the given splits need, in declaration order."""
        wanted = set(splits)
        return [item for item in self.files if wanted.intersection(item.splits)]

    def url(self, file: DatasetFile, mirror: str | None = None) -> str:
        """Download URL of ``file``, from ``mirror`` instead of ``base_url`` if given."""
        return _join_url(mirror or self.base_url, file.path)


def _inside(value: Any, what: str) -> str:
    """``value`` as a relative path that stays in its directory.

    Raises:
        DataError: It is absolute, names a drive, or climbs out with ``..``
            (also percent-encoded, since file paths become part of a URL).
    """
    text = str(value)
    for form in (text, urllib.parse.unquote(text)):
        path = PurePosixPath(form.replace("\\", "/"))
        if path.is_absolute() or ".." in path.parts or re.match("[A-Za-z]:", form):
            raise DataError(f"Unsafe path in {what}: it must stay inside the dataset directory",
                            context={what: text})
    return text


def _expand_files(entries: list[dict[str, Any]]) -> Iterator[DatasetFile]:
    for entry in entries:
        indices = [None]
        if "range" in entry:
            start, stop = (int(v) for v in entry["range"])
            indices = list(range(start, stop + 1))
        for index in indices:
            path = str(entry["path"])
            if index is not None:
                path = path.replace("{i}", str(index))
            yield DatasetFile(
                path=path,
                splits=tuple(entry.get("splits", ())),
                extract=bool(entry.get("extract", _is_archive(path))),
                extract_to=str(entry.get("extract_to", ".")),
                size=str(entry.get("size", "")),
                md5=entry.get("md5"),
                sha256=entry.get("sha256"),
                skip_if_exists=entry.get("skip_if_exists"),
            )


class DatasetRegistry:
    """The datasets :func:`download_dataset` knows, by name.

    The built-in ones load from ``lofop/configs/data/*.yaml`` on first use;
    :meth:`register` adds your own (a :class:`DatasetSpec`, a mapping or a
    YAML path), for example an internal mirror of a private dataset.
    """

    def __init__(self, config_dir: Path | None = None) -> None:
        self._config_dir = config_dir
        self._specs: dict[str, DatasetSpec] = {}
        self._loaded = config_dir is None

    def _load_builtin(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        for path in sorted(self._config_dir.glob("*.yaml")):
            self.register(path, override=True)

    def register(
        self, spec: DatasetSpec | dict[str, Any] | str | Path, *, override: bool = False,
    ) -> DatasetSpec:
        """Add a dataset; ``override=True`` replaces one with the same name."""
        self._load_builtin()
        if isinstance(spec, (str, Path)):
            spec = yaml.safe_load(Path(spec).read_text(encoding="utf-8"))
        if not isinstance(spec, DatasetSpec):
            spec = DatasetSpec.from_mapping(spec)
        if spec.builder not in _BUILDERS:
            raise DataError(
                f"Unknown dataset builder {spec.builder!r}",
                context={"dataset": spec.name, "builders": sorted(_BUILDERS)},
            )
        if spec.name in self._specs and not override:
            raise DataError(
                f"Dataset {spec.name!r} is already registered; pass override=True to replace it",
            )
        self._specs[spec.name] = spec
        return spec

    def get(self, name: str) -> DatasetSpec:
        """The spec registered as ``name`` (case-insensitive)."""
        self._load_builtin()
        spec = self._specs.get(name) or self._specs.get(name.lower())
        if spec is None:
            raise DataError(
                f"Unknown dataset {name!r}; available: {', '.join(self.names())}",
            )
        return spec

    def names(self) -> list[str]:
        self._load_builtin()
        return sorted(self._specs)

    def __contains__(self, name: object) -> bool:
        self._load_builtin()
        return isinstance(name, str) and (name in self._specs or name.lower() in self._specs)

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        return len(self.names())

    def __getitem__(self, name: str) -> DatasetSpec:
        return self.get(name)


# -- prepared datasets ----------------------------------------------------------


@dataclass(frozen=True)
class SplitFiles:
    """One prepared split: COCO-format annotations and the image directory."""

    annotations: Path
    images: Path


@dataclass(frozen=True)
class PreparedDataset:
    """A dataset on disk, ready to train on.

    Every split is COCO-format JSON plus an image directory, whatever the
    dataset's original format.
    """

    name: str
    root: Path
    splits: dict[str, SplitFiles]
    num_classes: int

    def load(self, split: str = "train") -> Dataset:
        """Load one split as a canonical :class:`~lofop.data.Dataset`."""
        files = self.split(split)
        return load_dataset(
            "coco", files.annotations, image_root=files.images, name=f"{self.name}-{split}",
        )

    def split(self, split: str) -> SplitFiles:
        if split not in self.splits:
            raise DataError(
                f"Dataset {self.name!r} has no prepared {split!r} split; prepared: "
                f"{', '.join(sorted(self.splits)) or 'none'}. Download it with "
                f"download_dataset({self.name!r}, splits=({split!r},))",
            )
        return self.splits[split]

    def data_spec(self) -> dict[str, Any]:
        """The ``data:`` mapping :meth:`lofop.Detector.train` reads."""
        spec: dict[str, Any] = {"format": "coco", "name": self.name}
        for split, key in (("train", "train"), ("val", "val")):
            if split in self.splits:
                spec[f"{key}_source"] = str(self.splits[split].annotations)
                spec[f"{key}_image_root"] = str(self.splits[split].images)
        return spec


def prepared_dataset(name: str, root: str | Path | None = None) -> PreparedDataset | None:
    """The prepared copy of ``name`` under ``root``, or ``None`` if there is none."""
    spec = DATASETS.get(name)
    dest = dataset_root(root) / spec.name
    record_path = dest / _RECORD
    if not record_path.is_file():
        return None
    record = yaml.safe_load(record_path.read_text(encoding="utf-8")) or {}
    splits = {}
    for split, entry in (record.get("splits") or {}).items():
        files = SplitFiles(dest / entry["annotations"], dest / entry["images"])
        if files.annotations.is_file():
            splits[split] = files
    if not splits:
        return None
    return PreparedDataset(spec.name, dest, splits, spec.num_classes)


def _write_record(spec: DatasetSpec, dest: Path, splits: dict[str, SplitFiles]) -> None:
    from lofop.version import __version__

    record_path = dest / _RECORD
    record = {}
    if record_path.is_file():
        record = yaml.safe_load(record_path.read_text(encoding="utf-8")) or {}
    entries = dict(record.get("splits") or {})
    for split, files in splits.items():
        entries[split] = {
            "annotations": files.annotations.relative_to(dest).as_posix(),
            "images": files.images.relative_to(dest).as_posix(),
        }
    record.update({
        "name": spec.name, "format": "coco", "lofop_version": __version__,
        "num_classes": spec.num_classes, "splits": entries,
    })
    record_path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")


# -- public entry points --------------------------------------------------------


def download_dataset(
    name: str,
    root: str | Path | None = None,
    splits: Iterable[str] = ("train", "val"),
    *,
    mirror: str | None = None,
    keep_archives: bool = False,
    retries: int = 5,
    force: bool = False,
) -> PreparedDataset:
    """Download, extract and prepare a registered dataset.

    Args:
        name: A name in :data:`DATASETS` (``coco``, ``coco128``, ``voc``,
            ``objects365``, or one you registered).
        root: Datasets directory; defaults to ``$LOFOP_DATASETS_DIR`` or
            ``~/.cache/lofop/datasets``. The dataset goes to ``root/name``.
        splits: The splits to prepare. Only the files they need download.
        mirror: Base URL to download from instead of the dataset's own
            (same relative paths), e.g. an internal mirror.
        keep_archives: Keep archives after extracting them.
        retries: Attempts per file; each retry resumes the partial download.
        force: Prepare again even if the splits are already prepared.

    Returns:
        The :class:`PreparedDataset`.

    Raises:
        DataError: Unknown dataset or split, a download that keeps failing,
            a checksum mismatch, or an unsafe archive.
    """
    spec = DATASETS.get(name)
    wanted = tuple(dict.fromkeys(splits))
    unknown = [s for s in wanted if s not in spec.splits]
    if not wanted or unknown:
        raise DataError(
            f"Dataset {spec.name!r} has splits {sorted(spec.splits)}; got {list(wanted)}",
        )
    base = dataset_root(root)
    dest = base / spec.name
    existing = None if force else prepared_dataset(spec.name, base)
    if existing is not None and all(s in existing.splits for s in wanted):
        logger.info("%s is already prepared at %s", spec.title, dest)
        return existing

    dest.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Preparing %s (%s) in %s. License: %s", spec.title, ", ".join(wanted), dest,
        spec.license or "see " + spec.homepage,
    )
    _warn_on_disk_space(spec, base)
    context = _BuildContext(spec, base, dest, mirror, keep_archives, retries)
    for item in spec.files_for(wanted):
        context.fetch(item)
    prepared = _BUILDERS[spec.builder](context, wanted)
    _write_record(spec, dest, prepared)
    result = prepared_dataset(spec.name, base)
    assert result is not None
    logger.info("%s is ready: %s", spec.title, ", ".join(
        f"{s} -> {f.annotations}" for s, f in sorted(result.splits.items())
    ))
    return result


def resolve_dataset(
    name: str,
    root: str | Path | None = None,
    splits: Iterable[str] = ("train", "val"),
    *,
    download: bool | None = None,
) -> PreparedDataset:
    """The prepared dataset ``name``, downloading it when that is allowed.

    Large datasets are never fetched as a side effect: unless ``download`` is
    ``True``, only datasets marked ``auto_download`` (``coco128``) download
    here, and a missing large one raises a :class:`DataError` that says how
    to download it.
    """
    spec = DATASETS.get(name)
    wanted = tuple(splits)
    existing = prepared_dataset(spec.name, root)
    if existing is not None and all(s in existing.splits for s in wanted):
        return existing
    allowed = spec.auto_download if download is None else download
    if not allowed:
        raise DataError(
            f"{spec.title} ({spec.size_gb:g} GB) is not downloaded yet, and LOFOP does not "
            f"fetch large datasets implicitly. Download it first: "
            f"`lofop dataset download --name {spec.name}` or "
            f"lofop.data.download_dataset({spec.name!r})",
            context={"root": str(dataset_root(root) / spec.name)},
        )
    return download_dataset(spec.name, root, wanted)


def expand_data(data: Any, splits: Iterable[str] = ("train", "val")) -> Any:
    """Resolve dataset-hub references in a ``data:`` value.

    ``"coco128"`` becomes the prepared dataset's ``data:`` mapping, and a
    mapping with a ``dataset`` key (``{"dataset": "coco", "image_size": 640}``)
    gets that mapping merged under its other keys. Anything else is returned
    unchanged. Missing datasets resolve as in :func:`resolve_dataset`.
    """
    if isinstance(data, str) and not Path(data).exists() and data in DATASETS:
        return resolve_dataset(data, splits=splits).data_spec()
    if hasattr(data, "keys") and "dataset" in data:
        own = {key: data[key] for key in data.keys() if key != "dataset"}
        return {**resolve_dataset(str(data["dataset"]), splits=splits).data_spec(), **own}
    return data


# -- downloading ------------------------------------------------------------------


def download_file(
    url: str,
    path: str | Path,
    *,
    retries: int = 5,
    md5: str | None = None,
    sha256: str | None = None,
    timeout: float = 60.0,
    label: str | None = None,
    headers: dict[str, str] | None = None,
) -> Path:
    """Download ``url`` to ``path``, resuming a partial ``path.part`` file.

    A partial download is continued with an HTTP ``Range`` request; a server
    that ignores ranges is read again from the start. Network errors and
    retryable HTTP statuses are retried up to ``retries`` times, each attempt
    resuming from where the previous one stopped. Progress is logged at
    most every few seconds.

    ``headers`` are sent with every request (e.g. an ``Authorization`` token).

    Returns:
        ``path``, once complete and (if given) checksum-verified.
    """
    path = Path(path)
    if path.is_file():
        try:
            _verify(path, md5=md5, sha256=sha256, url=url)
        except DataError:
            logger.warning("%s does not match its published checksum; downloading it again", path)
        else:
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    label = label or PurePosixPath(urllib.parse.urlsplit(url).path).name
    attempts = max(1, int(retries))
    for attempt in range(1, attempts + 1):
        try:
            _fetch_once(url, part, timeout=timeout, label=label, headers=headers)
            break
        except _Retryable as exc:
            if attempt == attempts:
                raise DataError(
                    f"Download failed after {attempts} attempts: {exc.reason}. Run the "
                    "same command again to resume",
                    context={"url": url, "partial_bytes": _size(part)},
                ) from exc
            delay = min(2 ** (attempt - 1), 30)
            logger.warning(
                "%s: %s; resuming from %s in %ds (attempt %d of %d)",
                label, exc.reason, _human_bytes(_size(part)), delay, attempt + 1, attempts,
            )
            time.sleep(delay)
    _verify(part, md5=md5, sha256=sha256, url=url)
    os.replace(part, path)
    return path


class _Retryable(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _SameHostAuth(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but keep ``Authorization`` on the original host.

    Model hubs answer a download with a redirect to signed storage URLs; the
    token must not travel there (it leaks, and the storage rejects a second
    credential). Nor may it travel unencrypted: a redirect from ``https`` to
    ``http`` drops it even on the same host.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None:
            old_url, new_url = (urllib.parse.urlsplit(url) for url in (req.full_url, newurl))
            downgraded = old_url.scheme == "https" and new_url.scheme != "https"
            if new_url.netloc != old_url.netloc or downgraded:
                new.remove_header("Authorization")
        return new


_OPENER = urllib.request.build_opener(_SameHostAuth)


def _fetch_once(
    url: str, part: Path, *, timeout: float, label: str,
    headers: dict[str, str] | None = None,
) -> None:
    from lofop.version import __version__

    offset = _size(part)
    headers = {"User-Agent": f"lofop/{__version__}", **(headers or {})}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)
    try:
        response = _OPENER.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and offset:
            # The partial file is as long as (or longer than) the resource:
            # start over rather than guess which bytes are right.
            part.unlink()
            raise _Retryable("the server refused to resume (HTTP 416)") from exc
        if exc.code in _RETRYABLE_HTTP:
            raise _Retryable(f"HTTP {exc.code}") from exc
        raise DataError(f"Download failed: HTTP {exc.code} {exc.reason}",
                        context={"url": url}) from exc
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise _Retryable(f"cannot connect ({reason})") from exc

    with response:
        status = getattr(response, "status", 200)
        if offset and status == 206:
            start = _content_range_start(response.headers.get("Content-Range", ""))
            if start != offset:
                part.unlink()
                raise _Retryable("the server resumed at the wrong offset")
            mode = "ab"
        else:
            if offset:
                logger.info("%s: the server does not support resuming; starting over", label)
            offset, mode = 0, "wb"
        length = response.headers.get("Content-Length")
        total = offset + int(length) if length and length.isdigit() else None
        progress = _Progress(label, total, offset)
        received = offset
        try:
            with open(part, mode) as handle:
                while True:
                    chunk = response.read(_CHUNK)
                    if not chunk:
                        break
                    handle.write(chunk)
                    received += len(chunk)
                    progress.update(received)
        except (OSError, http.client.HTTPException) as exc:
            raise _Retryable(f"the connection dropped ({exc.__class__.__name__})") from exc
        if total is not None and received < total:
            raise _Retryable(f"the connection closed early ({received} of {total} bytes)")
        progress.done(received)


def _content_range_start(value: str) -> int | None:
    # "bytes 100-199/200"
    try:
        return int(value.split()[1].split("-")[0])
    except (IndexError, ValueError):
        return None


def _verify(path: Path, *, md5: str | None, sha256: str | None, url: str) -> None:
    for algorithm, expected in (("md5", md5), ("sha256", sha256)):
        if not expected:
            continue
        digest = hashlib.new(algorithm)
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(_CHUNK), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != expected.lower():
            path.unlink()
            raise DataError(
                f"{algorithm} checksum mismatch; the partial file was deleted, run again "
                "to download it afresh",
                context={"url": url, "expected": expected, "got": digest.hexdigest()},
            )


class _Progress:
    """Logs download progress at most every ``interval`` seconds."""

    def __init__(self, label: str, total: int | None, start: int, interval: float = 5.0) -> None:
        self.label, self.total, self.start = label, total, start
        self.interval = interval
        self.began = self.last = time.monotonic()
        what = _human_bytes(total) if total else "unknown size"
        resumed = f", resuming at {_human_bytes(start)}" if start else ""
        logger.info("Downloading %s (%s%s)", label, what, resumed)

    def update(self, received: int) -> None:
        now = time.monotonic()
        if now - self.last < self.interval:
            return
        self.last = now
        rate = (received - self.start) / max(now - self.began, 1e-6)
        if self.total:
            eta = (self.total - received) / rate if rate > 0 else float("inf")
            logger.info(
                "%s: %.1f%% (%s of %s, %s/s, %s left)", self.label,
                100.0 * received / self.total, _human_bytes(received),
                _human_bytes(self.total), _human_bytes(rate), _human_time(eta),
            )
        else:
            logger.info("%s: %s (%s/s)", self.label, _human_bytes(received), _human_bytes(rate))

    def done(self, received: int) -> None:
        elapsed = time.monotonic() - self.began
        logger.info("%s: done, %s in %s", self.label, _human_bytes(received),
                    _human_time(elapsed))


def _human_bytes(value: float | None) -> str:
    if value is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _human_time(seconds: float) -> str:
    if seconds == float("inf"):
        return "unknown time"
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m {seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h {minutes:02d}m"


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _join_url(base: str, path: str) -> str:
    return base.rstrip("/") + "/" + path.lstrip("/")


def _warn_on_disk_space(spec: DatasetSpec, base: Path) -> None:
    if not spec.size_gb:
        return
    base.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(base).free / 1024**3
    # Archives and their extracted files coexist until extraction finishes.
    if free_gb < 2 * spec.size_gb:
        logger.warning(
            "%s needs about %.0f GB while extracting (%.1f GB download); %s has %.1f GB free",
            spec.title, 2 * spec.size_gb, spec.size_gb, base, free_gb,
        )


# -- extracting -----------------------------------------------------------------


def _is_archive(path: str) -> bool:
    lower = path.lower()
    return lower.endswith((".zip", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz"))


def _safe_member(name: str, archive: Path) -> PurePosixPath | None:
    """The member's relative path, or ``None`` for an entry to skip.

    Raises:
        DataError: A member that would land outside the target directory.
    """
    member = PurePosixPath(name.replace("\\", "/"))
    if member.is_absolute() or ".." in member.parts or (member.parts and ":" in member.parts[0]):
        raise DataError("Unsafe path in archive", context={"archive": str(archive), "member": name})
    if member == PurePosixPath("."):
        return None
    return member


def extract_archive(archive: str | Path, target: str | Path) -> Path:
    """Extract a zip / tar / tar.gz / tar.bz2 / tar.xz archive into ``target``.

    Members with absolute paths or ``..`` components are refused; links and
    device files in tar archives are skipped.
    """
    archive, target = Path(archive), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting %s to %s", archive.name, target)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                if _safe_member(info.filename, archive) is not None:
                    bundle.extract(info, target)
        return target
    try:
        bundle = tarfile.open(archive, "r:*")
    except tarfile.TarError as exc:
        raise DataError(f"Not a zip or tar archive: {exc}",
                        context={"archive": str(archive)}) from exc
    with bundle:
        members = []
        for member in bundle:
            if _safe_member(member.name, archive) is None:
                continue
            if member.isfile() or member.isdir():
                members.append(member)
        if hasattr(tarfile, "data_filter"):
            bundle.extractall(target, members=members, filter="data")
        else:  # pragma: no cover - Python < 3.12 without the backport
            bundle.extractall(target, members=members)
    return target


# -- building splits --------------------------------------------------------------


@dataclass
class _BuildContext:
    spec: DatasetSpec
    base: Path
    dest: Path
    mirror: str | None
    keep_archives: bool
    retries: int

    @property
    def downloads(self) -> Path:
        return self.base / "downloads"

    def download_path(self, url: str) -> Path:
        """Where ``url`` downloads to: shared between datasets by host and path."""
        parts = urllib.parse.urlsplit(url)
        relative = urllib.parse.unquote(parts.path).lstrip("/")
        return self.downloads / parts.netloc.replace(":", "_") / relative

    def fetch(self, item: DatasetFile) -> Path:
        """Download ``item`` (once) and extract or place it."""
        url = self.spec.url(item, self.mirror)
        local = self.download_path(url)
        target = self.dest / item.extract_to
        marker = self.dest / ".lofop" / (item.path.replace("/", "__") + ".done")
        if marker.is_file():
            return local
        if item.skip_if_exists and (self.base / item.skip_if_exists).is_file():
            logger.info("%s: using %s instead of downloading %s", self.spec.name,
                        self.base / item.skip_if_exists, item.path)
            return local
        download_file(url, local, retries=self.retries, md5=item.md5, sha256=item.sha256,
                      label=f"{self.spec.name}: {item.path}")
        if item.extract:
            extract_archive(local, target)
            if not self.keep_archives:
                local.unlink()
        elif not _is_archive(item.path):
            target.mkdir(parents=True, exist_ok=True)
            placed = target / PurePosixPath(item.path).name
            if self.keep_archives:
                shutil.copyfile(local, placed)
            else:
                shutil.move(local, placed)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(url + "\n", encoding="utf-8")
        return local

    def image_url(self, url: str) -> str:
        """Where to fetch the image an annotation file lists as ``url``.

        Addresses under the dataset's ``base_url``, or under the subset's
        ``image_urls`` (the prefix the annotation file was published with),
        come from the mirror when one is set, else from ``base_url``.

        Raises:
            DataError: Not an ``http(s)`` address: an annotation file must not
                make LOFOP copy local files into a dataset.
        """
        base = self.spec.base_url.rstrip("/") + "/"
        published = (self.spec.options.get("subset") or {}).get("image_urls")
        for prefix in filter(None, (base, published)):
            if url.startswith(prefix):
                return _join_url(self.mirror or base, url[len(prefix):])
        if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
            raise DataError("The annotation file lists an image that is not on the web",
                            context={"dataset": self.spec.name, "url": url})
        return url


Builder = Callable[[_BuildContext, tuple[str, ...]], dict[str, SplitFiles]]
_BUILDERS: dict[str, Builder] = {}


def _builder(name: str) -> Callable[[Builder], Builder]:
    def register(fn: Builder) -> Builder:
        _BUILDERS[name] = fn
        return fn
    return register


def _split_files(context: _BuildContext, split: str) -> SplitFiles:
    entry = context.spec.splits[split]
    return SplitFiles(context.dest / entry["annotations"], context.dest / entry["images"])


@_builder("coco")
def _build_coco(context: _BuildContext, splits: tuple[str, ...]) -> dict[str, SplitFiles]:
    """The archives already hold COCO JSON; check it is where the spec says."""
    result = {}
    for split in splits:
        files = _split_files(context, split)
        if not files.annotations.is_file():
            raise DataError("Expected annotations are missing after extraction",
                            context={"split": split, "path": str(files.annotations)})
        result[split] = files
    return result


@_builder("coco_subset")
def _build_coco_subset(context: _BuildContext, splits: tuple[str, ...]) -> dict[str, SplitFiles]:
    """The first ``count`` images of a COCO annotation file, by image id."""
    options = context.spec.options["subset"]
    count = int(options["count"])
    local_coco = context.base / options["coco_annotations"]
    if local_coco.is_file():
        logger.info("Selecting %d images from %s", count, local_coco)
        payload = json.loads(local_coco.read_text(encoding="utf-8"))
    else:
        archive = context.download_path(_join_url(context.mirror or context.spec.base_url,
                                                  options["archive"]))
        logger.info("Selecting %d images from %s (%s); this reads a large JSON file once",
                    count, options["member"], archive.name)
        with zipfile.ZipFile(archive) as bundle:
            payload = json.loads(bundle.read(options["member"]))
    images = sorted(payload["images"], key=lambda image: int(image["id"]))[:count]
    keep = {int(image["id"]) for image in images}
    subset = {
        "info": {"description": f"{context.spec.title}: the first {count} images by id"},
        "licenses": payload.get("licenses", []),
        "images": images,
        "annotations": [a for a in payload["annotations"] if int(a["image_id"]) in keep],
        "categories": payload["categories"],
    }
    del payload
    result = {split: _split_files(context, split) for split in splits}
    for files in result.values():
        files.images.mkdir(parents=True, exist_ok=True)
        for image in images:  # before anything is written: these become file names
            _inside(image["file_name"], "file_name")
        for position, image in enumerate(images, 1):
            url = image.get("coco_url") or _join_url(
                context.spec.base_url, f"train2017/{image['file_name']}")
            download_file(context.image_url(url), files.images / image["file_name"],
                          retries=context.retries,
                          label=f"{context.spec.name}: image {position}/{len(images)}")
        files.annotations.parent.mkdir(parents=True, exist_ok=True)
        files.annotations.write_text(json.dumps(subset), encoding="utf-8")
    return result


@_builder("voc")
def _build_voc(context: _BuildContext, splits: tuple[str, ...]) -> dict[str, SplitFiles]:
    """Merge VOC image sets (``VOC2007/trainval`` ...) into one COCO file per split."""
    from lofop.data.formats.voc import VocAdapter

    class_names = list(context.spec.options["classes"])
    result = {}
    for split in splits:
        files = _split_files(context, split)
        devkit = files.images
        categories = {name: index for index, name in enumerate(class_names)}
        samples: list[Sample] = []
        for image_set in context.spec.splits[split]["sets"]:
            year, set_name = image_set.split("/")
            year_dir = devkit / year
            list_file = year_dir / "ImageSets" / "Main" / f"{set_name}.txt"
            if not list_file.is_file():
                raise DataError("VOC image list missing after extraction",
                                context={"path": str(list_file)})
            for image_id in list_file.read_text(encoding="utf-8").split():
                sample = VocAdapter._parse_annotation(
                    year_dir / "Annotations" / f"{image_id}.xml", categories)
                sample.image = f"{year}/JPEGImages/{sample.image}"
                samples.append(sample)
        extra = [name for name in categories if name not in class_names]
        if extra:
            raise DataError("VOC annotations use classes outside the VOC list",
                            context={"classes": extra})
        dataset = Dataset(
            f"{context.spec.name}-{split}",
            [Category(id=index, name=name) for index, name in enumerate(class_names)],
            samples,
        )
        save_dataset(dataset, "coco", files.annotations)
        result[split] = files
    return result


@_builder("objects365")
def _build_objects365(context: _BuildContext, splits: tuple[str, ...]) -> dict[str, SplitFiles]:
    """Point each image entry at its extracted file; drop images that are missing."""
    result = {}
    for split in splits:
        entry = context.spec.splits[split]
        files = _split_files(context, split)
        source = _find_file(context.dest, entry["source"])
        logger.info("Reading %s", source)
        payload = json.loads(source.read_text(encoding="utf-8"))
        index: dict[str, str] | None = None
        kept, missing = [], 0
        for image in payload["images"]:
            relative = str(image["file_name"])
            if not (files.images / relative).is_file():
                if index is None:
                    index = _index_images(files.images)
                relative = index.get(PurePosixPath(relative).name)
                if relative is None:
                    missing += 1
                    continue
            image["file_name"] = relative
            kept.append(image)
        if missing:
            logger.warning("%s: %d of %d images listed in %s were not in the archives; "
                           "they are left out", split, missing, len(payload["images"]),
                           source.name)
        keep = {int(image["id"]) for image in kept}
        payload["images"] = kept
        payload["annotations"] = [a for a in payload["annotations"]
                                  if int(a["image_id"]) in keep]
        files.annotations.parent.mkdir(parents=True, exist_ok=True)
        files.annotations.write_text(json.dumps(payload), encoding="utf-8")
        result[split] = files
    return result


def _find_file(root: Path, name: str) -> Path:
    direct = root / name
    if direct.is_file():
        return direct
    for path in root.rglob(PurePosixPath(name).name):
        if path.is_file():
            return path
    raise DataError("Expected file missing after extraction",
                    context={"file": name, "root": str(root)})


def _index_images(root: Path) -> dict[str, str]:
    """Basename -> path relative to ``root`` for every image under ``root``."""
    logger.info("Indexing images under %s", root)
    return {
        path.name: path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.suffix.lower() in (".jpg", ".jpeg", ".png") and path.is_file()
    }


DATASETS = DatasetRegistry(_CONFIG_DIR)
"""The registered datasets: ``coco``, ``coco128``, ``objects365``, ``voc``."""
