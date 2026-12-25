"""Dataset hub: registry, resumable downloads, extraction and dataset builders.

Every download goes to a local HTTP server that serves byte ranges and can
fail on purpose (drop a connection mid-file, ignore ``Range``, answer with an
error status), so the resume and retry paths run for real, offline.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import tarfile
import threading
import urllib.parse
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

from lofop.core.exceptions import DataError
from lofop.data import DATASETS, download_dataset, extract_archive, resolve_dataset
from lofop.data.hub import (
    DatasetRegistry,
    DatasetSpec,
    _BuildContext,
    _SameHostAuth,
    dataset_root,
    download_file,
    prepared_dataset,
)

# -- a local file server ----------------------------------------------------------


class FileServer:
    """Serves ``files`` (path -> bytes) with optional, scripted failures."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.requests: list[tuple[str, str | None]] = []
        self.drop_after: dict[str, list[int]] = {}  # path -> bytes sent before each drop
        self.statuses: dict[str, list[int]] = {}  # path -> error statuses to answer first
        self.ignore_range: set[str] = set()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # keep test output quiet
                pass

            def do_GET(self):  # noqa: N802 - http.server API
                path = self.path.split("?")[0]
                header = self.headers.get("Range")
                server.requests.append((path, header))
                if server.statuses.get(path):
                    self.send_error(server.statuses[path].pop(0))
                    return
                body = server.files.get(path)
                if body is None:
                    self.send_error(404)
                    return
                start = 0
                if header and path not in server.ignore_range:
                    start = int(header.split("=")[1].split("-")[0])
                    if start >= len(body):
                        self.send_error(416)
                        return
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
                else:
                    self.send_response(200)
                payload = body[start:]
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                drops = server.drop_after.get(path)
                if drops:
                    self.wfile.write(payload[:drops.pop(0)])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(payload)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def paths_requested(self) -> list[str]:
        return [path for path, _ in self.requests]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server(monkeypatch, registry_override):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    monkeypatch.setattr("lofop.data.hub.time.sleep", lambda seconds: None)
    instance = FileServer()
    yield instance
    instance.close()


@pytest.fixture
def root(tmp_path, monkeypatch):
    path = tmp_path / "datasets"
    monkeypatch.setenv("LOFOP_DATASETS_DIR", str(path))
    return path


@pytest.fixture
def registry_override():
    """Swap specs in the global registry for the test, then restore them."""
    saved = {name: DATASETS[name] for name in DATASETS.names()}
    yield lambda spec: DATASETS.register(spec, override=True)
    for spec in saved.values():
        DATASETS.register(spec, override=True)


def publish(server, name):
    """Record the served files' checksums as the published ones of ``name``."""
    spec = DATASETS[name]
    DATASETS.register(dataclasses.replace(spec, files=tuple(
        dataclasses.replace(item, md5=None, sha256=hashlib.sha256(
            server.files["/" + item.path]).hexdigest())
        if "/" + item.path in server.files else item for item in spec.files
    )), override=True)


# -- archive helpers ------------------------------------------------------------------


def jpeg(color=(200, 30, 30), size=(48, 40)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


def make_zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, data in members.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


def make_tar(members: dict[str, bytes], mode: str = "w:gz") -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode=mode) as bundle:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            bundle.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def coco_payload(ids, prefix="", url_base=None):
    """A COCO file with two (non-contiguous) categories and one box per image."""
    images, annotations = [], []
    for image_id in ids:
        record = {"id": image_id, "file_name": f"{prefix}{image_id:012d}.jpg",
                  "width": 48, "height": 40}
        if url_base:
            record["coco_url"] = f"{url_base}/train2017/{image_id:012d}.jpg"
        images.append(record)
        annotations.append({"id": image_id, "image_id": image_id,
                            "category_id": 1 if image_id % 2 else 3,
                            "bbox": [4, 4, 20, 16], "area": 320, "iscrowd": 0})
    return {"images": images, "annotations": annotations,
            "categories": [{"id": 1, "name": "person"}, {"id": 3, "name": "car"}]}


# -- downloads --------------------------------------------------------------------


class TestDownloadFile:
    BODY = bytes(range(256)) * 400  # 100 KB

    def test_downloads_and_logs_progress(self, server, tmp_path, caplog):
        server.files["/a.bin"] = self.BODY
        with caplog.at_level(logging.INFO, logger="lofop.data.hub"):
            path = download_file(f"{server.url}/a.bin", tmp_path / "a.bin")
        assert path.read_bytes() == self.BODY
        assert not (tmp_path / "a.bin.part").exists()
        assert "Downloading a.bin (100.0 KB)" in caplog.text
        assert "a.bin: done" in caplog.text

    def test_an_existing_file_is_not_downloaded_again(self, server, tmp_path):
        (tmp_path / "a.bin").write_bytes(b"done")
        download_file(f"{server.url}/a.bin", tmp_path / "a.bin")
        assert server.requests == []

    def test_resumes_a_partial_file_with_a_range_request(self, server, tmp_path, caplog):
        server.files["/a.bin"] = self.BODY
        (tmp_path / "a.bin.part").write_bytes(self.BODY[:30000])
        with caplog.at_level(logging.INFO, logger="lofop.data.hub"):
            download_file(f"{server.url}/a.bin", tmp_path / "a.bin")
        assert server.requests == [("/a.bin", "bytes=30000-")]
        assert (tmp_path / "a.bin").read_bytes() == self.BODY
        assert "resuming at 29.3 KB" in caplog.text

    def test_a_dropped_connection_is_retried_from_where_it_stopped(self, server, tmp_path):
        server.files["/a.bin"] = self.BODY
        server.drop_after["/a.bin"] = [10000, 25000]
        download_file(f"{server.url}/a.bin", tmp_path / "a.bin")
        assert [header for _, header in server.requests] == [
            None, "bytes=10000-", "bytes=35000-",
        ]
        assert (tmp_path / "a.bin").read_bytes() == self.BODY

    def test_a_server_without_range_support_restarts_cleanly(self, server, tmp_path):
        server.files["/a.bin"] = self.BODY
        server.ignore_range.add("/a.bin")
        (tmp_path / "a.bin.part").write_bytes(b"x" * 5000)  # stale bytes
        download_file(f"{server.url}/a.bin", tmp_path / "a.bin")
        assert (tmp_path / "a.bin").read_bytes() == self.BODY

    def test_a_partial_file_longer_than_the_resource_starts_over(self, server, tmp_path):
        server.files["/a.bin"] = self.BODY
        (tmp_path / "a.bin.part").write_bytes(b"x" * (len(self.BODY) + 10))
        download_file(f"{server.url}/a.bin", tmp_path / "a.bin")
        assert (tmp_path / "a.bin").read_bytes() == self.BODY

    def test_server_errors_are_retried(self, server, tmp_path):
        server.files["/a.bin"] = self.BODY
        server.statuses["/a.bin"] = [503, 429]
        download_file(f"{server.url}/a.bin", tmp_path / "a.bin")
        assert len(server.requests) == 3

    def test_a_missing_file_fails_at_once(self, server, tmp_path):
        with pytest.raises(DataError, match="HTTP 404"):
            download_file(f"{server.url}/missing.bin", tmp_path / "m.bin")
        assert len(server.requests) == 1

    def test_giving_up_keeps_the_partial_file_for_the_next_run(self, server, tmp_path):
        server.files["/a.bin"] = self.BODY
        server.drop_after["/a.bin"] = [1000, 1000]
        with pytest.raises(DataError, match="after 2 attempts.*again to resume"):
            download_file(f"{server.url}/a.bin", tmp_path / "a.bin", retries=2)
        assert (tmp_path / "a.bin.part").stat().st_size == 2000
        download_file(f"{server.url}/a.bin", tmp_path / "a.bin")  # a later run resumes
        assert server.requests[-1] == ("/a.bin", "bytes=2000-")
        assert (tmp_path / "a.bin").read_bytes() == self.BODY

    def test_checksums_are_verified(self, server, tmp_path):
        server.files["/a.bin"] = self.BODY
        good = hashlib.sha256(self.BODY).hexdigest()
        download_file(f"{server.url}/a.bin", tmp_path / "ok.bin", sha256=good,
                      md5=hashlib.md5(self.BODY).hexdigest())
        with pytest.raises(DataError, match="sha256 checksum mismatch"):
            download_file(f"{server.url}/a.bin", tmp_path / "bad.bin", sha256="0" * 64)
        assert not (tmp_path / "bad.bin").exists()
        assert not (tmp_path / "bad.bin.part").exists()


# -- extraction --------------------------------------------------------------------


class TestExtract:
    @staticmethod
    @pytest.mark.parametrize("kind", ["zip", "tar", "tar.gz"])
    def test_extracts_archives(tmp_path, kind):
        members = {"top/a.txt": b"a", "top/sub/b.txt": b"b"}
        data = make_zip(members) if kind == "zip" else make_tar(
            members, "w" if kind == "tar" else "w:gz")
        archive = tmp_path / f"bundle.{kind}"
        archive.write_bytes(data)
        extract_archive(archive, tmp_path / "out")
        assert (tmp_path / "out/top/sub/b.txt").read_bytes() == b"b"

    @staticmethod
    @pytest.mark.parametrize("name", ["../evil.txt", "/abs/evil.txt", "ok/../../evil.txt"])
    def test_refuses_members_outside_the_target(tmp_path, name):
        for kind, data in (("zip", make_zip({name: b"x"})), ("tgz", make_tar({name: b"x"}))):
            archive = tmp_path / f"evil.{kind}"
            archive.write_bytes(data)
            with pytest.raises(DataError, match="Unsafe path"):
                extract_archive(archive, tmp_path / "out")
        assert not (tmp_path / "evil.txt").exists()

    @staticmethod
    def test_skips_links_in_tar_archives(tmp_path):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as bundle:
            link = tarfile.TarInfo("link")
            link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
            bundle.addfile(link)
            info = tarfile.TarInfo("real.txt")
            info.size = 1
            bundle.addfile(info, io.BytesIO(b"r"))
        archive = tmp_path / "links.tar"
        archive.write_bytes(buffer.getvalue())
        extract_archive(archive, tmp_path / "out")
        assert (tmp_path / "out/real.txt").exists()
        assert not (tmp_path / "out/link").exists()

    @staticmethod
    def test_rejects_files_that_are_not_archives(tmp_path):
        bogus = tmp_path / "x.zip"
        bogus.write_bytes(b"not an archive")
        with pytest.raises(DataError, match="Not a zip or tar archive"):
            extract_archive(bogus, tmp_path / "out")


# -- registry ------------------------------------------------------------------------


class TestRegistry:
    @staticmethod
    def test_builtin_datasets():
        assert DATASETS.names() == ["coco", "coco128", "objects365", "voc"]
        assert DATASETS["coco"].num_classes == 80 and DATASETS["voc"].num_classes == 20
        assert DATASETS["objects365"].num_classes == 365
        assert "COCO" in DATASETS and "imagenet" not in DATASETS
        # Only the smoke-test set downloads implicitly.
        assert [n for n in DATASETS if DATASETS[n].auto_download] == ["coco128"]

    @staticmethod
    def test_objects365_patches_expand():
        files = DATASETS["objects365"].files
        train = [f.path for f in files if f.path.startswith("train/patch")]
        val = [f.path for f in files if f.path.startswith("val/images")]
        assert len(train) == 51 and train[0] == "train/patch0.tar.gz"
        assert len(val) == 44 and val[-1] == "val/images/v2/patch43.tar.gz"

    @staticmethod
    def test_files_by_split():
        coco = DATASETS["coco"]
        assert [f.path for f in coco.files_for(["val"])] == [
            "annotations/annotations_trainval2017.zip", "zips/val2017.zip",
        ]
        assert coco.url(coco.files[1], mirror="https://mirror.example/coco/") == (
            "https://mirror.example/coco/zips/train2017.zip"
        )

    @staticmethod
    def test_every_dataset_downloads_from_its_official_host():
        # Only the datasets' own publishers: no third-party repackaged archives.
        official = (
            "https://s3.amazonaws.com/images.cocodataset.org/",
            "http://host.robots.ox.ac.uk/pascal/VOC/",
            "https://dorc.ks3-cn-beijing.ksyun.com/data-set/2020Objects365",
        )
        for name in DATASETS:
            for item in DATASETS[name].files:
                assert DATASETS[name].url(item).startswith(official)

    @staticmethod
    def test_a_file_served_without_encryption_has_a_checksum():
        for name in DATASETS:
            for item in DATASETS[name].files:
                assert DATASETS[name].url(item).startswith("https://") or item.md5 or item.sha256
        for name in ("coco", "coco128", "voc"):
            assert all(item.md5 or item.sha256 for item in DATASETS[name].files)

    @staticmethod
    @pytest.mark.parametrize("change", [
        {"name": "../elsewhere"},
        {"files": [{"path": "a.zip", "splits": ["train"], "extract_to": "/tmp"}]},
        {"files": [{"path": "a.zip", "splits": ["train"], "extract_to": "x/../../y"}]},
        {"files": [{"path": "%2e%2e/%2e%2e/a.zip", "splits": ["train"]}]},
        {"files": [{"path": "a.zip", "splits": ["train"], "skip_if_exists": "../../x"}]},
        {"splits": {"train": {"annotations": "../../a.json", "images": "img"}}},
        {"splits": {"train": {"annotations": "a.json", "images": "C:/Users"}}},
    ])
    def test_a_description_cannot_leave_the_datasets_directory(change):
        good = {"name": "mine", "num_classes": 1, "base_url": "https://example.invalid/",
                "files": [{"path": "a.zip", "splits": ["train"]}], "builder": "coco",
                "splits": {"train": {"annotations": "a.json", "images": "img"}}}
        DatasetSpec.from_mapping(good)
        with pytest.raises(DataError, match="must stay inside the dataset directory"):
            DatasetSpec.from_mapping({**good, **change})

    @staticmethod
    def test_unknown_names_list_the_choices():
        with pytest.raises(DataError, match="available: coco, coco128, objects365, voc"):
            DATASETS["imagenet"]

    @staticmethod
    def test_register_your_own(tmp_path):
        registry = DatasetRegistry()
        spec_file = tmp_path / "mine.yaml"
        spec_file.write_text(
            "name: mine\nnum_classes: 2\nbase_url: https://example.invalid/\n"
            "files: [{path: mine.zip, splits: [train]}]\nbuilder: coco\n"
            "splits: {train: {annotations: a.json, images: img}}\n",
            encoding="utf-8",
        )
        spec = registry.register(spec_file)
        assert registry.names() == ["mine"] and spec.files[0].extract
        with pytest.raises(DataError, match="already registered"):
            registry.register(spec_file)
        bad = dataclasses.replace(spec, name="bad", builder="nope")
        with pytest.raises(DataError, match="Unknown dataset builder"):
            registry.register(bad)
        with pytest.raises(DataError, match="Invalid dataset description"):
            DatasetSpec.from_mapping({"name": "x"})

    @staticmethod
    def test_root_comes_from_the_environment(monkeypatch, tmp_path):
        monkeypatch.setenv("LOFOP_DATASETS_DIR", str(tmp_path))
        assert dataset_root() == tmp_path
        monkeypatch.delenv("LOFOP_DATASETS_DIR")
        assert dataset_root() == Path("~/.cache/lofop/datasets").expanduser()


# -- the built-in datasets, served from a local mirror ----------------------------------


def serve_coco(server, train_ids=(9, 25, 30), val_ids=(139, 285)):
    annotations = make_zip({
        "annotations/instances_train2017.json": json.dumps(coco_payload(train_ids)).encode(),
        "annotations/instances_val2017.json": json.dumps(coco_payload(val_ids)).encode(),
    })
    server.files["/annotations/annotations_trainval2017.zip"] = annotations
    server.files["/zips/train2017.zip"] = make_zip(
        {f"train2017/{i:012d}.jpg": jpeg() for i in train_ids})
    server.files["/zips/val2017.zip"] = make_zip(
        {f"val2017/{i:012d}.jpg": jpeg() for i in val_ids})
    publish(server, "coco")


class TestCoco:
    @staticmethod
    def test_downloads_extracts_and_loads(server, root):
        serve_coco(server)
        prepared = download_dataset("coco", mirror=server.url)
        assert sorted(prepared.splits) == ["train", "val"]
        train = prepared.load("train")
        assert len(train) == 3 and [c.name for c in train.categories] == ["person", "car"]
        assert all(train.image_path(s).is_file() for s in train.samples)
        assert len(prepared.load("val")) == 2
        # Archives are removed once extracted; the record makes the next call instant.
        assert not list((root / "downloads").rglob("*.zip"))
        count = len(server.requests)
        assert download_dataset("coco", mirror=server.url).splits == prepared.splits
        assert len(server.requests) == count

    @staticmethod
    def test_one_split_downloads_only_its_files(server, root):
        serve_coco(server)
        prepared = download_dataset("coco", splits=("val",), mirror=server.url,
                                    keep_archives=True)
        assert sorted(prepared.splits) == ["val"]
        assert "/zips/train2017.zip" not in server.paths_requested()
        assert list((root / "downloads").rglob("val2017.zip"))
        with pytest.raises(DataError, match=r"no prepared 'train' split.*splits=\('train',\)"):
            prepared.load("train")
        # Adding train later fetches only what is missing.
        download_dataset("coco", splits=("train",), mirror=server.url)
        assert server.paths_requested().count("/annotations/annotations_trainval2017.zip") == 1
        assert sorted(prepared_dataset("coco").splits) == ["train", "val"]

    @staticmethod
    def test_an_interrupted_archive_resumes_on_the_next_call(server, root):
        serve_coco(server)
        server.drop_after["/zips/val2017.zip"] = [100, 100]
        with pytest.raises(DataError, match="again to resume"):
            download_dataset("coco", splits=("val",), mirror=server.url, retries=2)
        prepared = download_dataset("coco", splits=("val",), mirror=server.url)
        assert ("/zips/val2017.zip", "bytes=200-") in server.requests
        assert len(prepared.load("val")) == 2

    @staticmethod
    def test_a_changed_archive_is_refused(server, root):
        serve_coco(server)
        server.files["/zips/val2017.zip"] = make_zip({"val2017/000000000139.jpg": b"other"})
        with pytest.raises(DataError, match="sha256 checksum mismatch"):
            download_dataset("coco", splits=("val",), mirror=server.url)
        assert not list((root / "coco").rglob("*.jpg"))

    @staticmethod
    def test_an_archive_from_before_is_checked_too(server, root):
        serve_coco(server)
        spec = DATASETS["coco"]
        host = urllib.parse.urlsplit(server.url).netloc.replace(":", "_")
        left = root / "downloads" / host / spec.files[-1].path
        left.parent.mkdir(parents=True)
        left.write_bytes(make_zip({"val2017/000000000139.jpg": b"other"}))
        prepared = download_dataset("coco", splits=("val",), mirror=server.url)
        assert "/zips/val2017.zip" in server.paths_requested()
        assert len(prepared.load("val")) == 2

    @staticmethod
    def test_unknown_split(root):
        with pytest.raises(DataError, match=r"has splits \['train', 'val'\]"):
            download_dataset("coco", splits=("test",))

    @staticmethod
    def test_large_datasets_are_never_fetched_implicitly(root):
        with pytest.raises(DataError, match="lofop dataset download --name coco"):
            resolve_dataset("coco")


class TestCoco128:
    IDS = [77, 9, 25, 3, 140, 12]  # file order is not id order

    def serve(self, server):
        payload = coco_payload(self.IDS, url_base="http://images.cocodataset.org")
        server.files["/annotations/annotations_trainval2017.zip"] = make_zip({
            "annotations/instances_train2017.json": json.dumps(payload).encode(),
            "annotations/instances_val2017.json": json.dumps(coco_payload([1])).encode(),
        })
        for image_id in self.IDS:
            server.files[f"/train2017/{image_id:012d}.jpg"] = jpeg()
        publish(server, "coco128")

    def test_takes_the_first_images_by_id_from_the_official_files(
            self, server, root, registry_override):
        registry_override(dataclasses.replace(
            DATASETS["coco128"], options={"subset": {
                **DATASETS["coco128"].options["subset"], "count": 4}}))
        self.serve(server)
        prepared = download_dataset("coco128", mirror=server.url)
        train = prepared.load("train")
        assert [s.id for s in train.samples] == [3, 9, 12, 25]
        assert train.num_annotations == 4
        assert prepared.split("val") == prepared.split("train")
        assert all(train.image_path(s).is_file() for s in train.samples)
        # Image URLs are re-pointed at the mirror; ids past the subset are not fetched.
        assert "/train2017/000000000140.jpg" not in server.paths_requested()
        # The annotation archive is read in place and kept for the coco dataset.
        assert list((root / "downloads").rglob("annotations_trainval2017.zip"))

    def test_reuses_a_prepared_coco(self, server, root):
        serve_coco(server, train_ids=self.IDS)
        download_dataset("coco", splits=("train",), mirror=server.url)
        for image_id in self.IDS:
            server.files[f"/train2017/{image_id:012d}.jpg"] = jpeg()
        before = len(server.requests)
        prepared = download_dataset("coco128", mirror=server.url)
        fetched = server.paths_requested()[before:]
        assert all(path.startswith("/train2017/") for path in fetched)
        assert len(prepared.load("train")) == len(self.IDS)

    def test_downloads_on_first_use(self, server, root, registry_override):
        registry_override(dataclasses.replace(DATASETS["coco128"], base_url=server.url + "/"))
        payload = coco_payload([5, 6], url_base=server.url)
        server.files["/annotations/annotations_trainval2017.zip"] = make_zip(
            {"annotations/instances_train2017.json": json.dumps(payload).encode()})
        for image_id in (5, 6):
            server.files[f"/train2017/{image_id:012d}.jpg"] = jpeg()
        publish(server, "coco128")
        prepared = resolve_dataset("coco128")
        assert len(prepared.load("val")) == 2


    @pytest.mark.parametrize("name", ["../../../escaped.jpg", "/{root}/escaped.jpg",
                                      "..\\..\\escaped.jpg"])
    def test_an_annotation_file_cannot_write_outside_the_dataset(self, server, root, name):
        # The names in the annotation file become file names on this computer.
        self.serve(server)
        payload = coco_payload(self.IDS, url_base=server.url)
        payload["images"][-1]["file_name"] = name.replace("/{root}", str(root))
        server.files["/annotations/annotations_trainval2017.zip"] = make_zip(
            {"annotations/instances_train2017.json": json.dumps(payload).encode()})
        publish(server, "coco128")
        with pytest.raises(DataError, match="must stay inside the dataset directory"):
            download_dataset("coco128", mirror=server.url)
        assert not list(root.parent.rglob("*escaped*"))

    def test_an_annotation_file_cannot_copy_local_files(self, server, root, tmp_path):
        secret = tmp_path / "secret.txt"
        secret.write_text("password")
        self.serve(server)
        payload = coco_payload([1], url_base=server.url)
        payload["images"][0]["coco_url"] = secret.as_uri()
        server.files["/annotations/annotations_trainval2017.zip"] = make_zip(
            {"annotations/instances_train2017.json": json.dumps(payload).encode()})
        publish(server, "coco128")
        with pytest.raises(DataError, match="not on the web"):
            download_dataset("coco128", mirror=server.url)
        assert [p for p in root.rglob("*.jpg")] == []

    @staticmethod
    def test_images_come_over_https():
        # The annotation file lists http addresses; the same files are served over https.
        context = _BuildContext(DATASETS["coco128"], Path("b"), Path("d"), None, False, 1)
        assert context.image_url("http://images.cocodataset.org/train2017/000000000009.jpg") == (
            "https://s3.amazonaws.com/images.cocodataset.org/train2017/000000000009.jpg")


class TestVoc:
    @staticmethod
    def voc_tar(year, set_name, ids, classes):
        members = {f"VOCdevkit/{year}/ImageSets/Main/{set_name}.txt":
                   "\n".join(ids).encode() + b"\n"}
        for image_id, name in zip(ids, classes):
            members[f"VOCdevkit/{year}/Annotations/{image_id}.xml"] = (
                f"<annotation><filename>{image_id}.jpg</filename><size><width>48</width>"
                f"<height>40</height><depth>3</depth></size><object><name>{name}</name>"
                f"<difficult>0</difficult><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>20</xmax>"
                f"<ymax>18</ymax></bndbox></object></annotation>"
            ).encode()
            members[f"VOCdevkit/{year}/JPEGImages/{image_id}.jpg"] = jpeg()
        return make_tar(members, "w")

    def test_merges_image_sets_with_the_fixed_class_order(self, server, root):
        server.files["/voc2012/VOCtrainval_11-May-2012.tar"] = self.voc_tar(
            "VOC2012", "trainval", ["2008_000001"], ["tvmonitor"])
        server.files["/voc2007/VOCtrainval_06-Nov-2007.tar"] = self.voc_tar(
            "VOC2007", "trainval", ["000005", "000007"], ["dog", "aeroplane"])
        server.files["/voc2007/VOCtest_06-Nov-2007.tar"] = self.voc_tar(
            "VOC2007", "test", ["000001"], ["person"])
        publish(server, "voc")
        prepared = download_dataset("voc", mirror=server.url)
        train, val = prepared.load("train"), prepared.load("val")
        assert [c.name for c in train.categories][:3] == ["aeroplane", "bicycle", "bird"]
        assert len(train.categories) == 20
        assert [s.image for s in train.samples] == [
            "VOC2007/JPEGImages/000005.jpg", "VOC2007/JPEGImages/000007.jpg",
            "VOC2012/JPEGImages/2008_000001.jpg",
        ]
        assert [a.category_id for s in train.samples for a in s.annotations] == [11, 0, 19]
        assert all(train.image_path(s).is_file() for s in train.samples)
        assert len(val) == 1 and val.samples[0].annotations[0].bbox == (4.0, 4.0, 19.0, 17.0)


class TestObjects365:
    @staticmethod
    def test_finds_images_wherever_the_patches_put_them(server, root, caplog):
        empty = make_tar({})
        base = DATASETS["objects365"]
        for item in base.files:
            server.files["/" + item.path] = empty
        train = coco_payload([1, 2, 3], prefix="images/v1/patch0/objects365_v1_")
        val = coco_payload([7], prefix="images/v2/patch16/objects365_v2_")
        server.files["/train/zhiyuan_objv2_train.tar.gz"] = make_tar(
            {"zhiyuan_objv2_train.json": json.dumps(train).encode()})
        server.files["/val/zhiyuan_objv2_val.json"] = json.dumps(val).encode()
        # Patch 0 holds two of the three training images, in a flat folder.
        server.files["/train/patch0.tar.gz"] = make_tar({
            "patch0/objects365_v1_000000000001.jpg": jpeg(),
            "patch0/objects365_v1_000000000002.jpg": jpeg(),
        })
        server.files["/val/images/v2/patch16.tar.gz"] = make_tar(
            {"images/v2/patch16/objects365_v2_000000000007.jpg": jpeg()})
        with caplog.at_level(logging.WARNING, logger="lofop.data.hub"):
            prepared = download_dataset("objects365", mirror=server.url)
        assert "1 of 3 images listed" in caplog.text
        train_ds = prepared.load("train")
        assert [s.image for s in train_ds.samples] == [
            "patch0/objects365_v1_000000000001.jpg", "patch0/objects365_v1_000000000002.jpg",
        ]
        assert train_ds.num_annotations == 2
        assert all(train_ds.image_path(s).is_file() for s in train_ds.samples)
        val_ds = prepared.load("val")
        assert val_ds.samples[0].image == "images/v2/patch16/objects365_v2_000000000007.jpg"
        assert val_ds.image_path(val_ds.samples[0]).is_file()


# -- the command line -----------------------------------------------------------------


class TestCli:
    @staticmethod
    def test_list_and_download(server, root, capsys):
        from lofop.cli import main

        serve_coco(server)
        assert main(["dataset", "list"]) == 0
        assert "coco128" in capsys.readouterr().out
        assert main(["dataset", "download", "--name", "coco", "--splits", "val",
                     "--mirror", server.url]) == 0
        out = capsys.readouterr().out
        assert "coco is ready" in out and "instances_val2017.json" in out
        assert main(["dataset", "list"]) == 0
        assert "prepared (val)" in capsys.readouterr().out

    @staticmethod
    def test_download_errors_exit_with_code_2(root, capsys):
        from lofop.cli import main

        assert main(["dataset", "download", "--name", "imagenet"]) == 2
        assert "Unknown dataset 'imagenet'" in capsys.readouterr().err


# -- credentials ------------------------------------------------------------------------


@pytest.mark.parametrize(("target", "kept"), [
    ("https://hub.example/other", True),
    ("https://storage.example/file", False),
    ("http://hub.example/file", False),  # same host, but readable on the way
])
def test_a_token_stays_on_its_host_and_encrypted(target, kept):
    request = urllib.request.Request("https://hub.example/file",
                                     headers={"Authorization": "Bearer token"})
    new = _SameHostAuth().redirect_request(request, None, 302, "Found", {}, target)
    assert ("Authorization" in new.headers) is kept
