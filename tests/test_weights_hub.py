"""Pretrained weights hub: local file -> cache -> download, checksums, errors.

The hub is a local HTTP server that speaks the parts of the hub protocol
``lofop.weights`` uses: ``HEAD`` reports the file's SHA-256 in
``X-Linked-Etag``, ``GET`` serves the bytes, a missing file answers 404.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from lofop.core.exceptions import LofopError
from lofop.weights import (
    _auth_headers,
    hub_file_url,
    pretrained_weights,
    resolve_weights,
    weight_checksums,
    weights_dir,
)

ROOT = Path(__file__).resolve().parent.parent
REPO = "tedo001/LOFOPV1-WEIGHTS"


class WeightsHub:
    """Serves ``files`` (name -> bytes) under ``/<repo>/resolve/main/``."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.etags: dict[str, str] = {}  # override the reported hash
        self.redirect_to: str | None = None  # answer GET with a 302 to this server
        self.canonical: str | None = None  # the hub's spelling of REPO; others get a 307
        self.requests: list[tuple[str, str, str | None]] = []
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _renamed(self):
                if not hub.canonical or not self.path.startswith(f"/{REPO}/"):
                    return False
                self.send_response(307)
                self.send_header("Location", self.path.replace(REPO, hub.canonical, 1))
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True

            def _lookup(self):
                hub.requests.append(
                    (self.command, self.path, self.headers.get("Authorization")))
                prefix = f"/{hub.canonical or REPO}/resolve/main/"
                name = self.path[len(prefix):] if self.path.startswith(prefix) else None
                return name, hub.files.get(name) if name else None

            def do_HEAD(self):  # noqa: N802 - http.server API
                if self._renamed():
                    return
                name, body = self._lookup()
                if body is None:
                    self.send_error(404)
                    return
                digest = hub.etags.get(name, hashlib.sha256(body).hexdigest())
                self.send_response(200)
                self.send_header("X-Linked-Etag", f'"{digest}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()

            def do_GET(self):  # noqa: N802 - http.server API
                if self._renamed():
                    return
                _, body = self._lookup()
                if body is not None and hub.redirect_to:
                    self.send_response(302)
                    self.send_header("Location", hub.redirect_to + self.path)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def gets(self) -> list[str]:
        return [path for method, path, _ in self.requests if method == "GET"]

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def cache(tmp_path, monkeypatch):
    path = tmp_path / "weights"
    monkeypatch.setenv("LOFOP_WEIGHTS_DIR", str(path))
    monkeypatch.chdir(tmp_path)
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "LOFOP_HUB_REPO",
                 "LOFOP_HUB_REVISION"):
        monkeypatch.delenv(name, raising=False)
    return path


@pytest.fixture
def hub(cache, monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")
    monkeypatch.setattr("lofop.data.hub.time.sleep", lambda seconds: None)
    server = WeightsHub()
    monkeypatch.setenv("LOFOP_HUB_URL", server.url)
    yield server
    server.close()


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    """A temporary ``configs/weights.json``."""
    path = tmp_path / "weights.json"
    path.write_text(json.dumps({"repository": REPO, "sha256": {}}), encoding="utf-8")
    monkeypatch.setattr("lofop.weights._MANIFEST", path)
    return path


# -- configuration -------------------------------------------------------------------


def test_defaults(monkeypatch, tmp_path):
    for name in ("LOFOP_HUB_URL", "LOFOP_HUB_REPO", "LOFOP_HUB_REVISION", "LOFOP_WEIGHTS_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert hub_file_url("lofop-n.pt") == (
        "https://huggingface.co/tedo001/LOFOPV1-WEIGHTS/resolve/main/lofop-n.pt")
    assert weights_dir() == tmp_path / ".cache" / "lofop" / "weights"


def test_environment_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("LOFOP_HUB_URL", "http://mirror.local/")
    monkeypatch.setenv("LOFOP_HUB_REPO", "me/weights")
    monkeypatch.setenv("LOFOP_HUB_REVISION", "v1.3.0")
    monkeypatch.setenv("LOFOP_WEIGHTS_DIR", str(tmp_path))
    assert hub_file_url("lofop-s.onnx") == "http://mirror.local/me/weights/resolve/v1.3.0/lofop-s.onnx"
    assert weights_dir() == tmp_path


def test_shipped_manifest_names_the_repository():
    data = json.loads((ROOT / "lofop" / "configs" / "weights.json").read_text())
    assert data["repository"] == REPO
    assert all(len(value) == 64 for value in data["sha256"].values())


# -- resolution order ----------------------------------------------------------------


def test_local_file_wins_without_touching_the_hub(hub, cache, tmp_path):
    (tmp_path / "lofop-n.pt").write_bytes(b"local")
    assert resolve_weights("lofop-n.pt") == Path("lofop-n.pt")
    assert hub.requests == []


def test_download_then_cache_hit(hub, cache, manifest):
    hub.files["lofop-n.pt"] = b"weights-n" * 1000
    path = resolve_weights("lofop-n.pt")
    assert path == cache / "lofop-n.pt"
    assert path.read_bytes() == hub.files["lofop-n.pt"]
    assert hub.gets() == [f"/{REPO}/resolve/main/lofop-n.pt"]
    # Second call is served from the cache: no new request at all.
    count = len(hub.requests)
    assert resolve_weights("lofop-n.pt") == path
    assert len(hub.requests) == count


def test_aliases_and_pth_map_to_the_canonical_file(hub, cache, manifest):
    hub.files["lofop-n.pt"] = b"n"
    hub.files["lofop-n.onnx"] = b"onnx"
    assert resolve_weights("lofop-detect-n.pth") == cache / "lofop-n.pt"
    assert resolve_weights("LOFOP-N.onnx") == cache / "lofop-n.onnx"


def test_non_hub_names_are_left_to_the_caller(hub, cache):
    assert resolve_weights("other.pt") is None  # not a variant
    assert resolve_weights("lofop-n.yaml") is None  # not a weights suffix
    assert resolve_weights("models/lofop-n.pt") is None  # a path, not a hub name
    assert hub.requests == []


def test_missing_upload_raises_a_clear_error(hub, cache, manifest):
    with pytest.raises(LofopError, match="has not been uploaded to the LOFOP hub yet") as info:
        resolve_weights("lofop-s.onnx")
    assert "LOFOP('lofop-s')" in str(info.value)
    assert not (cache / "lofop-s.onnx").exists()
    assert hub.gets() == []


def test_the_hub_may_spell_the_repository_in_its_own_way(hub, cache, manifest):
    """Hugging Face answers /tedo001/LOFOPV1-WEIGHTS with a redirect to its lower-case name.

    That redirect says nothing about the file: a missing one still has to be reported as
    not uploaded, and the hash of an existing one still has to be compared.
    """
    hub.canonical = REPO.lower()
    with pytest.raises(LofopError, match="has not been uploaded to the LOFOP hub yet"):
        pretrained_weights("lofop-s")

    hub.files["lofop-n.pt"] = b"real bytes"
    assert pretrained_weights("lofop-n").read_bytes() == b"real bytes"
    hub.etags["lofop-s.pt"], hub.files["lofop-s.pt"] = "0" * 64, b"other bytes"
    with pytest.raises(LofopError, match="Could not download lofop-s.pt"):
        pretrained_weights("lofop-s")


def test_unreachable_hub_raises_a_clear_error(cache, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("LOFOP_HUB_URL", "http://127.0.0.1:9")
    with pytest.raises(LofopError, match="Cannot reach the LOFOP hub"):
        pretrained_weights("lofop-n", ".pt")


def test_corrupt_download_is_rejected(hub, cache, manifest):
    hub.files["lofop-n.pt"] = b"real bytes"
    hub.etags["lofop-n.pt"] = "0" * 64  # the hub promises different content
    with pytest.raises(LofopError, match="Could not download lofop-n.pt"):
        pretrained_weights("lofop-n")
    assert not (cache / "lofop-n.pt").exists()


def test_manifest_checksum_takes_precedence(hub, cache, manifest):
    body = b"released"
    hub.files["lofop-n.pt"] = body
    hub.etags["lofop-n.pt"] = "f" * 64  # wrong, but the manifest decides
    manifest.write_text(json.dumps(
        {"repository": REPO, "sha256": {"lofop-n.pt": hashlib.sha256(body).hexdigest()}}))
    assert weight_checksums() == {"lofop-n.pt": hashlib.sha256(body).hexdigest()}
    assert pretrained_weights("lofop-n").read_bytes() == body


def test_stale_cache_is_downloaded_again(hub, cache, manifest):
    body = b"current release"
    hub.files["lofop-n.pt"] = body
    manifest.write_text(json.dumps(
        {"repository": REPO, "sha256": {"lofop-n.pt": hashlib.sha256(body).hexdigest()}}))
    cache.mkdir(parents=True)
    (cache / "lofop-n.pt").write_bytes(b"an older file")
    assert pretrained_weights("lofop-n").read_bytes() == body
    assert len(hub.gets()) == 1


def test_token_is_sent_when_set(hub, cache, manifest, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    hub.files["lofop-n.pt"] = b"private"
    pretrained_weights("lofop-n")
    assert {auth for _, _, auth in hub.requests} == {"Bearer secret-token"}


def test_token_is_never_sent_unencrypted_to_another_machine(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    assert _auth_headers("https://huggingface.co/x") == {"Authorization": "Bearer secret-token"}
    assert _auth_headers("http://localhost:8080/x") == {"Authorization": "Bearer secret-token"}
    assert _auth_headers("http://mirror.example/x") == {}


def test_token_does_not_follow_a_redirect_to_storage(hub, cache, manifest, monkeypatch):
    storage = WeightsHub()  # another host: 127.0.0.1 vs localhost
    try:
        storage.url = storage.url.replace("127.0.0.1", "localhost")
        storage.files["lofop-n.pt"] = hub.files["lofop-n.pt"] = b"behind a redirect"
        hub.redirect_to = storage.url
        monkeypatch.setenv("HF_TOKEN", "secret-token")
        assert pretrained_weights("lofop-n").read_bytes() == b"behind a redirect"
        assert storage.gets() == [f"/{REPO}/resolve/main/lofop-n.pt"]
        assert [auth for _, _, auth in storage.requests] == [None]
    finally:
        storage.close()


def test_onnx_hub_path_stays_torch_free(hub, cache):
    script = (
        "import sys\n"
        "from lofop import LOFOP\n"
        "from lofop.core.exceptions import LofopError\n"
        "try:\n"
        "    LOFOP('lofop-n.onnx')\n"
        "except LofopError as exc:\n"
        "    assert 'not been uploaded' in str(exc), exc\n"
        "assert 'torch' not in sys.modules\n"
    )
    import os

    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert hub.requests  # it asked the hub


# -- the SDK -------------------------------------------------------------------------

torch_available = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not torch_available, reason="needs torch")


@pytest.fixture
def published(hub, cache, manifest, tmp_path):
    """A real (tiny) checkpoint and its ONNX export, served by the hub."""
    from lofop import LOFOP

    model = LOFOP("lofop-n", class_names=["a", "b"], image_size=64, device="cpu")
    model.fuse()
    pt = model.save(tmp_path / "build" / "lofop-n.pt")
    onnx = model.export(tmp_path / "build" / "lofop-n.onnx")
    hub.files["lofop-n.pt"] = Path(pt).read_bytes()
    hub.files["lofop-n.onnx"] = Path(onnx).read_bytes()
    return model


@needs_torch
def test_lofop_downloads_a_pt_by_name(published, cache):
    from lofop import LOFOP, Detector

    model = LOFOP("lofop-n.pt", device="cpu")
    assert isinstance(model, Detector)
    assert model.class_names == ["a", "b"]
    assert (cache / "lofop-n.pt").is_file()


@needs_torch
def test_lofop_downloads_an_onnx_by_name(published, cache):
    from lofop import LOFOP
    from lofop.api import OnnxModel

    model = LOFOP("lofop-n.onnx")
    assert isinstance(model, OnnxModel)
    assert model.class_names == ["a", "b"]


@needs_torch
def test_pretrained_flag(published, cache):
    import torch

    from lofop import LOFOP

    model = LOFOP("lofop-n", pretrained=True, device="cpu")
    reference = published.model.state_dict()
    for key, value in model.model.state_dict().items():
        assert torch.equal(value, reference[key]), key


@needs_torch
def test_pretrained_flag_rejects_non_variants(hub, cache):
    from lofop import LOFOP
    from lofop.core.exceptions import ModelError

    with pytest.raises(ModelError):
        LOFOP("custom.yaml", pretrained=True, device="cpu")


@needs_torch
def test_pretrained_flag_reports_a_missing_upload(hub, cache, manifest):
    from lofop import LOFOP

    with pytest.raises(LofopError, match="has not been uploaded"):
        LOFOP("lofop-m", pretrained=True, device="cpu")


# -- scripts/publish_weights.py ------------------------------------------------------


def _publish_module():
    spec = importlib.util.spec_from_file_location(
        "publish_weights", ROOT / "scripts" / "publish_weights.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@needs_torch
def test_publish_script_builds_checks_and_uploads(tmp_path, monkeypatch, manifest, capsys):
    from lofop import LOFOP

    trained = LOFOP("lofop-n", class_names=["a", "b"], image_size=64, device="cpu")
    checkpoint = trained.save(tmp_path / "best.pt")
    publish = _publish_module()
    monkeypatch.setattr(publish, "MANIFEST", manifest)
    monkeypatch.setattr(publish, "ROOT", tmp_path)

    calls: list[tuple[str, dict]] = []

    class FakeApi:
        def __init__(self, token=None):
            calls.append(("init", {"token": token}))

        def create_repo(self, repo_id, **kwargs):
            calls.append(("create_repo", {"repo_id": repo_id, **kwargs}))

        def upload_file(self, **kwargs):
            calls.append(("upload_file", kwargs))

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    out = tmp_path / "publish"
    assert publish.main([str(checkpoint), "--out-dir", str(out), "--token", "t",
                         "--update-manifest"]) == 0
    printed = capsys.readouterr().out

    files = sorted(p.name for p in out.iterdir())
    assert files == ["lofop-n.onnx", "lofop-n.pt"]
    recorded = json.loads(manifest.read_text())["sha256"]
    for name in files:
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
        assert recorded[name] == digest
        assert f"{digest}  {out / name}" in printed
    assert calls[0] == ("init", {"token": "t"})
    assert calls[1][1]["repo_id"] == REPO and calls[1][1]["exist_ok"] is True
    uploaded = sorted(kw["path_in_repo"] for name, kw in calls if name == "upload_file")
    assert uploaded == ["lofop-n.onnx", "lofop-n.pt"]
    assert all(kw["repo_id"] == REPO for name, kw in calls if name == "upload_file")
    # The published .pt is fused, records it, and reloads as such.
    import torch

    from lofop.models.blocks import has_folded

    record = torch.load(out / "lofop-n.pt", map_location="cpu", weights_only=False)["lofop"]
    assert record["fused"] is True
    assert has_folded(LOFOP(out / "lofop-n.pt", device="cpu").model)


@needs_torch
def test_publish_script_needs_a_variant_name(tmp_path):
    from lofop import LOFOP

    model = LOFOP("lofop-n", num_classes=2, image_size=64, device="cpu")
    model.name = "my-run"
    checkpoint = model.save(tmp_path / "best.pt")
    publish = _publish_module()
    with pytest.raises(LofopError, match="--variant"):
        publish.main([str(checkpoint), "--out-dir", str(tmp_path / "o"), "--no-upload"])


@needs_torch
def test_release_functions_report_progress(tmp_path, monkeypatch, manifest):
    from lofop import LOFOP
    from lofop.weights import build_release, update_manifest, upload_release

    model = LOFOP("lofop-n", class_names=["a", "b"], image_size=64, device="cpu")
    steps: list[str] = []
    release = build_release(model, tmp_path / "out", fuse=False, progress=steps.append)
    assert release.variant == "lofop-n" and release.fused is False
    assert [p.name for p in release.files] == ["lofop-n.pt", "lofop-n.onnx"]
    assert steps[0] == "saving lofop-n.pt" and "checking" in steps[-1]
    assert update_manifest(release, manifest) == manifest
    assert json.loads(manifest.read_text())["sha256"] == release.checksums

    uploads: list[str] = []

    class FakeApi:
        def __init__(self, token=None):
            pass

        def create_repo(self, repo_id, **kwargs):
            pass

        def upload_file(self, **kwargs):
            uploads.append(kwargs["path_in_repo"])

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    urls = upload_release(release, "me/weights", progress=steps.append)
    assert uploads == ["lofop-n.pt", "lofop-n.onnx"]
    assert urls[0] == "https://huggingface.co/me/weights/blob/main/lofop-n.pt"
    assert steps[-1] == "uploading lofop-n.onnx"
