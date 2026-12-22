"""The packaged version must match the runtime version, and both the module."""

import importlib.util
import json
from pathlib import Path

from lofop.version import __version__

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_version_sync.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("check_version_sync", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_versions_agree():
    module = _load_script()
    assert module._version_py() == module._pyproject_version() == __version__


def test_check_passes():
    module = _load_script()
    assert module.main() == 0


def test_cpp_sdk_versions_agree():
    module = _load_script()
    assert module._cmake_version() == module._cpp_header_version() == __version__


def test_mismatch_is_reported(monkeypatch, capsys):
    module = _load_script()
    monkeypatch.setattr(module, "_cpp_header_version", lambda: "0.0.0")
    assert module.main() == 1
    assert "cpp/include/lofop/lofop.hpp : 0.0.0" in capsys.readouterr().err


def test_the_docs_describe_this_version():
    """A version bump that forgets the changelog or the manuals is not ready to release."""
    root = _SCRIPT.parent.parent
    for name, line in (("CHANGELOG.md", f"## [{__version__}]"),
                       ("README.md", f"## What's new in {__version__}"),
                       ("SDK_BOOK.md", f"LOFOP {__version__} "),
                       ("MANUAL.md", f"**Version:** {__version__}")):
        assert line in (root / name).read_text(encoding="utf-8"), name


def test_the_methods_and_the_missing_weights_are_stated():
    """The credits and the pretrained-weights notice must survive a rewrite of the docs."""
    root = _SCRIPT.parent.parent
    papers = ("YOLOv10: Real-Time End-to-End", "TOOD: Task-aligned", "EfficientDet: Scalable",
              "RepVGG: Making VGG-style", "A ConvNet for the 2020s", "Generalized Focal Loss:",
              "Distance-IoU Loss:")
    for name in ("NOTICE", "README.md", "docs/lofop-detect.md"):
        text = " ".join((root / name).read_text(encoding="utf-8").split())
        assert [paper for paper in papers if paper not in text] == [], name
    published = json.loads((root / "lofop/configs/weights.json").read_text(encoding="utf-8"))
    if not published.get("sha256"):
        assert "`pretrained=True` does not work yet" in (root / "README.md").read_text("utf-8")
