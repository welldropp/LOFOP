"""The packaged version must match the runtime version, and both the module."""

import importlib.util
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
