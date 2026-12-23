#!/usr/bin/env python3
"""Fail if the package version is not consistent across its sources.

The version lives in five places that must agree: ``lofop/version.py`` (the
runtime source of truth, exposed as ``lofop.__version__``), the
``[project].version`` field in ``pyproject.toml`` (what the built wheel
reports), and, for the C++ SDK, ``project(... VERSION ...)`` in
``cpp/CMakeLists.txt`` and ``lofop::kVersion`` in ``cpp/include/lofop/lofop.hpp``
(what ``lofop_version()`` returns), and ``pkgver`` of the Arch package. This
check keeps a release from shipping with a mismatch. Run it locally or in CI;
it exits non-zero and prints the mismatch on failure.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _version_py() -> str:
    text = (ROOT / "lofop" / "version.py").read_text(encoding="utf-8")
    match = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', text)
    if not match:
        raise SystemExit("could not find __version__ in lofop/version.py")
    return match.group(1)


def _pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib  # Python 3.11+
    except ModuleNotFoundError:
        # Fallback for 3.9/3.10 without the stdlib TOML parser: read the
        # version line from the [project] table directly.
        match = re.search(r'(?m)^\s*version\s*=\s*["\']([^"\']+)["\']', text)
        if not match:
            raise SystemExit("could not find version in pyproject.toml") from None
        return match.group(1)
    return tomllib.loads(text)["project"]["version"]


def _search(relative: str, pattern: str) -> str:
    text = (ROOT / relative).read_text(encoding="utf-8")
    match = re.search(pattern, text)
    if not match:
        raise SystemExit(f"could not find the version in {relative}")
    return match.group(1)


def _cmake_version() -> str:
    return _search("cpp/CMakeLists.txt", r"project\(\s*lofop\s+VERSION\s+([0-9][^\s)]*)")


def _cpp_header_version() -> str:
    return _search("cpp/include/lofop/lofop.hpp", r'kVersion\s*=\s*"([^"]+)"')


def _pkgbuild_version() -> str:
    return _search("packaging/aur/PKGBUILD", r"(?m)^pkgver=(\S+)")


def collect() -> dict[str, str]:
    """Every version source, keyed by where it lives."""
    return {
        "lofop/version.py": _version_py(),
        "pyproject.toml": _pyproject_version(),
        "cpp/CMakeLists.txt": _cmake_version(),
        "cpp/include/lofop/lofop.hpp": _cpp_header_version(),
        "packaging/aur/PKGBUILD": _pkgbuild_version(),
    }


def main() -> int:
    versions = collect()
    if len(set(versions.values())) != 1:
        width = max(len(source) for source in versions)
        lines = "\n".join(f"  {source:<{width}} : {value}" for source, value in versions.items())
        print(f"version mismatch:\n{lines}", file=sys.stderr)
        return 1
    print(f"version OK: {versions['lofop/version.py']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
