"""Guards for LOFOP's packaging and licensing rules.

These tests encode promises the project makes to its users rather than
behaviour of any one function:

* a stock ``pip install lofop`` must never raise ``ModuleNotFoundError``;
* optional dependencies must be reachable only through declared extras, and
  must fail with an actionable :class:`LofopError` when absent;
* no copyleft-licensed source may enter an Apache-2.0 project.

They are deliberately written against the source text so they keep holding as
the code changes.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "lofop"
PROJECT_ROOT = PACKAGE_ROOT.parent

# Packages that must never be imported at module scope anywhere in lofop.
# torch is permitted only inside the subsystems that declare it.
# Heavy default dependencies (torchvision, transformers, rfdetr, cv2) are held
# to the same rule so `import lofop` and the ONNX path stay fast.
OPTIONAL_PACKAGES = {
    "numpy", "scipy", "supervision", "onnx", "onnxruntime", "tensorrt",
    "torchvision", "transformers", "rfdetr", "cv2", "openvino", "litert_torch",
    "ai_edge_torch",
}

# Subsystems allowed to import torch at module scope; the rest of LOFOP --
# core, data, ops, mlops, tracking -- must stay importable without it.
# utils holds the model benchmark, which measures torch modules by definition.
TORCH_SUBSYSTEMS = {"models", "training", "deploy", "utils"}


def python_files() -> list[Path]:
    return sorted(PACKAGE_ROOT.rglob("*.py"))


def top_level_imports(path: Path) -> set[str]:
    """Modules imported at module scope (not inside a function or method)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
        elif isinstance(node, ast.If):
            # `if TYPE_CHECKING:` blocks never execute at runtime.
            for inner in ast.walk(node):
                if isinstance(inner, (ast.Import, ast.ImportFrom)):
                    continue
    return names


class TestLazyOptionalDependencies:
    @staticmethod
    @pytest.mark.parametrize("path", python_files(), ids=lambda p: str(p.name))
    def test_no_optional_package_at_module_scope(path):
        offenders = top_level_imports(path) & OPTIONAL_PACKAGES
        assert not offenders, (
            f"{path.relative_to(PROJECT_ROOT)} imports {sorted(offenders)} at module "
            "scope; move it inside the function that needs it so a stock install "
            "keeps working"
        )

    @staticmethod
    def test_torch_confined_to_its_subsystems():
        for path in python_files():
            if "torch" not in top_level_imports(path):
                continue
            relative = path.relative_to(PACKAGE_ROOT)
            subsystem = relative.parts[0] if len(relative.parts) > 1 else relative.stem
            assert subsystem in TORCH_SUBSYSTEMS or relative.stem == "sdk", (
                f"{relative} imports torch at module scope but is outside the "
                f"torch subsystems {sorted(TORCH_SUBSYSTEMS)}"
            )

    @staticmethod
    def test_tracking_package_imports_without_numpy():
        # Run in a subprocess with numpy blocked, so the guarantee is checked
        # even on a developer machine that happens to have numpy installed.
        script = (
            "import sys\n"
            # A PEP 451 finder (find_spec): the legacy find_module/load_module
            # protocol is ignored by the import system from Python 3.12 on,
            # which silently let numpy through and failed this test.
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] == 'numpy':\n"
            "            raise ImportError('numpy blocked for this test')\n"
            "        return None\n"
            "sys.meta_path.insert(0, Block())\n"
            "assert 'numpy' not in sys.modules\n"
            "import lofop.tracking\n"
            "from lofop.tracking import associate\n"
            "assert associate([[0,0,10,10]], [[1,1,11,11]])[0] == [(0, 0)]\n"
            "from lofop.core.exceptions import LofopError\n"
            "try:\n"
            "    lofop.tracking.MotionEstimator()\n"
            "except LofopError as exc:\n"
            "    assert 'lofop[tracking]' in str(exc), str(exc)\n"
            "else:\n"
            "    raise AssertionError('expected a LofopError naming the extra')\n"
            "print('ok')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "ok" in result.stdout

    @staticmethod
    @pytest.mark.parametrize(
        "statement, feature",
        [
            ("from lofop import Detector", "lofop.Detector"),
            ("import lofop.sdk", "lofop.Detector"),
            ("import lofop.models", "lofop.models"),
            ("import lofop.training", "lofop.training"),
        ],
    )
    def test_missing_torch_names_the_extra(statement, feature):
        # Torch is blocked in a subprocess so the guarantee holds even where
        # torch is installed. The error must name the extra, be a LofopError,
        # and still be an ImportError for existing `except ImportError` code.
        script = (
            "import sys\n"
            "class Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] == 'torch':\n"
            "            raise ModuleNotFoundError(\"No module named 'torch'\", name='torch')\n"
            "        return None\n"
            "sys.meta_path.insert(0, Block())\n"
            "from lofop.core.exceptions import DependencyError, LofopError\n"
            "try:\n"
            f"    {statement}\n"
            "except DependencyError as exc:\n"
            "    assert isinstance(exc, LofopError) and isinstance(exc, ImportError)\n"
            "    assert 'pip install \"lofop[models]\"' in str(exc), str(exc)\n"
            f"    assert {feature!r} in str(exc), str(exc)\n"
            "else:\n"
            "    raise AssertionError('expected a DependencyError')\n"
            "import lofop\n"
            "from lofop.runtime import Detector  # torch-free path still works\n"
            "print('ok')\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", script], cwd=PROJECT_ROOT,
            capture_output=True, text=True, check=False,
        )
        assert result.returncode == 0, result.stderr
        assert "ok" in result.stdout

    @staticmethod
    def test_association_needs_nothing_beyond_the_core():
        from lofop.tracking.association import associate

        pairs, _, _ = associate([[0, 0, 10, 10]], [[1, 1, 11, 11]])
        assert pairs == [(0, 0)]

    @staticmethod
    def test_assignment_needs_nothing_beyond_the_core():
        from lofop.ops.assignment import optimal_assignment

        assert optimal_assignment([[1.0, 5.0], [5.0, 1.0]]) == [0, 1]


class TestDeclaredExtras:
    @staticmethod
    def test_optional_packages_have_an_extra():
        text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        for extra in ("tracking", "supervision", "models", "deploy"):
            assert f"{extra} = [" in text, f"pyproject.toml is missing the {extra!r} extra"

    @staticmethod
    def test_base_install_is_the_framework_without_edge_toolchains():
        # `pip install lofop` is the whole framework (engine, runtime, ONNX,
        # DETR adapters); hardware-specific toolchains stay opt-in extras.
        text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        runtime = text.split("dependencies = [", 1)[1].split("]", 1)[0]
        for package in ("torch", "torchvision", "onnx", "onnxruntime", "numpy",
                        "opencv-python-headless", "transformers", "rfdetr", "pillow", "PyYAML"):
            assert f'"{package}' in runtime, f"{package} belongs in the base install"
        for package in ("openvino", "litert", "tensorboard", "supervision"):
            assert package not in runtime, f"{package} must stay an optional extra"
        for extra in ("edge", "openvino", "litert"):
            assert f"{extra} = [" in text, f"pyproject.toml is missing the {extra!r} extra"

    @staticmethod
    def test_no_proprietary_toolchain_extra():
        # TensorRT is under NVIDIA's proprietary licence: no extra installs it
        # and (OPTIONAL_PACKAGES above) no module imports it.
        text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert "tensorrt" not in text.lower()

    @staticmethod
    def test_no_non_apache_rfdetr_extra():
        # rfdetr[plus] ships models under a non-Apache licence; LOFOP never
        # depends on it, directly or through an extra.
        text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert "rfdetr[plus]" not in text and "rfdetr_plus" not in text


class TestLicenceHygiene:
    COPYLEFT_MARKERS = (
        "gnu general public",
        "gpl-3.0",
        "agpl",
        "copyleft",
        "creativecommons.org/licenses/by-nc",
    )

    # Fingerprints of the widely copied DeepSORT/ByteTrack filter. LOFOP's
    # motion model is written from the estimator equations and must not
    # reintroduce that file's private names or its hand-tuned constants.
    FOREIGN_FINGERPRINTS = (
        "_std_weight_position",
        "_std_weight_velocity",
        "_motion_mat",
        "_update_mat",
        "chi2inv95",
    )

    def test_no_copyleft_markers_in_source(self):
        for path in python_files():
            lowered = path.read_text(encoding="utf-8").lower()
            for marker in self.COPYLEFT_MARKERS:
                assert marker not in lowered, (
                    f"{path.relative_to(PROJECT_ROOT)} contains the copyleft marker "
                    f"{marker!r}; LOFOP ships under Apache-2.0"
                )

    def test_no_foreign_tracker_fingerprints(self):
        for path in python_files():
            text = path.read_text(encoding="utf-8")
            for fingerprint in self.FOREIGN_FINGERPRINTS:
                assert fingerprint not in text, (
                    f"{path.relative_to(PROJECT_ROOT)} contains {fingerprint!r}, a "
                    "naming fingerprint of a GPL-licensed tracker implementation"
                )

    @staticmethod
    def test_notice_file_exists_and_lists_extras():
        notice = PROJECT_ROOT / "NOTICE"
        assert notice.is_file(), "Apache-2.0 projects should ship a NOTICE file"
        text = notice.read_text(encoding="utf-8")
        assert "Apache License" in text
        for package in ("supervision", "numpy", "PyTorch"):
            assert package in text, f"NOTICE does not account for {package}"
