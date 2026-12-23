"""``benchmarks/run_jrtip_eval.py``: its default models and its detection matching."""

import importlib.util
from pathlib import Path

import pytest

from lofop.zoo import adapter_spec, is_permissive_license, native_variant


@pytest.fixture(scope="module")
def script():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "run_jrtip_eval.py"
    spec = importlib.util.spec_from_file_location("run_jrtip_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_default_model_is_offered_under_a_permissive_licence(script):
    for name in script.ADAPTERS:  # a refused model (deim-n was one) raises ModelError here
        assert is_permissive_license(adapter_spec(name).license), name
    assert [name for name in script.NATIVE if native_variant(name) is None] == []


def test_detections_with_the_same_box_are_matched_by_score(script):
    """Boxes clipped to the whole image coincide; pairing them at random invents a score gap."""
    whole = [0.0, 0.0, 640.0, 480.0]
    detections = {"boxes": [whole, whole, whole], "scores": [0.9, 0.6, 0.3], "labels": [1, 1, 1]}

    stats = script.match(detections, detections, 0.5)

    assert stats == {"matched": 3, "total": 3, "dbox": 0.0, "dconf": 0.0}
