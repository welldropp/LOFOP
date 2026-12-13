"""``lofop predict`` (audit A19): any model, any source, the real-time flags.

``--model`` takes a variant name, a config, a ``.pt`` checkpoint or an
exported ``.onnx`` file; ``--source`` takes images, folders, videos, a camera
index or a stream URL; ``--conf``, ``--classes``, ``--vid-stride``,
``--save``, ``--save-dir`` and ``--show`` map onto ``LOFOP.predict``.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
numpy = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from PIL import Image  # noqa: E402

from lofop import LOFOP  # noqa: E402
from lofop.cli import main  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NAMES = ["cat", "dog"]
TINY = {
    "model": {
        "type": "model/LofopDetect",
        "score_threshold": 0.01,
        "backbone": {"type": "backbone/RidgeNetV2", "base_width": 8, "depths": [1, 1, 1, 1]},
        "neck": {"type": "neck/DeltaFusionV2", "in_channels": [16, 32, 64], "width": 16},
        "head": {"type": "head/ApexHead", "num_classes": 2, "width": 16, "num_convs": 1,
                 "reg_max": 8},
    }
}


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """A tiny detector saved as a .pt checkpoint and exported as .onnx."""
    root = tmp_path_factory.mktemp("cli-models")
    torch.manual_seed(0)
    detector = LOFOP(TINY, class_names=NAMES, image_size=64, device="cpu")
    return detector.save(root / "tiny.pt"), detector.export(root / "tiny.onnx")


def scene(path, color=(40, 90, 160)):
    rng = numpy.random.default_rng(sum(color))
    Image.fromarray(rng.integers(0, 255, (64, 96, 3), dtype=numpy.uint8)).save(path)
    return path


def video(path, frames=6):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
    rng = numpy.random.default_rng(1)
    for _ in range(frames):
        writer.write(rng.integers(0, 255, (64, 96, 3), dtype=numpy.uint8))
    writer.release()
    return path


def run_json(args, tmp_path):
    out = tmp_path / "out.json"
    assert main(["predict", *args, "--json", "-o", str(out)]) == 0
    return json.loads(out.read_text())


def test_checkpoint_on_a_folder(models, tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    scene(folder / "a.png")
    scene(folder / "b.png", color=(200, 10, 10))
    payload = run_json(["--model", str(models[0]), "--source", str(folder), "--conf", "0.0"],
                       tmp_path)
    assert [Path(item["image"]).name for item in payload] == ["a.png", "b.png"]
    assert all(set(item["names"]) <= set(NAMES) for item in payload)
    assert all(len(item["boxes"]) > 0 for item in payload)


def test_onnx_on_a_video_with_stride_classes_and_save(models, tmp_path):
    clip = video(tmp_path / "clip.mp4")
    payload = run_json([
        "--model", str(models[1]), "--source", str(clip), "--conf", "0.0",
        "--vid-stride", "2", "--classes", "cat", "--save", "--save-dir", str(tmp_path / "out"),
    ], tmp_path)
    assert [item["image"] for item in payload] == ["clip_0", "clip_2", "clip_4"]
    assert all(set(item["names"]) <= {"cat"} for item in payload)
    saved = sorted(Path(item["saved"]).name for item in payload)
    assert saved == ["clip_0.png", "clip_2.png", "clip_4.png"]
    assert all((tmp_path / "out" / name).is_file() for name in saved)


def test_mixed_sources_and_class_indices(models, tmp_path):
    image = scene(tmp_path / "x.png")
    clip = video(tmp_path / "clip.mp4", frames=2)
    payload = run_json([
        "--model", str(models[1]), "--source", str(image), str(clip),
        "--conf", "0.0", "--classes", "1",
    ], tmp_path)
    assert len(payload) == 3
    assert all(set(item["names"]) <= {"dog"} for item in payload)


def test_config_alias_and_score_threshold_alias_still_work(tmp_path):
    image = scene(tmp_path / "x.png")
    payload = run_json([
        "--config", "n", "--num-classes", "3", "--size", "64",
        "--source", str(image), "--score-threshold", "0.9",
    ], tmp_path)
    assert payload[0]["image"] == str(image)


def test_text_output_streams(models, tmp_path, capsys):
    image = scene(tmp_path / "x.png")
    assert main(["predict", "--model", str(models[1]), "--source", str(image),
                 "--conf", "0.0"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"{image}: ") and "detection(s)" in out


def test_show_stops_on_q(models, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(cv2, "imshow", lambda title, frame: shown.append(title))
    monkeypatch.setattr(cv2, "waitKey", lambda delay: ord("q") if len(shown) == 2 else -1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda title: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda title, prop: 1.0)
    clip = video(tmp_path / "clip.mp4")
    payload = run_json(["--model", str(models[1]), "--source", str(clip), "--show"], tmp_path)
    assert len(payload) == 2 and shown == ["LOFOP", "LOFOP"]


def test_onnx_rejects_training_options(models, tmp_path, capsys):
    image = scene(tmp_path / "x.png")
    code = main(["predict", "--model", str(models[1]), "--source", str(image),
                 "--checkpoint", str(models[0])])
    assert code == 2 and "do not apply to an exported" in capsys.readouterr().err


def test_unknown_class_is_an_error(models, tmp_path, capsys):
    image = scene(tmp_path / "x.png")
    code = main(["predict", "--model", str(models[1]), "--source", str(image),
                 "--classes", "zebra"])
    assert code == 2 and "zebra" in capsys.readouterr().err


def test_onnx_predict_runs_without_torch(models, tmp_path):
    clip = video(tmp_path / "clip.mp4", frames=3)
    out = tmp_path / "out.json"
    script = (
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.split('.')[0] == 'torch':\n"
        "            raise ImportError('torch blocked for this test')\n"
        "sys.meta_path.insert(0, Block())\n"
        "from lofop.cli import main\n"
        f"code = main(['predict', '--model', {str(models[1])!r}, '--source', {str(clip)!r},\n"
        f"             '--conf', '0.0', '--json', '-o', {str(out)!r}])\n"
        "assert code == 0 and 'torch' not in sys.modules\n"
    )
    run = subprocess.run([sys.executable, "-c", script], cwd=PROJECT_ROOT,
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr
    assert len(json.loads(out.read_text())) == 3
