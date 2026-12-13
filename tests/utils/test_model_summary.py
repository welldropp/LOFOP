"""Tests for the Keras-style model summary (lofop.utils.summarize_model)."""

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from lofop.core.exceptions import LofopError  # noqa: E402
from lofop.core.table import format_bytes  # noqa: E402
from lofop.utils import count_flops, summarize_model  # noqa: E402


class Branchy(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.ReLU())
        self.shared = nn.Conv2d(8, 4, 1)
        self.unused = nn.Linear(2, 2)

    def forward(self, x):
        feature = self.stem(x)
        small = nn.functional.max_pool2d(feature, 2)
        return {"big": self.shared(feature), "small": self.shared(small)}


def rows_by_name(summary):
    return {row.name: row for row in summary.rows}


class TestSummarizeModel:
    @staticmethod
    def test_rows_shapes_and_counts():
        summary = summarize_model(Branchy(), 16, depth=2)
        rows = rows_by_name(summary)
        assert list(rows) == ["stem", "stem.0", "stem.1", "shared", "unused"]
        assert rows["stem"].output_shapes == ("(None, 8, 8, 8)",)
        # A module called twice lists every output it produced.
        assert rows["shared"].output_shapes == ("(None, 4, 8, 8)", "(None, 4, 4, 4)")
        assert rows["unused"].output_shapes == ()
        assert rows["stem"].parameters == 8 * 3 * 9 + 8
        assert rows["stem.1"].parameters == 0 and rows["stem.1"].status == "-"
        assert summary.total_parameters == 8 * 27 + 8 + 4 * 8 + 4 + 2 * 2 + 2

    @staticmethod
    def test_depth_one_keeps_top_level_only():
        names = [row.name for row in summarize_model(Branchy(), 16, depth=1).rows]
        assert names == ["stem", "shared", "unused"]

    @staticmethod
    def test_trainability_states():
        model = Branchy()
        model.stem[0].bias.requires_grad_(False)
        model.shared.requires_grad_(False)
        summary = summarize_model(model, 16)
        rows = rows_by_name(summary)
        assert rows["stem"].status == "partial"
        assert rows["shared"].status == "no"
        assert rows["unused"].status == "yes"
        assert summary.non_trainable_parameters == 8 + 4 * 8 + 4

    @staticmethod
    def test_flops_and_sizes_match_their_definitions():
        model = Branchy()
        summary = summarize_model(model, (16, 24))
        assert summary.input_shape == (1, 3, 16, 24)
        assert summary.flops == count_flops(model, (16, 24))
        assert summary.size_mb_fp32 == pytest.approx(summary.total_parameters * 4 / 1e6)
        assert summary.size_mb_int8 == pytest.approx(summary.total_parameters / 1e6)

    @staticmethod
    def test_render_keras3_layout():
        text = summarize_model(Branchy(), 16).render()
        lines = text.splitlines()
        assert lines[0] == 'Model: "Branchy" (input: (1, 3, 16, 16), device: cpu)'
        # Keras 3 box layout: heavy header box, light body, one rule between rows.
        assert lines[1].startswith("┏") and lines[1].endswith("┓") and "┳" in lines[1]
        assert lines[2].startswith("┃ Layer (type)") and lines[2].endswith("Param # ┃")
        assert lines[3].startswith("┡") and "╇" in lines[3] and lines[3].endswith("┩")
        bottom = next(i for i, line in enumerate(lines) if line.startswith("└"))
        assert "┴" in lines[bottom] and lines[bottom].endswith("┘")
        widths = {len(line) for line in lines[1:bottom + 1]}
        assert len(widths) == 1                       # every table line is the same width
        assert sum(line.startswith("├") for line in lines) == len(summarize_model(
            Branchy(), 16).rows) - 1                   # a rule between consecutive rows
        assert "│ stem (Sequential)" in text and "│   0 (Conv2d)" in text

    @staticmethod
    def test_shapes_use_none_for_the_batch_and_list_multiple_outputs():
        text = summarize_model(Branchy(), 16).render()
        lines = text.splitlines()
        assert "(None, 8, 8, 8)" in text and "(1, 8, 8, 8)" not in text
        shared = next(i for i, line in enumerate(lines) if "shared (Conv2d)" in line)
        assert "│ [(None, 4, 8, 8)," in lines[shared]
        assert "│  (None, 4, 4, 4)]" in lines[shared + 1]
        assert lines[shared + 1].split("│")[1].strip() == ""   # no name on the continuation

    @staticmethod
    def test_param_column_is_right_aligned_with_separators():
        class Wide(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Conv2d(3, 1000, 1)

            def forward(self, x):
                return self.fc(x)

        line = next(line for line in summarize_model(Wide(), 4).render().splitlines()
                    if "fc (Conv2d)" in line)
        assert line.endswith("         4,000 │")

    @staticmethod
    def test_footer_matches_keras_wording():
        model = Branchy()
        model.shared.requires_grad_(False)
        summary = summarize_model(model, 16)
        footer = summary.render().splitlines()[-4:]
        total = summary.total_parameters
        assert footer[0] == f" Total params: {total:,} ({format_bytes(total * 4)})"
        trainable = summary.trainable_parameters
        assert footer[1] == f" Trainable params: {trainable:,} ({format_bytes(trainable * 4)})"
        assert footer[2] == f" Non-trainable params: 36 ({format_bytes(36 * 4)})"
        assert footer[3] == (f" Compute: {summary.gflops:,.2f} GFLOPs | Edge Size: "
                             f"{format_bytes(total * 2)} (FP16) / {format_bytes(total)} (INT8)")

    @staticmethod
    def test_title_carries_name_task_device_and_fused_state():
        summary = summarize_model(Branchy(), (16, 24), name="lofop-n", task="detect",
                                  fused=False)
        assert summary.render().splitlines()[0] == (
            'Model: "lofop-n" (detect, input: (1, 3, 16, 24), device: cpu, fused: no)')

    @staticmethod
    def test_ascii_fallback_and_trainable_column():
        model = Branchy()
        model.shared.requires_grad_(False)
        text = summarize_model(model, 16).render(ascii=True, show_trainable=True)
        assert not any(ch in text for ch in "┏┃┡│├└━─")
        lines = text.splitlines()
        assert set(lines[1]) == {"="} and set(lines[3]) == {"="}
        assert lines[2].startswith(" Layer (type)") and lines[2].endswith("Trainable")
        assert any(set(line) == {"-"} for line in lines)
        shared = next(line for line in lines if line.startswith(" shared (Conv2d)"))
        assert shared.rstrip().endswith(" N")
        assert next(line for line in lines if line.startswith(" unused")).rstrip().endswith(" Y")

    @staticmethod
    def test_parameter_bytes_follow_the_dtype():
        summary = summarize_model(Branchy().double(), 8, device="cpu", forward=lambda x: None)
        assert summary.parameter_bytes == summary.total_parameters * 8
        assert f"({format_bytes(summary.total_parameters * 8)})" in summary.footer()[0]

    @staticmethod
    def test_long_output_lists_collapse():
        class Many(nn.Module):
            def __init__(self):
                super().__init__()
                self.split = nn.Identity()

            def forward(self, x):
                return self.split([x] * 6)

        [row] = summarize_model(Many(), 4).rows
        assert len(row.output_shapes) == 4
        assert row.output_shapes[-1] == "... (+3 more)"

    @staticmethod
    def test_training_mode_is_restored():
        model = Branchy().train()
        summarize_model(model, 8)
        assert model.training

    @staticmethod
    @pytest.mark.parametrize("kwargs", [{"depth": 0}, {"input_size": 0}])
    def test_invalid_arguments(kwargs):
        with pytest.raises(LofopError):
            summarize_model(Branchy(), **kwargs)


class TestTable:
    @staticmethod
    @pytest.mark.parametrize(("size", "text"), [
        (0, "0.00 B"), (1023, "1023.00 B"), (1536, "1.50 KB"),
        (6.81 * 1024 ** 2, "6.81 MB"), (3 * 1024 ** 3, "3.00 GB"),
    ])
    def test_format_bytes(size, text):
        assert format_bytes(size) == text

    @staticmethod
    def test_unicode_detection():
        import io

        from lofop.core.table import stream_supports_unicode

        assert stream_supports_unicode(io.TextIOWrapper(io.BytesIO(), encoding="utf-8"))
        assert not stream_supports_unicode(io.TextIOWrapper(io.BytesIO(), encoding="ascii"))

    @staticmethod
    def test_table_module_is_torch_free():
        import subprocess
        import sys

        code = ("import sys, lofop.core.table as t; t.render_summary_table('x', [['a', 'b', '1']]);"
                "print('torch' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True).stdout
        assert out.strip() == "False"
