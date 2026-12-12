"""Tests for the Keras-style model summary (lofop.utils.summarize_model)."""

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from lofop.core.exceptions import LofopError  # noqa: E402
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
        assert rows["stem"].output_shapes == ("(1, 8, 8, 8)",)
        # A module called twice lists every output it produced.
        assert rows["shared"].output_shapes == ("(1, 4, 8, 8)", "(1, 4, 4, 4)")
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
    def test_render_layout():
        text = str(summarize_model(Branchy(), 16))
        lines = text.splitlines()
        assert lines[0] == 'Model: "Branchy"'
        assert lines[1] == "Input: (1, 3, 16, 16) on cpu"
        assert any(line.startswith("  0 (Conv2d)") for line in lines)
        # The second output of the shared conv sits on its own continuation line.
        shared = next(i for i, line in enumerate(lines) if line.startswith("shared (Conv2d)"))
        assert lines[shared + 1].strip() == "(1, 4, 4, 4)"
        assert "Total params:" in text and "Model size (INT8):" in text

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
