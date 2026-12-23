"""Tests for the model benchmark utility and metric table."""

import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from lofop.training.evaluator import DetectionMetrics  # noqa: E402
from lofop.utils import (  # noqa: E402
    benchmark_model,
    count_flops,
    render_csv,
    render_json,
    render_table,
    write_reports,
)


class TestFlops:
    @staticmethod
    def test_conv_flops_exact():
        # 1 conv: out 4x8x8, kernel 3x3, in 3 channels -> 2*4*64*9*3 MAC-FLOPs.
        model = nn.Conv2d(3, 4, 3, padding=1)
        assert count_flops(model, image_size=8) == 2 * 4 * 8 * 8 * 9 * 3

    @staticmethod
    def test_linear_counted():
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(3 * 4 * 4, 5)

            def forward(self, x):
                return self.fc(x.flatten(1))

        assert count_flops(Tiny(), image_size=4) == 2 * 5 * 48

    @staticmethod
    def test_rectangular_input():
        model = nn.Conv2d(3, 4, 3, padding=1)
        assert count_flops(model, image_size=(6, 10)) == 2 * 4 * 6 * 10 * 9 * 3

    @staticmethod
    def test_custom_forward_counts_layers_the_plain_forward_skips():
        class TwoHeads(nn.Module):
            def __init__(self):
                super().__init__()
                self.main = nn.Conv2d(3, 4, 1)
                self.extra = nn.Conv2d(4, 2, 1)

            def forward(self, x):
                return self.main(x)

            def predict(self, x):
                return self.extra(self.main(x))

        model = TwoHeads()
        plain = count_flops(model, image_size=4)
        full = count_flops(model, image_size=4, forward=model.predict)
        assert plain == 2 * 4 * 16 * 3
        assert full == plain + 2 * 2 * 16 * 4


class TestAttentionFlops:
    """Attention's matrix products count, however the layer computes them.

    One 4-head self-attention over 10 tokens of width 32: four 32x32 linear
    layers, then query x key and weights x value.
    """

    TOKENS, WIDTH, HEADS = 10, 32, 4
    LINEAR = 2 * 4 * TOKENS * WIDTH * WIDTH
    PRODUCTS = 2 * 2 * HEADS * TOKENS * TOKENS * (WIDTH // HEADS)

    @staticmethod
    def count(attend):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.attend = attend

            def forward(self, x):
                return self.attend(x.flatten()[:320].reshape(1, 10, 32))

        return count_flops(Net().eval(), image_size=16)

    @pytest.mark.parametrize("need_weights", [False, True])
    def test_the_built_in_layer(self, need_weights):
        class SelfAttention(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.MultiheadAttention(32, 4, batch_first=True)

            def forward(self, x):
                return self.layer(x, x, x, need_weights=need_weights)[0]

        assert self.count(SelfAttention()) == self.LINEAR + self.PRODUCTS
        assert torch.backends.mha.get_fastpath_enabled()
        assert torch.backends.cuda.flash_sdp_enabled()

    @pytest.mark.parametrize("kind", ["written out", "scaled_dot_product_attention"])
    def test_separate_projections(self, kind):
        class SelfAttention(nn.Module):
            def __init__(self):
                super().__init__()
                self.q, self.k, self.v, self.out = (nn.Linear(32, 32) for _ in range(4))

            def forward(self, x):
                q, k, v = (layer(x).reshape(1, 10, 4, 8).transpose(1, 2)
                           for layer in (self.q, self.k, self.v))
                if kind == "written out":
                    mixed = torch.softmax(q @ k.transpose(-2, -1), dim=-1) @ v
                else:
                    mixed = nn.functional.scaled_dot_product_attention(q, k, v)
                return self.out(mixed.transpose(1, 2).reshape(1, 10, 32))

        assert self.count(SelfAttention()) == self.LINEAR + self.PRODUCTS

    def test_inside_inference_mode(self):
        """A parameter as a module's input (query embeddings) included."""
        class Queries(nn.Module):
            def __init__(self):
                super().__init__()
                self.queries = nn.Parameter(torch.rand(1, 10, 32))
                self.layer = nn.MultiheadAttention(32, 4, batch_first=True)

            def forward(self, x):
                return self.layer(self.queries, x, x)[0]

        model = Queries()
        with torch.inference_mode():
            assert self.count(model) == self.LINEAR + self.PRODUCTS

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = model

            @torch.inference_mode()
            def forward(self, x):
                return self.layers(x.flatten()[:320].reshape(1, 10, 32))

        assert count_flops(Net().eval(), image_size=16) == self.LINEAR + self.PRODUCTS
        model(torch.rand(1, 10, 32)).sum().backward()  # the model still trains
        assert model.queries.grad is not None

    @staticmethod
    def test_the_same_count_every_time():
        class DependsOnTheImage(nn.Module):
            def forward(self, x):
                found = x[0, 0][x[0, 0] > 0].reshape(-1, 1)
                return found @ found.T

        assert len({count_flops(DependsOnTheImage(), image_size=16) for _ in range(3)}) == 1

    @staticmethod
    def test_lf_detr():
        from lofop import Detector

        model = Detector("lf-detr-n", device="cpu").model.eval()
        assert count_flops(model, 640, forward=model.predict) / 1e9 == pytest.approx(9.27, abs=0.01)


class TestReportAndTable:
    @staticmethod
    def make_report(accuracy=None):
        model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.SiLU())
        return benchmark_model(model, "tiny", image_size=16, accuracy=accuracy)

    def test_structural_metrics_measured(self):
        report = TestReportAndTable.make_report()
        assert report.parameters == sum(
            p.numel() for p in nn.Conv2d(3, 4, 3, padding=1).parameters()
        )
        assert report.flops > 0
        assert report.size_mb > 0
        assert report.cpu_fps and report.cpu_fps > 0

    def test_table_dashes_without_accuracy(self):
        table = render_table([TestReportAndTable.make_report()])
        assert "| mAP@50 | - |" in table
        assert "Parameters" in table and "FLOPs" in table and "Model Size" in table

    def test_table_fills_accuracy_when_measured(self):
        metrics = DetectionMetrics(
            map50=0.5, map50_95=0.3, precision=0.7, recall=0.6, per_class_ap50={}
        )
        table = render_table([TestReportAndTable.make_report(accuracy=metrics)])
        assert "| mAP@50 | 0.5000 |" in table
        assert "| Recall | 0.6000 |" in table

    def test_reference_columns_render_verbatim(self):
        table = render_table(
            [TestReportAndTable.make_report()],
            reference_columns={"Reference (paper)": {"Parameters": "20,000,000"}},
        )
        assert "Reference (paper)" in table
        assert "20,000,000" in table


class TestCsvJsonExport:
    @staticmethod
    def make_report(accuracy=None):
        model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.SiLU())
        return benchmark_model(model, "tiny", image_size=16, accuracy=accuracy)

    def test_record_is_flat_and_none_safe(self):
        record = TestCsvJsonExport.make_report().to_record()
        assert record["name"] == "tiny" and record["parameters"] > 0
        assert record["map50"] is None  # no accuracy supplied

    def test_record_fills_accuracy(self):
        metrics = DetectionMetrics(
            map50=0.5, map50_95=0.3, precision=0.7, recall=0.6, per_class_ap50={}, f1=0.65
        )
        record = TestCsvJsonExport.make_report(accuracy=metrics).to_record()
        assert record["map50"] == 0.5 and record["f1"] == 0.65

    def test_csv_has_header_and_row(self):
        csv_text = render_csv([TestCsvJsonExport.make_report()])
        lines = csv_text.strip().splitlines()
        assert lines[0].startswith("name,parameters,flops")
        assert len(lines) == 2

    def test_json_roundtrips(self):
        import json

        data = json.loads(render_json([TestCsvJsonExport.make_report()]))
        assert isinstance(data, list) and data[0]["name"] == "tiny"

    def test_write_reports_creates_three_files(self, tmp_path):
        written = write_reports([TestCsvJsonExport.make_report()], tmp_path / "res")
        assert set(written) == {"md", "csv", "json"}
        assert all(path.is_file() for path in written.values())
