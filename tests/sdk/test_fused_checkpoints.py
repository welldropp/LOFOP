"""Fused models save, reload and refuse training (audit A31)."""

from __future__ import annotations

import pytest
import torch

from lofop import LOFOP
from lofop.core.exceptions import LofopError, ModelError
from lofop.models.blocks import has_folded
from lofop.training import Trainer


def _flat(output) -> torch.Tensor:
    if torch.is_tensor(output):
        return output.flatten()
    if isinstance(output, dict):
        output = list(output.values())
    return torch.cat([_flat(part) for part in output if part is not None])


@pytest.mark.parametrize("name", ["lofop-n", "lofop-mb-n", "lofop-n-v1", "lofop-seg", "lf-detr-n"])
def test_a_fused_model_reloads_fused_with_identical_outputs(tmp_path, name):
    torch.manual_seed(0)
    model = LOFOP(name, class_names=["a", "b"]).fuse()
    path = model.save(tmp_path / "fused.pt")
    assert torch.load(path, weights_only=True)["lofop"]["fused"] is True

    reloaded = LOFOP(path)

    assert reloaded.fused and has_folded(reloaded.model)
    image = torch.rand(1, 3, 96, 96)
    with torch.no_grad():
        assert torch.equal(_flat(model.model(image)), _flat(reloaded.model(image)))


def test_unfused_checkpoints_do_not_record_fused(tmp_path):
    path = LOFOP("lofop-n").save(tmp_path / "plain.pt")

    assert "fused" not in torch.load(path, weights_only=True)["lofop"]
    assert not LOFOP(path).fused


def test_fused_checkpoints_without_the_record_still_load(tmp_path):
    # Written before checkpoints recorded "fused": recognised by their keys.
    path = LOFOP("lofop-n").fuse().save(tmp_path / "old.pt")
    payload = torch.load(path, weights_only=True)
    del payload["lofop"]["fused"]
    torch.save(payload, path)

    assert LOFOP(path).fused


def _write_state(tmp_path, state):
    path = tmp_path / "raw.pt"
    torch.save(state, path)
    return path


def test_a_checkpoint_for_another_architecture_raises_model_error(tmp_path):
    path = LOFOP("lofop-n").save(tmp_path / "n.pt")
    state = torch.load(path, weights_only=True)["model"]

    with pytest.raises(ModelError, match="do not fit this architecture"):
        LOFOP("lofop-s", checkpoint=_write_state(tmp_path, state))


def test_training_a_fused_model_is_refused():
    model = LOFOP("lofop-n").fuse()

    with pytest.raises(LofopError, match="fused for inference"):
        model.train(data="never-read.yaml")


def test_the_trainer_refuses_a_fused_module():
    module = LOFOP("lofop-n").fuse().model

    with pytest.raises(ValueError, match="fused for inference"):
        Trainer(module, train_data=None)


def test_has_folded_tracks_fuse():
    model = LOFOP("lofop-n")
    assert not has_folded(model.model)
    model.fuse()
    assert has_folded(model.model)
