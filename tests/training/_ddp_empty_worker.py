"""Run under torchrun by tests/training/test_scaling.py (not a test module).

Usage: torchrun --nproc_per_node 2 _ddp_empty_worker.py <out_dir> <model> [<model> ...]
Steps each model through the Trainer's DistributedDataParallel engine on
batches with objects, without objects, with objects on one rank only, and
with objects again, then writes this rank's weights to ``<out_dir>``.
"""

import os
import sys

import torch

from lofop import Detector
from lofop.training import Trainer


def main() -> None:
    out_dir, names = sys.argv[1], sys.argv[2:]
    torch.set_num_threads(1)
    weights = {}
    for name in names:
        torch.manual_seed(0)  # identical initial weights on every rank
        model = Detector(name, num_classes=2, image_size=64, device="cpu").model
        trainer = Trainer(model, [None] * 4, epochs=1, batch_size=2, workers=0, amp=False,
                          device="cpu", checkpoint_dir=os.path.join(out_dir, name))
        assert trainer.distributed
        rank = torch.distributed.get_rank()
        trainer._engine.train()
        for objects in (1, 0, rank, 1):
            target = {"boxes": torch.tensor([[8.0, 8.0, 40.0, 48.0]])[:objects],
                      "labels": torch.tensor([1])[:objects]}
            if hasattr(model, "mask_head"):
                target["masks"] = torch.ones(objects, 16, 16)
            if hasattr(model, "keypoint_head"):
                target["keypoints"] = torch.full(
                    (objects, model.keypoint_head.num_keypoints, 3), 2.0)
            trainer.optimizer.zero_grad(set_to_none=True)
            trainer._engine(torch.rand(2, 3, 64, 64), [target] * 2)["total"].backward()
            trainer.optimizer.step()
        weights[name] = {k: v.detach() for k, v in model.named_parameters()}
    torch.save(weights, os.path.join(out_dir, f"rank{rank}.pt"))
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
