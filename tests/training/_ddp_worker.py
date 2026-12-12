"""Run under torchrun by tests/training/test_scaling.py (not a test module).

Usage: torchrun --nproc_per_node 2 _ddp_worker.py <coco.json> <image_root> <out_dir>
Trains a tiny v2 detector for one epoch with gradient accumulation and writes
this rank's final weights to ``<out_dir>/rank<r>.pt``.
"""

import os
import sys

import torch

from lofop.core.events import EventBus
from lofop.data import load_dataset
from lofop.models import ApexHead, DeltaFusionV2, LofopDetect, RidgeNetV2
from lofop.training import DetectionTorchDataset, Trainer


def main() -> None:
    annotations, image_root, out_dir = sys.argv[1:4]
    torch.manual_seed(0)  # identical initial weights on every rank
    backbone = RidgeNetV2(base_width=8, depths=(1, 1, 1, 1))
    neck = DeltaFusionV2(backbone.out_channels, width=16)
    head = ApexHead(2, 16, num_convs=1, reg_max=8)
    model = LofopDetect(backbone, neck, head, box_loss="ciou")
    data = DetectionTorchDataset(
        load_dataset("coco", annotations, image_root=image_root), image_size=64, augment=True,
    )
    bus = EventBus()
    saved = []
    bus.subscribe("checkpoint.saved", lambda event: saved.append(event["path"]))
    trainer = Trainer(
        model, data, epochs=1, batch_size=2, grad_accum_steps=2, lr=0.01, workers=0,
        amp=False, device="cpu", checkpoint_dir=os.path.join(out_dir, "ckpt"), events=bus,
    )
    assert trainer.distributed and trainer.model is model
    initial = {k: v.detach().clone() for k, v in model.named_parameters()}
    trainer.fit()
    rank = torch.distributed.get_rank()
    torch.save(
        {"params": {k: v.detach() for k, v in model.named_parameters()},
         "initial": initial, "saved": saved, "world": torch.distributed.get_world_size()},
        os.path.join(out_dir, f"rank{rank}.pt"),
    )
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
