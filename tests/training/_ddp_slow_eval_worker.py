"""Run under torchrun by tests/training/test_fast_validation.py (not a test module).

Usage: torchrun --nproc_per_node 2 _ddp_slow_eval_worker.py <out_dir> <timeout> <seconds>
Trains two epochs in a process group that gives up on a collective after
``timeout`` seconds. On rank 0 the first epoch's checkpoint and the second
epoch's evaluation each take ``seconds``.
"""

import os
import sys
import time
from datetime import timedelta

import torch

from lofop import Detector
from lofop.data.synthetic import generate_shapes_dataset
from lofop.training import DetectionMetrics, DetectionTorchDataset, Trainer


def main() -> None:
    out_dir, timeout, seconds = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.distributed.init_process_group("gloo", timeout=timedelta(seconds=timeout))
    rank = torch.distributed.get_rank()
    data = DetectionTorchDataset(generate_shapes_dataset(
        os.path.join(out_dir, f"images{rank}"), num_images=4, image_size=64, seed=0),
        image_size=64)
    model = Detector("lofop-n", num_classes=2, image_size=64, device="cpu").model
    trainer = Trainer(model, data, data, epochs=2, batch_size=2, workers=0, device="cpu",
                      checkpoint_dir=os.path.join(out_dir, "ckpt"))
    assert trainer.distributed
    calls = []

    def evaluate():
        calls.append("evaluate")
        time.sleep(seconds if len(calls) == 2 else 0)
        return DetectionMetrics(0.5, 0.1 * len(calls), 0.5, 0.5, {})

    def slow_save(*args, **kwargs):
        time.sleep(seconds if kwargs["epoch"] == 0 else 0)
        return save(*args, **kwargs)

    save, trainer.checkpoints.save = trainer.checkpoints.save, slow_save
    trainer.evaluate = evaluate
    trainer.fit()
    torch.save({"best": trainer.best_value, "calls": calls,
                "weights": {k: v.detach() for k, v in model.named_parameters()}},
               os.path.join(out_dir, f"rank{rank}.pt"))
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
