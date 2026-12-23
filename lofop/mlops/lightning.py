"""Follow a PyTorch Lightning run on the LOFOP event bus.

rfdetr trains with PyTorch Lightning and builds its ``Trainer`` itself. Lightning
adds the callbacks of every ``pytorch_lightning.callbacks_factory`` entry point
to each ``Trainer`` (its documented extension point). LOFOP registers
:func:`active_callbacks` there, which returns nothing unless the current thread
is inside :func:`follow` -- so other Lightning programs are left alone.

Inside :func:`follow`, the run's epochs, batches and checkpoint files arrive as
``train.epoch_end``, ``train.batch_end`` and ``checkpoint.saved``, and the run
stops after the current batch when it is asked to.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

from lofop.core.events import EventBus

__all__ = ["ENTRY_POINT_GROUP", "active_callbacks", "can_follow", "follow"]

ENTRY_POINT_GROUP = "pytorch_lightning.callbacks_factory"

_ACTIVE: ContextVar[Any] = ContextVar("lofop_lightning_follower", default=None)


def active_callbacks() -> list[Any]:
    """The callback of the :func:`follow` block being run, for Lightning's entry point."""
    follower = _ACTIVE.get()
    return [] if follower is None else [follower]


def can_follow() -> bool:
    """Whether Lightning is installed and will ask LOFOP for callbacks."""
    from importlib.metadata import entry_points
    from importlib.util import find_spec

    return find_spec("pytorch_lightning") is not None and any(
        point.value == f"{__name__}:{active_callbacks.__name__}"
        for point in entry_points(group=ENTRY_POINT_GROUP))


@contextmanager
def follow(events: EventBus, *, output_dir: str | Path, metric_names: Mapping[str, str],
           stop_requested: Callable[[], bool]) -> Iterator[Any]:
    """Report the Lightning runs started in this block on ``events``.

    Args:
        events: The bus that gets the training events.
        output_dir: Where the run writes its ``.pth`` / ``.ckpt`` files.
        metric_names: LOFOP metric name -> name of the logged Lightning metric.
        stop_requested: Asked after each batch; true ends the run.

    Yields:
        The callback. ``attached`` says whether a run used it, ``stopped``
        whether it ended one, and ``report_checkpoints()`` looks for files
        written after the last epoch.
    """
    follower = _follower_class()(events, Path(output_dir), metric_names, stop_requested)
    token = _ACTIVE.set(follower)
    try:
        yield follower
    finally:
        _ACTIVE.reset(token)


def _follower_class() -> type:
    from pytorch_lightning import Callback

    class Follower(Callback):
        def __init__(self, events: EventBus, output_dir: Path, metric_names: Mapping[str, str],
                     stop_requested: Callable[[], bool]) -> None:
            self.events, self.output_dir = events, output_dir
            self.metric_names, self.stop_requested = metric_names, stop_requested
            self.attached = self.stopped = self._validated = False
            self.epoch = 0
            self._files = self._checkpoints()

        # -- hooks ------------------------------------------------------------------

        def on_train_start(self, trainer: Any, pl_module: Any) -> None:
            self.attached = True

        def on_train_epoch_start(self, trainer: Any, pl_module: Any) -> None:
            if trainer.is_global_zero:  # files Lightning wrote after the last epoch_end
                self.report_checkpoints()
            self.epoch, self._validated = trainer.current_epoch, False

        def on_train_batch_end(self, trainer: Any, pl_module: Any, outputs: Any, batch: Any,
                               batch_idx: int) -> None:
            if trainer.is_global_zero and self.events.listeners("train.batch_end"):
                loss = outputs.get("loss") if isinstance(outputs, Mapping) else outputs
                self.events.emit("train.batch_end", epoch=trainer.current_epoch, batch=batch_idx,
                                 batches=int(trainer.num_training_batches),
                                 loss=None if loss is None else float(loss))
            self._stop_if_asked(trainer)

        def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
            self._validated = not trainer.sanity_checking

        def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
            if trainer.is_global_zero:
                self.report_checkpoints()
                logged = trainer.callback_metrics
                metrics = {name: float(logged[key]) for name, key in self.metric_names.items()
                           if key in logged} if self._validated else {}
                loss = logged.get("train/loss_epoch", logged.get("train/loss"))
                self.events.emit("train.epoch_end", epoch=trainer.current_epoch,
                                 loss=None if loss is None else float(loss),
                                 metrics=metrics or None)
            self._stop_if_asked(trainer)

        # -- helpers ----------------------------------------------------------------

        def _stop_if_asked(self, trainer: Any) -> None:
            stop = bool(self.stop_requested())
            if trainer.world_size > 1:  # every process must stop at the same batch
                stop = trainer.strategy.reduce_boolean_decision(stop, all=False)
            if stop:
                self.stopped = trainer.should_stop = True

        def _checkpoints(self) -> dict[Path, tuple[int, int]]:
            found = {}
            for path in sorted(self.output_dir.glob("*")):
                if path.suffix in (".pth", ".ckpt"):
                    info = path.stat()
                    found[path] = (info.st_mtime_ns, info.st_size)
            return found

        def report_checkpoints(self) -> None:
            before, self._files = self._files, self._checkpoints()
            for path, state in self._files.items():
                if before.get(path) != state:
                    self.events.emit("checkpoint.saved", path=str(path), epoch=self.epoch)

    return Follower
