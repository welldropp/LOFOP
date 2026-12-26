"""Dataset format adapter contract.

An adapter translates one on-disk annotation format to and from the canonical
:class:`~lofop.data.dataset.Dataset` model. Adapters register into the
``dataset_format`` registry group under the format's user-facing name
(``"coco"``, ``"yolo"``, ``"voc"``), which is what the dataset manager and the
CLI resolve. Third-party formats plug in the same way from plugins.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from PIL import Image

from lofop.core.logging import get_logger
from lofop.data.dataset import BoxAnnotation, Dataset
from lofop.data.orientation import open_file
from lofop.registries import HUB

logger = get_logger(__name__)

FORMATS = HUB.get_or_new("dataset_format")


def objects_only(dataset: Dataset, format_name: str) -> dict[int, list[BoxAnnotation]]:
    """The annotations of each sample (by index) without COCO crowd regions.

    A crowd region covers many objects with one box, and COCO marks it so
    that training and evaluation skip it. ``format_name`` has no such mark:
    written as an ordinary object, the region would be trained on.
    """
    kept = {i: [a for a in sample.annotations if not a.is_crowd]
            for i, sample in enumerate(dataset.samples)}
    dropped = sum(len(s.annotations) - len(kept[i]) for i, s in enumerate(dataset.samples))
    if dropped:
        logger.warning("Left out %d crowd region(s) of %r: %s has no mark for them, and they are "
                       "not single objects", dropped, dataset.name, format_name)
    return kept


def copy_image(source: Path, target: Path) -> None:
    """Copy an image into an exported dataset, unless ``target`` exists.

    Annotation files name images by path, and one from elsewhere can name any
    file of this computer. Only a file that opens as an image is copied, so an
    exported dataset never carries a password or key file along.
    """
    if not source.is_file() or target.exists():
        return
    try:
        with open_file(source):
            pass
    except (OSError, Image.DecompressionBombError):
        logger.warning("Did not copy %s: it is not an image", source)
        return
    target.write_bytes(source.read_bytes())


class DatasetAdapter(ABC):
    """Loads and saves one annotation format.

    ``source``/``target`` semantics are format-specific (a JSON file for COCO,
    a dataset root directory for YOLO and VOC); each adapter documents its
    layout. Adapters must be stateless so one instance can serve many calls.
    """

    @abstractmethod
    def load(self, source: str | Path, *, name: str | None = None) -> Dataset:
        """Read annotations from ``source`` into a canonical dataset.

        Args:
            source: Format-specific location of the annotations.
            name: Dataset name override; defaults to something derived from
                ``source``.

        Raises:
            DataError: On missing/unreadable/malformed inputs.
        """

    @abstractmethod
    def save(self, dataset: Dataset, target: str | Path) -> None:
        """Write ``dataset`` to ``target`` in this adapter's format.

        Args:
            dataset: Canonical dataset to export.
            target: Format-specific destination; parents are created.

        Raises:
            DataError: If the dataset cannot be represented or written.
        """
