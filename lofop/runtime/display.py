"""A live preview window for ``predict(show=True)`` / ``track(show=True)``.

:class:`Viewer` shows rendered frames in one OpenCV window and reports when
the user asks to stop: ``q`` or ``Esc`` pressed, or the window closed.
Torch-free; OpenCV loads when the first viewer is created.

LOFOP depends on ``opencv-python-headless``, which decodes video but has no
GUI. A live window needs the GUI build (``pip install opencv-python``) and a
display; without them the viewer raises a :class:`LofopError` that says so,
rather than OpenCV's "function is not implemented".
"""

from __future__ import annotations

from typing import Any

from lofop.core.exceptions import LofopError

__all__ = ["QUIT_KEYS", "Viewer"]

# Keys that end a show=True loop: q and Esc.
QUIT_KEYS = frozenset({ord("q"), ord("Q"), 27})

_NO_GUI = (
    "show=True needs an OpenCV build with GUI support and a display. LOFOP "
    "installs opencv-python-headless, which has no windows: run "
    "pip install opencv-python (and uninstall opencv-python-headless if both "
    "are present), or use save=True / Results.save() instead"
)


class Viewer:
    """One OpenCV window showing a stream of frames.

    Args:
        title: Window title.
        wait_ms: How long each frame waits for a key; 1 keeps video live.
    """

    def __init__(self, title: str = "LOFOP", *, wait_ms: int = 1) -> None:
        try:
            import cv2
        except ModuleNotFoundError as exc:
            raise LofopError(_NO_GUI) from exc
        self._cv2 = cv2
        self.title = title
        self.wait_ms = int(wait_ms)
        self._opened = False

    def show(self, image: Any) -> bool:
        """Display one RGB frame (PIL image or HWC uint8 array).

        Returns:
            ``False`` once the user pressed ``q`` / ``Esc`` or closed the
            window -- the caller should stop -- else ``True``.
        """
        import numpy

        cv2 = self._cv2
        frame = cv2.cvtColor(numpy.asarray(image), cv2.COLOR_RGB2BGR)
        try:
            cv2.imshow(self.title, frame)
            self._opened = True
            key = cv2.waitKey(self.wait_ms) & 0xFF
        except cv2.error as exc:
            raise LofopError(_NO_GUI, context={"opencv": cv2.__version__}) from exc
        if key in QUIT_KEYS:
            return False
        try:
            if cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) < 1:
                return False  # the user closed the window
        except cv2.error:
            pass
        return True

    def close(self) -> None:
        """Close the window, if it was opened."""
        if not self._opened:
            return
        try:
            self._cv2.destroyWindow(self.title)
            self._cv2.waitKey(1)  # let the GUI thread process the close
        except self._cv2.error:
            pass
        self._opened = False
