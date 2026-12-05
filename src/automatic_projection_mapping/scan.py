"""Run a Gray code scan and build a Mapping.

`run_scan` is hardware-agnostic: it takes `show(img)` and `grab()` callables.
`OpenCVProjector` / `OpenCVCamera` are the real-hardware implementations.
"""

from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np

from . import graycode
from .mapping import Mapping


def run_scan(
    show: Callable[[np.ndarray], None],
    grab: Callable[[], np.ndarray],
    proj_size: tuple[int, int],
    min_contrast: float = 12.0,
    progress: Callable[[int, int], None] | None = None,
) -> Mapping:
    """Project each pattern with `show`, capture with `grab` (BGR or gray uint8,
    must return the frame *after* the pattern has settled), decode."""
    w, h = proj_size
    patterns = graycode.generate(w, h)
    captures = []
    for i, pat in enumerate(patterns):
        show(pat)
        captures.append(grab())
        if progress:
            progress(i + 1, len(patterns))
    px, py, valid = graycode.decode(captures, w, h, min_contrast)
    ref = captures[0]
    if ref.ndim == 2:
        ref = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)
    return Mapping(px.astype(np.float32), py.astype(np.float32), valid, ref, (w, h))


class OpenCVProjector:
    """Fullscreen OpenCV window placed on the projector's monitor.

    `offset` is the top-left of the projector monitor in desktop coordinates,
    e.g. (1920, 0) if it is extended to the right of a 1920-wide laptop screen.
    """

    def __init__(self, size: tuple[int, int], offset: tuple[int, int] = (0, 0)):
        self.size = size
        self.name = "projector"
        cv2.namedWindow(self.name, cv2.WINDOW_NORMAL)
        cv2.moveWindow(self.name, *offset)
        cv2.setWindowProperty(self.name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def show(self, img: np.ndarray) -> None:
        cv2.imshow(self.name, img)
        cv2.waitKey(1)

    def close(self) -> None:
        cv2.destroyWindow(self.name)


class OpenCVCamera:
    """Webcam with exposure/white balance locked and a settle delay.

    `settle` seconds are waited after a pattern is shown; `flush` frames are
    then discarded to drain the driver's buffer, and `average` frames are
    averaged to reduce noise.
    """

    def __init__(
        self,
        index: int = 0,
        size: tuple[int, int] | None = None,
        exposure: float | None = None,
        settle: float = 0.15,
        flush: int = 3,
        average: int = 2,
    ):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        if size:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.settle, self.flush, self.average = settle, flush, average
        self.lock(exposure)

    def lock(self, exposure: float | None) -> None:
        # V4L2: 1 = manual exposure, 3 = auto. Other backends differ; if the
        # image brightness drifts during a scan, set exposure explicitly.
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        if exposure is not None:
            self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    def grab(self) -> np.ndarray:
        time.sleep(self.settle)
        for _ in range(self.flush):
            self.cap.read()
        frames = []
        for _ in range(self.average):
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError("camera read failed")
            frames.append(frame.astype(np.float32))
        return np.mean(frames, axis=0).astype(np.uint8)

    def close(self) -> None:
        self.cap.release()
