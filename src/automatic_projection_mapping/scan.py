"""Run a Gray code scan and build a Mapping.

`run_scan` is hardware-agnostic: it takes `show(img)` and `grab()` callables.
`SDLProjector` / `OpenCVCamera` are the real-hardware implementations.
"""

from __future__ import annotations

import os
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
    lenient_bits: int = 2,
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
    return build_mapping(captures, proj_size, min_contrast, lenient_bits)


def build_mapping(
    captures: list[np.ndarray],
    proj_size: tuple[int, int],
    min_contrast: float = 12.0,
    lenient_bits: int = 2,
) -> Mapping:
    """Decode a full set of captures (also used to re-decode saved ones)."""
    w, h = proj_size
    px, py, valid = graycode.decode(captures, w, h, min_contrast, lenient_bits)
    ref = captures[0]
    if ref.ndim == 2:
        ref = cv2.cvtColor(ref, cv2.COLOR_GRAY2BGR)
    return Mapping(px.astype(np.float32), py.astype(np.float32), valid, ref, (w, h))


class WindowClosed(KeyboardInterrupt):
    """The projector window was dismissed (Esc, q or closing it)."""


class SDLProjector:
    """Fullscreen SDL window on the projector's output.

    SDL can request fullscreen on a specific output, which also works on
    Wayland (where a client cannot position its own windows). `display` is the
    SDL display index; by default the only display of resolution `size`.
    """

    def __init__(self, size: tuple[int, int], display: int | None = None):
        if os.environ.get("WAYLAND_DISPLAY"):
            os.environ.setdefault("SDL_VIDEODRIVER", "wayland,x11")
        # libdecor's GTK plugin can hang window creation; fullscreen needs no
        # decorations anyway.
        os.environ.setdefault("SDL_VIDEO_WAYLAND_ALLOW_LIBDECOR", "0")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame

        self.pg = pygame
        pygame.display.init()
        sizes = pygame.display.get_desktop_sizes()
        if display is None:
            matches = [i for i, s in enumerate(sizes) if tuple(s) == tuple(size)]
            if len(matches) != 1:
                pygame.display.quit()
                raise RuntimeError(
                    f"cannot pick a {size[0]}x{size[1]} display among {sizes}; "
                    "pass --display"
                )
            display = matches[0]
        self.size = size
        self.screen = pygame.display.set_mode(size, pygame.FULLSCREEN, display=display)
        pygame.mouse.set_visible(False)
        if self.screen.get_size() != tuple(size):
            got = self.screen.get_size()
            self.close()
            raise RuntimeError(f"display {display} gave a {got} window, wanted {size}")

    def show(self, img: np.ndarray) -> None:
        """Show a gray or BGR uint8 image of the projector's size. Esc aborts."""
        code = cv2.COLOR_GRAY2RGB if img.ndim == 2 else cv2.COLOR_BGR2RGB
        rgb = np.ascontiguousarray(cv2.cvtColor(img, code))
        surf = self.pg.image.frombuffer(rgb, (rgb.shape[1], rgb.shape[0]), "RGB")
        self.screen.blit(surf, (0, 0))
        self.pg.display.flip()
        if self._quit_requested():
            raise WindowClosed

    def _quit_requested(self) -> bool:
        return any(
            e.type == self.pg.QUIT
            or (e.type == self.pg.KEYDOWN and e.key in (self.pg.K_ESCAPE, self.pg.K_q))
            for e in self.pg.event.get()
        )

    def hold(self, img: np.ndarray, seconds: float | None = None) -> None:
        """Keep `img` up for `seconds`, or until Esc/q."""
        end = None if seconds is None else time.monotonic() + seconds
        try:
            while end is None or time.monotonic() < end:
                self.show(img)
                time.sleep(0.03)
        except KeyboardInterrupt:
            pass

    def close(self) -> None:
        self.pg.display.quit()


class OpenCVCamera:
    """V4L2 webcam with manual exposure / white balance and a settle delay.

    `settle` seconds are waited after a pattern is shown; `flush` frames are
    then discarded to drain the driver's buffer, and `average` frames are
    averaged to reduce noise.
    """

    def __init__(
        self,
        index: int = 0,
        size: tuple[int, int] | None = (1920, 1080),
        exposure: float | None = None,
        settle: float = 0.3,
        flush: int = 5,
        average: int = 2,
    ):
        self.cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        # MJPG: uncompressed YUYV is only a few fps at high resolutions.
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        if size:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.settle, self.flush, self.average = settle, flush, average
        self.lock(exposure)

    def lock(self, exposure: float | None) -> None:
        # V4L2: 1 = manual exposure, 3 = auto.
        self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        if exposure is not None:
            self.set_exposure(exposure)
        self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
        self.cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)

    def set_exposure(self, exposure: float) -> None:
        if not self.cap.set(cv2.CAP_PROP_EXPOSURE, exposure):
            raise RuntimeError(f"camera rejected exposure {exposure}")

    def calibrate_exposure(
        self,
        lo: int = 2,
        hi: int = 1250,
        max_clipped: float = 0.01,
        flicker_step: int = 100,
    ) -> int:
        """Pick the longest manual exposure at which at most `max_clipped` of
        the frame saturates. Call while the projector shows white.

        Units are V4L2's 100 us; the result is rounded down to a multiple of
        `flicker_step` (one 50 Hz mains half-period) when possible.
        """

        def fits(e: int) -> bool:
            self.set_exposure(e)
            frame = self.grab()
            return float((frame.max(axis=2) >= 250).mean()) <= max_clipped

        if fits(hi):
            best = hi
        else:
            best = lo
            while hi - lo > max(2, lo // 20):
                mid = int(round((lo * hi) ** 0.5))
                mid = min(max(mid, lo + 1), hi - 1)
                if fits(mid):
                    best = lo = mid
                else:
                    hi = mid
        if best >= flicker_step:
            best -= best % flicker_step
        self.set_exposure(best)
        return best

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
