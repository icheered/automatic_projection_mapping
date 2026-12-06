"""Run an effect in an ordinary window on this computer, without a projector.

For developing effects and audio visualisations: edits to `effects.py` are
picked up while it runs. The window shows the scene photo lit by the effect
(Tab: the raw projector image instead)."""

from __future__ import annotations

import importlib
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from . import audio, effects, segment
from .mapping import Mapping

MAX_WIDTH = 1280


def lit_scene(m: Mapping, frame: np.ndarray) -> np.ndarray:
    """What the camera would see: the scene dimly lit, plus the projected light."""
    seen = cv2.remap(frame, m.cam_to_proj_x, m.cam_to_proj_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    seen[~m.valid] = 0
    base = (m.reference.astype(np.float32) * 0.25)
    return np.clip(base + seen.astype(np.float32), 0, 255).astype(np.uint8)


class Preview:
    def __init__(self, folder: Path, effect: str, brightness: float = 1.0,
                 speed: float = 1.0, fps: float = 30.0,
                 audio_source: str | None = None, reload: bool = True,
                 rotate: int = 90):
        self.m = Mapping.load(folder / "mapping.npz")
        self.labels = segment.load_labels(folder / "segments.npz")
        self.effect, self.brightness, self.speed = effect, brightness, speed
        self.fps, self.audio_source = fps, audio_source
        self.reload = reload
        self.rotate = rotate  # degrees counterclockwise, for the window only
        self.listener: audio.Listener | None = None
        self.raw = False
        self.error: str | None = None
        self.canvas = effects.projector_canvas(self.labels, self.m.invert())
        self.source = Path(effects.__file__)
        self.stamp = self.source.stat().st_mtime

    def reload_effects(self) -> None:
        stamp = self.source.stat().st_mtime
        if stamp == self.stamp:
            return
        self.stamp = stamp
        try:
            importlib.reload(effects)
            self.canvas = effects.projector_canvas(self.labels, self.m.invert())
            self.error = None
            print("reloaded effects.py", flush=True)
        except Exception:
            self.error = traceback.format_exc().strip().splitlines()[-1]
            print(traceback.format_exc(), flush=True)

    def signals(self):
        if not effects.uses_signals(self.effect):
            return None
        if self.listener is None:
            self.listener = audio.Listener(self.audio_source)
        if not self.listener.running and self.listener.error is None:
            if not self.listener.start():
                print(self.listener.error, flush=True)
        return self.listener.signals

    def render(self, t: float) -> np.ndarray:
        frame = effects.draw(self.canvas, self.effect, t * self.speed,
                             self.brightness, self.signals())
        return frame if self.raw else lit_scene(self.m, frame)

    def run(self) -> None:
        import os

        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame

        if os.environ.get("WAYLAND_DISPLAY"):  # as the projector window does
            os.environ.setdefault("SDL_VIDEODRIVER", "wayland,x11")
        os.environ.setdefault("SDL_VIDEO_WAYLAND_ALLOW_LIBDECOR", "0")
        pygame.display.init()
        pygame.font.init()
        font = pygame.font.Font(None, 26)
        names = sorted(effects.EFFECTS)
        screen = None
        start = time.monotonic()
        frames = 0
        try:
            while True:
                tick = time.monotonic()
                for e in pygame.event.get():
                    if e.type == pygame.QUIT:
                        return
                    if e.type == pygame.KEYDOWN:
                        if e.key in (pygame.K_ESCAPE, pygame.K_q):
                            return
                        if e.key == pygame.K_TAB:
                            self.raw = not self.raw
                        if e.key in (pygame.K_RIGHT, pygame.K_LEFT):
                            step = 1 if e.key == pygame.K_RIGHT else -1
                            i = names.index(self.effect) if self.effect in names else 0
                            self.effect = names[(i + step) % len(names)]
                            start = time.monotonic()
                if self.reload:
                    self.reload_effects()
                    names = sorted(effects.EFFECTS)
                if self.effect not in effects.EFFECTS:
                    self.effect = names[0]
                try:
                    img = self.render(time.monotonic() - start)
                except Exception:
                    self.error = traceback.format_exc().strip().splitlines()[-1]
                    img = np.zeros((self.m.proj_size[1], self.m.proj_size[0], 3), np.uint8)
                turn = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180,
                        270: cv2.ROTATE_90_CLOCKWISE}.get(self.rotate % 360)
                if turn is not None:
                    img = cv2.rotate(img, turn)
                h, w = img.shape[:2]
                if screen is None:  # once: the window manager decides its size
                    scale = min(1.0, MAX_WIDTH / w)
                    screen = pygame.display.set_mode(
                        (int(w * scale), int(h * scale)), pygame.RESIZABLE)
                    pygame.display.set_caption("apm preview")
                screen = pygame.display.get_surface()  # fresh after a resize
                size = screen.get_size()
                img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
                rgb = np.ascontiguousarray(img[:, :, ::-1])
                screen.blit(pygame.image.frombuffer(rgb, size, "RGB"), (0, 0))
                label = f"{self.effect}   (</>: effect, Tab: view, Esc: quit)"
                screen.blit(font.render(label, True, (255, 255, 255), (0, 0, 0)), (6, 6))
                if self.error:
                    screen.blit(font.render(self.error[:150], True, (255, 90, 90),
                                            (0, 0, 0)), (6, size[1] - 28))
                pygame.display.flip()
                frames += 1
                time.sleep(max(0.0, 1.0 / self.fps - (time.monotonic() - tick)))
        except KeyboardInterrupt:
            pass
        finally:
            if self.listener is not None:
                self.listener.stop()
            pygame.display.quit()


class PreviewWindow:
    """Stands in for the projector (`show`/`close`) in `apm serve --preview`:
    an ordinary window with the scene lit by whatever the stage shows."""

    def __init__(self, folder_of, rotate: int = 90, reload: bool = True):
        import os

        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        if os.environ.get("WAYLAND_DISPLAY"):
            os.environ.setdefault("SDL_VIDEODRIVER", "wayland,x11")
        os.environ.setdefault("SDL_VIDEO_WAYLAND_ALLOW_LIBDECOR", "0")
        import pygame

        self.pg, self.folder_of, self.rotate, self.reload = pygame, folder_of, rotate, reload
        self.raw = False
        self.mappings: dict[Path, Mapping] = {}
        self.source = Path(effects.__file__)
        self.stamp = self.source.stat().st_mtime
        pygame.display.init()
        self.screen = None

    def _mapping(self) -> Mapping | None:
        folder = self.folder_of()
        if folder is None:
            return None
        if folder not in self.mappings:
            try:
                self.mappings[folder] = Mapping.load(folder / "mapping.npz")
            except (OSError, ValueError, KeyError):
                return None
        return self.mappings[folder]

    def show(self, img: np.ndarray) -> None:
        from .scan import WindowClosed

        pg = self.pg
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key in (pg.K_ESCAPE, pg.K_q)):
                raise WindowClosed
            if e.type == pg.KEYDOWN and e.key == pg.K_TAB:
                self.raw = not self.raw
        if self.reload:
            stamp = self.source.stat().st_mtime
            if stamp != self.stamp:
                self.stamp = stamp
                try:
                    importlib.reload(effects)
                    print("reloaded effects.py", flush=True)
                except Exception:
                    print(traceback.format_exc(), flush=True)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        m = self._mapping()
        if not self.raw and m is not None and img.shape[1::-1] == tuple(m.proj_size):
            img = lit_scene(m, img)
        turn = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180,
                270: cv2.ROTATE_90_CLOCKWISE}.get(self.rotate % 360)
        if turn is not None:
            img = cv2.rotate(img, turn)
        h, w = img.shape[:2]
        if self.screen is None:
            scale = min(1.0, MAX_WIDTH / w)
            pg.display.set_mode((int(w * scale), int(h * scale)), pg.RESIZABLE)
            pg.display.set_caption("apm preview")
        screen = pg.display.get_surface()
        size = screen.get_size()
        self.screen = screen
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        screen.blit(pg.image.frombuffer(rgb, size, "RGB"), (0, 0))
        pg.display.flip()

    def close(self) -> None:
        self.pg.display.quit()
