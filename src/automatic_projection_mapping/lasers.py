"""Laser mode: a black picture with a few thin bright points and lines.

In a room with smoke or haze, a single lit projector pixel becomes a visible
beam, and a lit line becomes a sheet ("curtain") of light. These presets do not
use the scan or the segmentation; they only need the projector's size.

A preset is `fn(pen, t)`. Coordinates are in units of half the picture's height:
y runs from -1 (top) to 1 (bottom), x from -pen.aspect to pen.aspect, so circles
stay round. Needs only numpy and OpenCV.
"""

from __future__ import annotations

import colorsys
import math
from typing import Callable

import cv2
import numpy as np

TAU = 2 * math.pi
FAR = 4.0  # lines this long reach past every edge of the picture


class Pen:
    """Draws thin shapes on a black picture of the projector's size."""

    def __init__(self, size: tuple[int, int], brightness: float = 1.0, beam: int = 2):
        w, h = size
        self.img = np.zeros((h, w, 3), np.uint8)
        self.unit, self.aspect = h / 2, w / h
        self.cx, self.cy = w / 2, h / 2
        self.brightness, self.beam = brightness, max(1, int(beam))

    def px(self, x: float, y: float) -> tuple[int, int]:
        return round(self.cx + x * self.unit), round(self.cy + y * self.unit)

    def color(self, hue: float = 0.0, sat: float = 0.0, value: float = 1.0) -> tuple[int, ...]:
        """BGR; white by default, since white carries the most light."""
        r, g, b = colorsys.hsv_to_rgb(hue % 1.0, sat, float(np.clip(value, 0, 1)))
        k = 255 * self.brightness
        return int(b * k), int(g * k), int(r * k)

    def dot(self, x: float, y: float, color) -> None:
        cv2.circle(self.img, self.px(x, y), self.beam - 1, color, -1, cv2.LINE_AA)

    def line(self, a, b, color) -> None:
        cv2.line(self.img, self.px(*a), self.px(*b), color, self.beam, cv2.LINE_AA)

    def path(self, points, color, closed: bool = False) -> None:
        pts = np.array([self.px(x, y) for x, y in points], np.int32)
        cv2.polylines(self.img, [pts], closed, color, self.beam, cv2.LINE_AA)


def _spread(i: int, salt: float = 0.0) -> float:
    """A fixed pseudo-random number in 0..1 for index i."""
    return (math.sin(i * 12.9898 + salt * 78.233) * 43758.5453) % 1.0


def _polygon(sides: int, radius: float, turn: float, cx: float = 0.0, cy: float = 0.0):
    return [(cx + radius * math.cos(turn + TAU * k / sides),
             cy + radius * math.sin(turn + TAU * k / sides)) for k in range(sides)]


# Points ----------------------------------------------------------------------


def dots(p: Pen, t: float) -> None:
    """A swarm of single points drifting on their own loops; every beam is one pixel
    of light, so they cross and part like a school of fireflies."""
    for i in range(40):
        fx, fy = 0.15 + 0.5 * _spread(i, 1), 0.15 + 0.5 * _spread(i, 2)
        x = 0.95 * p.aspect * math.sin(fx * t + TAU * _spread(i, 3))
        y = 0.95 * math.sin(fy * t * 1.3 + TAU * _spread(i, 4))
        twinkle = 0.7 + 0.3 * math.sin(t * 3 + i)
        p.dot(x, y, p.color(t * 0.03 + i / 40, 0.0 if i % 3 else 0.6, twinkle))


def comets(p: Pen, t: float) -> None:
    """Bright heads on looping paths, each dragging a fading tail."""
    for i in range(7):
        hue = i / 7 + t * 0.02
        fx, fy = 0.3 + 0.4 * _spread(i, 5), 0.3 + 0.4 * _spread(i, 6)
        phase_x, phase_y = TAU * _spread(i, 7), TAU * _spread(i, 8)
        last = None
        for k in range(36):
            u = t - k * 0.035
            at = (0.9 * p.aspect * math.sin(fx * u + phase_x),
                  0.9 * math.sin(fy * u * 1.7 + phase_y))
            color = p.color(hue, 0.0 if k == 0 else 0.7, (1 - k / 36) ** 1.5)
            if last is None:
                p.dot(*at, color)
            else:
                p.line(last, at, color)
            last = at


# Curtains --------------------------------------------------------------------


def curtain(p: Pen, t: float) -> None:
    """Vertical lines hung across the room, swaying like a curtain in a draught."""
    n = 36
    for i in range(n):
        x = (i / (n - 1) * 2 - 1) * p.aspect
        top = x + 0.22 * math.sin(t * 1.1 + i * 0.30) + 0.08 * math.sin(t * 2.3 + i * 0.7)
        bottom = x + 0.22 * math.sin(t * 1.1 + i * 0.30 - 1.2) + 0.08 * math.sin(t * 2.3 + i * 0.7 + 2)
        p.line((top, -1.1), (bottom, 1.1), p.color(0.55 + 0.25 * math.sin(t * 0.2 + i * 0.1), 0.5))


def fan(p: Pen, t: float) -> None:
    """Two fans of beams, one from the floor and one from the ceiling, opening and
    closing and sweeping through each other."""
    n = 17
    for source, sign, hue in ((1.15, -1, 0.0), (-1.15, 1, 0.5)):
        sweep = 0.55 * math.sin(t * 0.45 + (0 if sign < 0 else 1.5))
        width = 0.10 + 0.07 * (1 + math.sin(t * 0.8 + sign))
        for i in range(n):
            angle = -math.pi / 2 * (-sign) + sweep + (i - (n - 1) / 2) * width
            tip = (math.cos(angle) * FAR, source + math.sin(angle) * FAR)
            p.line((0.0, source), tip, p.color(hue + i / n * 0.15 + t * 0.02, 0.6 if i % 2 else 0.0))


def sweep(p: Pen, t: float) -> None:
    """Long lines turning around moving pivots, like searchlights."""
    for i in range(4):
        cx = 0.6 * p.aspect * math.sin(t * (0.21 + 0.07 * i) + i * 1.9)
        cy = 0.5 * math.sin(t * (0.17 + 0.05 * i) + i * 0.7)
        angle = t * (0.5 + 0.25 * i) * (1 if i % 2 else -1) + i
        d = (math.cos(angle) * FAR, math.sin(angle) * FAR)
        p.line((cx - d[0], cy - d[1]), (cx + d[0], cy + d[1]),
               p.color(0.1 + i * 0.22 + t * 0.01, 0.0 if i == 0 else 0.7))


def ribbon(p: Pen, t: float) -> None:
    """Waves rolling across the picture, offset in phase so they twist into a ribbon."""
    xs = np.linspace(-p.aspect, p.aspect, 140)
    n = 9
    for i in range(n):
        phase = i * 0.45 + t * 0.9
        amp = 0.55 * math.sin(t * 0.37 + i * 0.2) + 0.1
        ys = amp * np.sin(xs * (2.2 + math.sin(t * 0.2)) + phase) * np.cos(xs * 0.7 + t * 0.3 + i * 0.1)
        p.path(list(zip(xs, ys + (i - n / 2) * 0.05)), p.color(0.5 + i / n * 0.3 + t * 0.02, 0.55))


# Shapes ----------------------------------------------------------------------


def polygons(p: Pen, t: float) -> None:
    """Nested outlines of triangles, squares and more, turning in opposite
    directions as they breathe in and out."""
    for i in range(6):
        sides = 3 + i % 4
        radius = 0.25 + 0.14 * i + 0.1 * math.sin(t * 0.8 + i)
        turn = t * 0.35 * (1 if i % 2 else -1) + i * 0.4
        cx, cy = 0.15 * math.sin(t * 0.3 + i) * p.aspect, 0.1 * math.cos(t * 0.4 + i)
        p.path(_polygon(sides, radius, turn, cx, cy), p.color(t * 0.03 + i / 6, 0.0 if i % 2 else 0.6), True)


def tunnel(p: Pen, t: float) -> None:
    """Outlines rushing towards you, twisted a little more the further away they are."""
    rings = 12
    for k in range(rings):
        depth = ((k + t * 0.6) % rings) / rings  # 0 far, 1 close
        radius = 0.04 + 2.4 * depth ** 2
        turn = t * 0.2 + (1 - depth) * 1.2
        cx, cy = 0.2 * math.sin(t * 0.3) * (1 - depth), 0.12 * math.cos(t * 0.23) * (1 - depth)
        p.path(_polygon(6, radius, turn, cx, cy),
               p.color(0.55 + 0.3 * depth + t * 0.01, 0.5, min(1.0, depth * 4)), True)


LASERS: dict[str, Callable[[Pen, float], None]] = {
    "dots": dots,
    "comets": comets,
    "curtain": curtain,
    "fan": fan,
    "sweep": sweep,
    "ribbon": ribbon,
    "polygons": polygons,
    "tunnel": tunnel,
}
SHOW = tuple(LASERS)


def render(preset: str, size: tuple[int, int], t: float = 0.0, brightness: float = 1.0,
           beam: int = 2) -> np.ndarray:
    """A uint8 BGR picture (height, width, 3); `beam` is the width of lines in pixels.
    "show" runs through all the presets with a crossfade."""
    if preset == "show":
        hold, fade = 25.0, 3.0
        i, into = divmod(t, hold)
        a = render(SHOW[int(i) % len(SHOW)], size, t, brightness, beam)
        left = hold - into
        if left >= fade:
            return a
        mix = 1.0 - left / fade
        b = render(SHOW[(int(i) + 1) % len(SHOW)], size, t, brightness, beam)
        return cv2.addWeighted(a, 1 - mix, b, mix, 0)
    pen = Pen(size, brightness, beam)
    LASERS[preset](pen, t)
    return pen.img


NAMES = ["show", *LASERS]
