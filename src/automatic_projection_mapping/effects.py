"""Per-segment effects, as stills or animation.

Effects are defined in camera space (positions are what the camera saw), but are
evaluated on a `Canvas`: a list of pixels with precomputed features. A canvas can
describe camera pixels (previews, `apm render` input) or projector pixels
(playback, no per-frame warping). Needs only numpy and OpenCV.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable

import cv2
import numpy as np

from .mapping import InverseMap


# Strongly different colours (BGR) for telling segments apart.
PALETTE = np.array(
    [
        (0, 0, 1),  # red
        (0, 1, 0),  # green
        (1, 0, 0),  # blue
        (0, 1, 1),  # yellow
        (1, 0, 1),  # magenta
        (1, 1, 0),  # cyan
        (0, 0.45, 1),  # orange
    ],
    np.float32,
)


@dataclass
class Canvas:
    shape: tuple[int, int]  # (H, W) of the images produced
    index: np.ndarray  # flat indices of the pixels that belong to a segment
    label: np.ndarray  # segment (1..n) of each such pixel
    x: np.ndarray  # position over the content's width, 0..1
    y: np.ndarray  # position, same scale as x (so circles stay round)
    edge: np.ndarray  # distance to the segment's outline, camera px
    centers: np.ndarray  # (n+1, 2) segment centroids in x/y units
    center: tuple[float, float]  # middle of the content in x/y units
    swatch: np.ndarray  # (n+1,) palette index, differing between neighbours

    @property
    def n(self) -> int:
        return len(self.centers) - 1


def edge_distance(labels: np.ndarray) -> np.ndarray:
    """Distance of every segment pixel to the nearest pixel of another label."""
    lab = labels.astype(np.float32)
    k = np.ones((3, 3), np.uint8)
    boundary = (cv2.dilate(lab, k) != lab) | (cv2.erode(lab, k) != lab)
    inner = ((labels > 0) & ~boundary).astype(np.uint8)
    return cv2.distanceTransform(inner, cv2.DIST_L2, 3)


def neighbour_colouring(labels: np.ndarray, colours: int, reach: int = 8) -> np.ndarray:
    """A palette index per label such that segments within about `reach` px of
    each other differ (greedy; with too few colours the least used one wins)."""
    n = int(labels.max())
    out = np.full(n + 1, -1, np.int32)
    kernel = np.ones((2 * reach + 1,) * 2, np.uint8)
    used = np.zeros(colours, int)
    for i in range(1, n + 1):
        ys, xs = np.nonzero(labels == i)
        if len(ys) == 0:
            continue
        window = (
            slice(max(ys.min() - reach, 0), ys.max() + reach + 1),
            slice(max(xs.min() - reach, 0), xs.max() + reach + 1),
        )
        part = labels[window]
        near = part[cv2.dilate((part == i).astype(np.uint8), kernel) > 0]
        taken = out[np.unique(near)]
        clashes = np.bincount(taken[taken >= 0], minlength=colours)
        out[i] = np.lexsort((used, clashes))[0]
        used[out[i]] += 1
    return np.maximum(out, 0)


def _frame(labels: np.ndarray):
    ys, xs = np.nonzero(labels)
    if len(ys) == 0:
        raise ValueError("no segments")
    x0, y0 = xs.min(), ys.min()
    scale = max(xs.max() - x0, ys.max() - y0, 1)
    lab = labels[ys, xs]
    n = int(labels.max())
    count = np.maximum(np.bincount(lab, minlength=n + 1), 1)
    centers = np.stack(
        [
            (np.bincount(lab, xs, n + 1) / count - x0) / scale,
            (np.bincount(lab, ys, n + 1) / count - y0) / scale,
        ],
        axis=1,
    ).astype(np.float32)
    center = (float((xs.max() - x0) / 2 / scale), float((ys.max() - y0) / 2 / scale))
    return x0, y0, scale, centers, center


def _canvas(labels, lab_img, cam_x, cam_y, edge_img) -> Canvas:
    x0, y0, scale, centers, center = _frame(labels)
    index = np.flatnonzero(lab_img)
    return Canvas(
        lab_img.shape,
        index,
        lab_img.ravel()[index].astype(np.int32),
        ((cam_x.ravel()[index] - x0) / scale).astype(np.float32),
        ((cam_y.ravel()[index] - y0) / scale).astype(np.float32),
        edge_img.ravel()[index].astype(np.float32),
        centers,
        center,
        neighbour_colouring(labels, len(PALETTE)),
    )


def camera_canvas(labels: np.ndarray) -> Canvas:
    ys, xs = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1]].astype(np.float32)
    return _canvas(labels, labels, xs, ys, edge_distance(labels))


def projector_canvas(labels: np.ndarray, inv: InverseMap) -> Canvas:
    w, h = inv.cam_size
    if labels.shape != (h, w):
        raise ValueError(
            f"segments are {labels.shape[1]}x{labels.shape[0]}, mapping is {w}x{h}"
        )
    lab = cv2.remap(labels.astype(np.float32), inv.map_x, inv.map_y, cv2.INTER_NEAREST)
    lab[~inv.valid] = 0
    edge = inv.warp(edge_distance(labels))
    return _canvas(labels, lab.astype(np.int32), inv.map_x, inv.map_y, edge)


def hsv(h, s=1.0, v=1.0) -> np.ndarray:
    """Vectorised HSV (all 0..1, hue wraps) to float32 BGR 0..1."""
    h = np.asarray(h, np.float32)[..., None]
    k = (np.array([1.0, 3.0, 5.0], np.float32) + h * 6.0) % 6.0
    ramp = np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0)
    s = np.asarray(s, np.float32)[..., None] if np.ndim(s) else s
    v = np.asarray(v, np.float32)[..., None] if np.ndim(v) else v
    return (v * (1.0 - s * ramp)).astype(np.float32)


def _random(c: Canvas, salt: int) -> np.ndarray:
    """A fixed random number in 0..1 per segment."""
    return np.random.default_rng(salt).random(c.n + 1).astype(np.float32)


def _glow(c: Canvas, width: float = 5.0) -> np.ndarray:
    return np.exp(-c.edge / width)


def _paint(colors: np.ndarray, c: Canvas, intensity) -> np.ndarray:
    return colors[c.label] * np.asarray(intensity, np.float32)[..., None]


# Each effect returns float BGR 0..1 for every canvas pixel at time t (seconds).


def fill(c: Canvas, t: float) -> np.ndarray:
    """A fixed colour per object with a bright inner rim."""
    return _paint(hsv(_random(c, 1), 0.9), c, 0.35 + 0.65 * _glow(c))


def rainbow(c: Canvas, t: float) -> np.ndarray:
    """A rainbow drifting across the objects, one flat hue per object."""
    hue = c.centers[:, 0] * 0.9 + c.centers[:, 1] * 0.3 - 0.15 * t
    return _paint(hsv(hue), c, 0.5 + 0.5 * _glow(c))


def ripple(c: Canvas, t: float) -> np.ndarray:
    """Rings of light expanding from the middle of the scene."""
    d = np.hypot(c.x - c.center[0], c.y - c.center[1])
    wave = (0.5 + 0.5 * np.cos(2 * np.pi * (d * 3.0 - 0.8 * t))) ** 3
    return _paint(hsv(_random(c, 2) * 0.25 + 0.05 * t + 0.5), c, 0.08 + 0.92 * wave)


def sparkle(c: Canvas, t: float) -> np.ndarray:
    """Objects light up at random moments and fade out."""
    rate = 0.25 + 0.5 * _random(c, 3)
    phase = t * rate + _random(c, 4)
    flash = np.exp(-4.0 * (phase % 1.0))
    # a new hue for every flash
    hue = _random(c, 5) + np.floor(phase) * 0.381966
    return _paint(hsv(hue, 0.85, 0.05 + 0.95 * flash), c, np.ones_like(c.x))


def neon(c: Canvas, t: float) -> np.ndarray:
    """Glowing outlines with a highlight sweeping sideways."""
    sweep = np.exp(-(((c.x - (t * 0.35) % 1.4 + 0.2) / 0.08) ** 2))
    base = _paint(hsv(_random(c, 6) + 0.08 * t), c, _glow(c, 3.0))
    return np.minimum(base + (0.8 * sweep)[:, None], 1.0)


def inspect(c: Canvas, t: float) -> np.ndarray:
    """Every segment solid, neighbours in different colours, white outlines:
    for judging the segmentation and alignment."""
    out = PALETTE[c.swatch[c.label]]
    out[c.edge < 1.0] = 1.0
    return out


EFFECTS: dict[str, Callable[[Canvas, float], np.ndarray]] = {
    "inspect": inspect,
    "fill": fill,
    "rainbow": rainbow,
    "ripple": ripple,
    "sparkle": sparkle,
    "neon": neon,
}
PARTY = ("sparkle", "neon")


def party(c: Canvas, t: float, hold: float = 20.0, fade: float = 2.0) -> np.ndarray:
    """Cycle through the animated effects with a crossfade."""
    i, into = divmod(t, hold)
    out = EFFECTS[PARTY[int(i) % len(PARTY)]](c, t)
    left = hold - into
    if left < fade:
        mix = 1.0 - left / fade
        out = out * (1 - mix) + EFFECTS[PARTY[(int(i) + 1) % len(PARTY)]](c, t) * mix
    return out


EFFECTS["party"] = party


_WORKERS = min(8, os.cpu_count() or 1)
_POOL = ThreadPoolExecutor(_WORKERS)


def _chunks(c: Canvas, count: int) -> list[Canvas]:
    """The canvas split into pixel ranges that can be drawn independently."""
    cuts = np.linspace(0, len(c.index), count + 1).astype(int)
    return [
        replace(c, index=c.index[s], label=c.label[s], x=c.x[s], y=c.y[s],
                edge=c.edge[s])
        for s in map(slice, cuts[:-1], cuts[1:])
    ]


def draw(c: Canvas, effect: str, t: float = 0.0, brightness: float = 1.0) -> np.ndarray:
    """A uint8 BGR image of the canvas' size; black outside the segments."""
    out = np.zeros((c.shape[0] * c.shape[1], 3), np.uint8)

    def work(part: Canvas) -> None:
        colors = EFFECTS[effect](part, t) * (255.0 * brightness)
        out[part.index] = np.clip(colors, 0, 255).astype(np.uint8)

    list(_POOL.map(work, _chunks(c, _WORKERS)))
    return out.reshape(*c.shape, 3)
