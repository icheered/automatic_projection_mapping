"""Per-segment effects, as stills or animation.

Effects are defined on what the camera saw, turned upright (down is the
projector's down, however the camera was held), and are evaluated on a `Canvas`: a list of pixels with precomputed features. A canvas can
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
    top: np.ndarray  # (n+1,) highest point of each segment in y units

    @property
    def n(self) -> int:
        return len(self.centers) - 1


# Outline widths are given in pixels of a scene this wide (the first scan's), and
# scale with the content so effects look the same with any camera.
REFERENCE_WIDTH = 720.0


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


UPRIGHT = (0.0, 1.0)


def camera_down(inv: InverseMap) -> tuple[float, float]:
    """The direction in the camera picture (unit x, y) in which projector rows
    increase. The projector hangs level, so this is "down" in the room even if
    the camera was rolled or held sideways."""
    ys, xs = np.nonzero(inv.valid)
    if len(ys) < 3:
        return UPRIGHT
    ys, xs = ys[::17], xs[::17]
    design = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float64)
    seen = np.stack([inv.map_x[ys, xs], inv.map_y[ys, xs]], axis=1)
    down = np.linalg.lstsq(design, seen, rcond=None)[0][1]
    length = float(np.hypot(*down))
    return (float(down[0] / length), float(down[1] / length)) if length > 1e-9 else UPRIGHT


def _rotate(x, y, down: tuple[float, float]):
    """Camera coordinates to (rightwards, downwards) in the room."""
    dx, dy = down
    return x * dy - y * dx, x * dx + y * dy


def _frame(labels: np.ndarray, down: tuple[float, float]):
    ys, xs = np.nonzero(labels)
    if len(ys) == 0:
        raise ValueError("no segments")
    lab = labels[ys, xs]
    xs, ys = _rotate(xs, ys, down)
    x0, y0 = xs.min(), ys.min()
    scale = max(xs.max() - x0, ys.max() - y0, 1)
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
    top = np.full(n + 1, ys.max(), np.float64)
    np.minimum.at(top, lab, ys)
    return x0, y0, scale, centers, center, ((top - y0) / scale).astype(np.float32)


def _canvas(labels, lab_img, cam_x, cam_y, edge_img, down) -> Canvas:
    x0, y0, scale, centers, center, top = _frame(labels, down)
    cam_x, cam_y = _rotate(cam_x, cam_y, down)
    index = np.flatnonzero(lab_img)
    to_reference = REFERENCE_WIDTH / scale
    return Canvas(
        lab_img.shape,
        index,
        lab_img.ravel()[index].astype(np.int32),
        ((cam_x.ravel()[index] - x0) / scale).astype(np.float32),
        ((cam_y.ravel()[index] - y0) / scale).astype(np.float32),
        (edge_img.ravel()[index] * to_reference).astype(np.float32),
        centers,
        center,
        neighbour_colouring(labels, len(PALETTE)),
        top,
    )


def camera_canvas(labels: np.ndarray, down: tuple[float, float] = UPRIGHT) -> Canvas:
    ys, xs = np.mgrid[0 : labels.shape[0], 0 : labels.shape[1]].astype(np.float32)
    return _canvas(labels, labels, xs, ys, edge_distance(labels), down)


def projector_canvas(labels: np.ndarray, inv: InverseMap) -> Canvas:
    w, h = inv.cam_size
    if labels.shape != (h, w):
        raise ValueError(
            f"segments are {labels.shape[1]}x{labels.shape[0]}, mapping is {w}x{h}"
        )
    lab = cv2.remap(labels.astype(np.float32), inv.map_x, inv.map_y, cv2.INTER_NEAREST)
    lab[~inv.valid] = 0
    edge = inv.warp(edge_distance(labels))
    return _canvas(labels, lab.astype(np.int32), inv.map_x, inv.map_y, edge,
                   camera_down(inv))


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


def reading_order(centers: np.ndarray, row_height: float = 0.1) -> np.ndarray:
    """Position of each label (1..n) in a shelf by shelf, left to right walk.
    A new row starts `row_height` (x/y units) below the current row's first."""
    labels = np.arange(1, len(centers))
    row = np.zeros(len(centers), int)
    current, top = 0, None
    for i in labels[np.argsort(centers[1:, 1])]:
        if top is None or centers[i, 1] - top > row_height:
            current, top = current + 1, centers[i, 1]
        row[i] = current
    walk = labels[np.lexsort((centers[1:, 0], row[1:]))]
    rank = np.full(len(centers), -1)
    rank[walk] = np.arange(len(walk))
    return rank


def tour(c: Canvas, t: float, step: float = 0.6) -> np.ndarray:
    """One segment at a time, shelf by shelf, over faint outlines of the rest."""
    now = int(t / step) % max(c.n, 1)
    current = reading_order(c.centers)[c.label] == now
    out = np.zeros((len(c.label), 3), np.float32)
    out[c.edge < 1.0] = 0.12
    out[current] = PALETTE[c.swatch[c.label[current]]]
    out[current & (c.edge < 1.0)] = 1.0
    return out


def _hash(a: np.ndarray, b: np.ndarray, salt: float = 0.0) -> np.ndarray:
    """Repeatable pseudo random 0..1 per pair of (integer valued) floats."""
    v = np.sin(a * 12.9898 + b * 78.233 + salt * 37.719) * 43758.5453
    return (v - np.floor(v)).astype(np.float32)


# BGR
BAUBLES = np.array([(0.05, 0.0, 1.0), (0.1, 0.85, 0.0), (0.0, 0.65, 1.0)], np.float32)
BULBS = np.array(
    [(0, 0.05, 1), (0.1, 1, 0.1), (0, 0.7, 1), (1, 0.3, 0.05)], np.float32
)


def christmas(c: Canvas, t: float) -> np.ndarray:
    """Objects in red, green and gold (some candy striped) that flare up now and
    then, wrapped in chasing fairy lights."""
    lab = c.label
    kind = c.swatch[lab] % 3
    phase = t * (0.2 + 0.3 * _random(c, 11)) + _random(c, 12)
    flare = np.exp(-5.0 * (phase % 1.0))[lab]
    out = BAUBLES[kind] * (0.35 + 0.65 * flare)[:, None]
    # candy canes: moving diagonal stripes on a changing selection of objects
    pick = _hash(lab.astype(np.float32), np.float32(np.floor(t / 4.0)), 1.0) > 0.82
    red = ((c.x + c.y) * 45.0 - t * 2.0) % 1.0 < 0.5
    stripes = np.where(red[:, None], BAUBLES[0], np.float32(1.0))
    out = np.where(pick[:, None], stripes * 0.85, out)
    # fairy lights: round bulbs on a grid, kept where they cross an outline
    rim = c.edge < 4.0
    u, v = c.x[rim] * 62.0, c.y[rim] * 62.0
    iu, iv = np.floor(u), np.floor(v)
    r = np.hypot(u - iu - 0.5, v - iv - 0.5)
    glow = np.clip((0.48 - r) / 0.18, 0.0, 1.0)
    colour = BULBS[((_hash(iu, iv, 2.0) * 4 + np.floor(t * 1.5)) % 4).astype(np.int64)]
    twinkle = 0.65 + 0.35 * np.sin(t * 5.0 + 6.28 * _hash(iu, iv, 3.0))
    bulbs = colour * (glow * twinkle)[:, None].astype(np.float32)
    # the object's colour stays visible, dimmed, between the bulbs
    out[rim] = np.maximum(out[rim] * 0.35, bulbs)
    return out


def _snowflakes(c: Canvas, t: float, cells: float, fall: float, salt: float):
    """One layer of falling, swaying flakes: 0..1 per pixel."""
    u = c.x * cells + 0.35 * np.sin(t * 0.9 + c.y * 9.0 + salt)
    v = (c.y - t * fall) * cells
    iu, iv = np.floor(u), np.floor(v)
    du = u - iu - (0.25 + 0.5 * _hash(iu, iv, salt))
    dv = v - iv - (0.25 + 0.5 * _hash(iu, iv, salt + 1.0))
    present = _hash(iu, iv, salt + 2.0) < 0.55
    return present * np.clip((0.17 - np.hypot(du, dv)) / 0.07, 0.0, 1.0)


def winter(c: Canvas, t: float) -> np.ndarray:
    """Icy objects under a drifting aurora, with frost outlines, snow caps and
    falling snow."""
    lab = c.label
    wave = np.sin(c.centers[:, 0] * 7.0 - t * 0.5 + 2.0 * np.sin(t * 0.23))
    hue = (0.55 + 0.17 * wave + 0.04 * _random(c, 21)).astype(np.float32)
    level = (0.2 + 0.25 * (0.5 + 0.5 * np.sin(t * 0.8 + 6.28 * _random(c, 22))))
    out = (hsv(hue, 0.9) * level[:, None].astype(np.float32))[lab]
    frost = np.array((1.0, 0.85, 0.55), np.float32)
    out += frost * (0.75 * np.exp(-c.edge / 2.0))[:, None]
    # snow lying on top of things, with an uneven lower side
    depth = 0.007 + 0.004 * np.sin(c.x * 260.0) + 0.003 * np.sin(c.x * 97.0 + 1.0)
    out[c.y - c.top[lab] < depth] = (1.0, 0.97, 0.92)
    snow = _snowflakes(c, t, 22.0, 0.07, 3.0)
    snow = np.maximum(snow, 0.7 * _snowflakes(c, t, 37.0, 0.045, 8.0))
    out += snow[:, None].astype(np.float32)
    return np.minimum(out, 1.0)


def holidays(c: Canvas, t: float, hold: float = 45.0, fade: float = 3.0) -> np.ndarray:
    """Alternate between christmas and winter."""
    return _cycle(c, t, ("christmas", "winter"), hold, fade)


EFFECTS: dict[str, Callable[[Canvas, float], np.ndarray]] = {
    "christmas": christmas,
    "winter": winter,
    "holidays": holidays,
    "inspect": inspect,
    "tour": tour,
    "fill": fill,
    "rainbow": rainbow,
    "ripple": ripple,
    "sparkle": sparkle,
    "neon": neon,
}
PARTY = ("sparkle", "neon")


def _cycle(
    c: Canvas, t: float, names: tuple[str, ...], hold: float, fade: float
) -> np.ndarray:
    """Cycle through the named effects with a crossfade."""
    i, into = divmod(t, hold)
    out = EFFECTS[names[int(i) % len(names)]](c, t)
    left = hold - into
    if left < fade:
        mix = 1.0 - left / fade
        out = out * (1 - mix) + EFFECTS[names[(int(i) + 1) % len(names)]](c, t) * mix
    return out


def party(c: Canvas, t: float, hold: float = 20.0, fade: float = 2.0) -> np.ndarray:
    """Cycle through the favourite animations."""
    return _cycle(c, t, PARTY, hold, fade)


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
