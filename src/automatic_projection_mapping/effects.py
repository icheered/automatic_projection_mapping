"""Per-segment effects, as stills or animation.

Effects are defined on what the camera saw, turned upright (down is the
projector's down, however the camera was held), and are evaluated on a `Canvas`: a list of pixels with precomputed features. A canvas can
describe camera pixels (previews, `apm render` input) or projector pixels
(playback, no per-frame warping). Needs only numpy and OpenCV.
"""

from __future__ import annotations

import functools
import inspect as _inspect
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable

import cv2
import numpy as np

from .audio import BANDS, Signals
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
    extent: np.ndarray  # (n+1, 2) width and height of each segment in x/y units
    rise: np.ndarray  # height above the bottom of the scene in y units
    box: np.ndarray  # (n+1, 4) x0, y0, x1, y1 of each segment in x/y units (y down)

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
    low = np.full((n + 1, 2), np.inf)
    high = np.full((n + 1, 2), -np.inf)
    for axis, values in enumerate((xs, ys)):
        np.minimum.at(low[:, axis], lab, values)
        np.maximum.at(high[:, axis], lab, values)
    extent = (np.maximum(high - low, 0) / scale).astype(np.float32)
    top = ((top - y0) / scale).astype(np.float32)
    low, high = np.nan_to_num(low, posinf=0, neginf=0), np.nan_to_num(high, posinf=0, neginf=0)
    origin = np.array([x0, y0])
    box = np.concatenate([(low - origin) / scale, (high - origin) / scale], axis=1)
    return x0, y0, scale, centers, center, top, extent, box.astype(np.float32)


def _canvas(labels, lab_img, cam_x, cam_y, edge_img, down) -> Canvas:
    x0, y0, scale, centers, center, top, extent, box = _frame(labels, down)
    cam_x, cam_y = _rotate(cam_x, cam_y, down)
    index = np.flatnonzero(lab_img)
    to_reference = REFERENCE_WIDTH / scale
    y = ((cam_y.ravel()[index] - y0) / scale).astype(np.float32)
    return Canvas(
        lab_img.shape,
        index,
        lab_img.ravel()[index].astype(np.int32),
        ((cam_x.ravel()[index] - x0) / scale).astype(np.float32),
        y,
        (edge_img.ravel()[index] * to_reference).astype(np.float32),
        centers,
        center,
        neighbour_colouring(labels, len(PALETTE)),
        top,
        extent,
        2.0 * center[1] - y,
        box,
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
    c = _canvas(labels, lab.astype(np.int32), inv.map_x, inv.map_y, edge,
                camera_down(inv))
    # the camera sees the projector's lower edge at a slant; measure it in rows
    rows, columns = np.divmod(c.index, c.shape[1])
    rise = (rows.max() - rows) / max(np.ptp(columns), 1)
    return replace(c, rise=rise.astype(np.float32))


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


# Neon controls: name -> (low, high, default, label). Changed live by the stage.
NEON = {
    "base": (0.0, 1.0, 0.42, "Standard brightness"),
    "spot": (0.0, 1.5, 1.0, "Spotlight brightness"),
    "spot_speed": (0.0, 4.0, 1.0, "Spotlight speed"),
    "spot_size": (0.08, 0.6, 0.21, "Spotlight size"),
    "highlight": (0.0, 1.5, 1.0, "Highlight brightness"),
    "highlights": (0, 12, 5, "Highlights at a time"),
    "highlight_time": (1.0, 15.0, 4.5, "Highlight duration (s)"),
}
NEON_NOW = {k: v[2] for k, v in NEON.items()}


def _accents(c: Canvas, t: float, count: float = 5.0, lasts: float = 4.5):
    """How strongly each segment is being singled out (n+1,), 0..1. About `count`
    are lit at once, each for `lasts` seconds, preferably something shaped like a book."""
    every = lasts / max(count, 0.1)
    width, height = c.extent[:, 0], c.extent[:, 1]
    # book-sized and not a flat board: spines as well as covers facing front
    books = np.flatnonzero((height < 0.35) & (width < 0.25) & (height > 0.45 * width)
                           & (np.maximum(width, height) > 0.06))
    if len(books) < 8:
        books = np.arange(1, c.n + 1)
    out = np.zeros(c.n + 1, np.float32)
    if count < 0.5:
        return out
    for slot in range(int(np.floor((t - lasts) / every)), int(np.floor(t / every)) + 1):
        age = (t - slot * every) / lasts
        if 0.0 < age < 1.0:
            k = np.random.default_rng(slot + 100_000).choice(books)
            out[k] = max(out[k], np.sin(np.pi * age) ** 2)  # swell and ebb
    return out


def _beam(c: Canvas, t: float, speed: float = 1.0) -> tuple[float, float]:
    """Where the middle of the wandering flashlight points. The two periods do
    not divide, so the path keeps changing."""
    cx, cy = c.center
    t = t * speed
    return (cx * (1.0 + 0.85 * np.sin(0.23 * t)),
            cy * (1.0 + 0.7 * np.sin(0.37 * t + 1.0)))


def neon(c: Canvas, t: float) -> np.ndarray:
    """Glowing outlines that slowly change colour, brightened by a flashlight
    wandering over the shelves; now and then a book wakes up in a smoky shimmer
    at full brightness. Fades out towards the bottom of the scene."""
    o = NEON_NOW
    dim, gain = o["base"], o["highlight"]
    colors = hsv(_random(c, 6) + 0.025 * t)
    rim = _glow(c, 3.0)
    accent = _accents(c, t, o["highlights"], o["highlight_time"]).take(c.label)
    bx, by = _beam(c, t, o["spot_speed"])
    away = ((c.x - bx) ** 2 + (c.y - by) ** 2) / o["spot_size"] ** 2
    beam = o["spot"] * np.exp(-away * np.sqrt(away))  # broad middle, soft border
    level = rim * (dim + (1.0 - dim) * np.maximum(beam, accent * gain))
    lit = np.flatnonzero(accent)
    x, y = c.x[lit], c.y[lit]
    # slow bands of light drifting up through the accented objects
    wave = np.sin(y * 75.0 + 2.2 * t + 2.0 * np.sin(x * 55.0 - 0.9 * t))
    smoke = 0.5 + 0.5 * wave * np.sin(x * 130.0 + y * 30.0 + 1.3 * t)
    level[lit] += gain * accent[lit] * (0.15 + 0.75 * smoke)
    fade = np.clip(c.rise / 0.07, 0.0, 1.0)
    fade *= fade * (3.0 - 2.0 * fade)
    fade += accent * (np.sqrt(fade) - fade)  # accented objects resist a little
    out = colors.take(c.label, axis=0)
    out *= np.minimum(level * fade, 1.0)[:, None]
    # what stands out against the rest: pale wisps and a whiter outline
    white = gain * accent[lit] * fade[lit] * np.minimum(0.5 * smoke**2 + 0.35 * rim[lit], 1.0)
    out[lit] += (1.0 - out[lit]) * white[:, None]
    return out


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
    h = _hash(iu, iv, salt)  # one hash per cell, spread into three numbers
    h2, h3 = (h * 7.31) % 1.0, (h * 13.77) % 1.0
    du = u - iu - (0.25 + 0.5 * h)
    dv = v - iv - (0.25 + 0.5 * h2)
    present = h3 < 0.55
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


RISE, LIFE, SPREAD = 1.6, 2.6, 3.0  # seconds, seconds, how fast shells open
EVERY = 5.5  # one rocket per this many seconds; the rest of the time is dark


def _burst(c: Canvas, number: int, every: float = EVERY):
    """The fixed properties of the `number`-th rocket."""
    rng = np.random.default_rng(number + 1000)
    height = 2.0 * c.center[1]
    # aim at an object in the upper part, so that every burst has something to hit
    targets = np.flatnonzero(c.centers[1:, 1] <= 0.7 * height) + 1
    if len(targets) == 0:
        targets = np.arange(1, c.n + 1)
    at = c.centers[rng.choice(targets)] + rng.uniform(-0.03, 0.03, 2)
    hue = rng.random()
    second = hue + (rng.uniform(0.25, 0.5) if rng.random() < 0.4 else 0.0)
    return dict(
        # the jitter leaves each rocket done before the next one starts
        launch=number * every + rng.uniform(0.0, max(every - RISE - LIFE, 0.0)),
        x=float(at[0]), y=float(at[1]), bottom=height,
        radius=float(rng.uniform(0.24, 0.45)),
        colours=hsv(np.array([hue, second]), 0.95),
        rays=int(rng.integers(16, 30)),
        speed=rng.uniform(0.75, 1.0, 64).astype(np.float32),
        turn=float(rng.uniform(0, 6.283)),
    )




SKY = 720  # width in texels of the picture that holds rockets and sparks


def _sky(size: tuple[int, int], bursts: list, t: float) -> np.ndarray:
    """Rockets, sparks and flashes drawn as a small BGR picture over the scene
    (x/y units times `SKY`); far cheaper than testing every pixel per spark."""
    img = np.zeros((size[1], size[0], 3), np.uint8)

    def point(x, y):  # 4 fractional bits for smooth motion
        return int(round(x * SKY * 16)), int(round(y * SKY * 16))

    def line(p, q, colour, level, width):
        cv2.line(img, point(*p), point(*q),
                 tuple(float(v) * 255.0 * level for v in colour), width,
                 cv2.LINE_AA, 4)

    for b, since in bursts:
        if since < RISE:  # the climbing rocket and its tail
            def at(s):
                progress = max(s, 0.0) / RISE
                y = b["bottom"] + (b["y"] - b["bottom"]) * (1 - (1 - progress) ** 2)
                return b["x"] + 0.003 * np.sin(y * 150.0), y

            for i in range(7, -1, -1):
                line(at(since - 0.035 * (i + 1)), at(since - 0.035 * i),
                     (0.45, 0.8, 1.0), 1.0 - i / 8.5, 3)
            continue
        age = since - RISE
        fade = max(0.0, 1.0 - age / LIFE)
        white_hot = np.exp(-4.0 * age)
        tint = b["colours"][0] * (1 - white_hot) + white_hot
        strength = min(1.0, 1.6 * fade)
        for ring, (rays, reach) in enumerate(
                ((b["rays"], 1.0), (b["rays"] * 2 // 3, 0.55))):
            for ray in range(rays):
                angle = 6.2832 * (ray + 0.5 - 0.5 * ring) / rays - b["turn"]
                speed = reach * b["speed"][ray + 32 * ring]

                def at(a):
                    r = b["radius"] * speed * (1.0 - np.exp(-SPREAD * max(a, 0.0)))
                    return (b["x"] + r * np.cos(angle),
                            b["y"] + 0.022 * a * a + r * np.sin(angle))

                lag = 0.07 + 0.22 * fade
                for i in (2, 1, 0):  # tail first, so the head stays brightest
                    line(at(age - lag * (i + 1) / 3), at(age - lag * i / 3), tint,
                         strength * (1.0, 0.55, 0.25)[i], 3 - i)
        if age < 0.25:
            cv2.circle(img, point(b["x"], b["y"]), int(0.045 * SKY * 16),
                       (255.0 * (1 - age / 0.25),) * 3, -1, cv2.LINE_AA, 4)
    return cv2.add(img, cv2.GaussianBlur(img, (0, 0), 2.5))  # glow


_sky_lock = threading.Lock()
_sky_last: tuple = (None, None)


def _shared_sky(key: tuple, size: tuple[int, int], bursts: list, t: float) -> np.ndarray:
    """`_sky`, drawn once per frame although `draw` evaluates effects in parallel
    chunks (drawing the lines holds the interpreter lock)."""
    global _sky_last
    with _sky_lock:
        if _sky_last[0] != key:
            _sky_last = (key, _sky(size, bursts, t))
        return _sky_last[1]


def fireworks(c: Canvas, t: float, every: float = EVERY) -> np.ndarray:
    """In the dark, one rocket at a time climbs the shelves and bursts: sparks fly, and the shock wave sets
    each object it reaches alight in the burst's colour, leaving glitter on the
    outlines as it dies."""
    bursts = []
    first = int(np.floor((t - RISE - LIFE) / every)) - 1
    for number in range(first, int(np.floor(t / every)) + 1):
        b = _burst(c, number, every)
        if 0 <= t - b["launch"] <= RISE + LIFE:
            bursts.append((b, t - b["launch"]))

    # light on the objects: summed per segment, then looked up once per pixel
    light = np.zeros((c.n + 1, 3), np.float32)
    glitter = np.zeros(c.n + 1, np.float32)
    for b, since in bursts:
        age = since - RISE
        if age < 0:
            continue
        # objects ignite when the shock wave reaches their middle
        away = np.hypot(c.centers[:, 0] - b["x"], c.centers[:, 1] - b["y"])
        share = np.clip(away / b["radius"], 0.0, 0.999)
        lit_for = age + np.log1p(-share) / SPREAD  # time since the wave arrived
        reached = (away < b["radius"]) & (lit_for > 0)
        flare = np.where(
            reached, np.exp(-2.4 * np.maximum(lit_for, 0)) * (1.0 - 0.45 * share), 0.0
        ).astype(np.float32)
        light += b["colours"][c.swatch % 2] * flare[:, None]
        glitter = np.maximum(glitter, reached * max(0.0, 1.0 - age / LIFE) ** 2)

    lab = c.label
    rim = np.exp(-c.edge / 2.5)
    out = light.take(lab, axis=0)
    out *= (0.55 + 0.45 * rim)[:, None]
    for channel, level in enumerate((0.03, 0.011, 0.006)):  # barely there outlines
        out[:, channel] += level * rim
    # glitter left behind on the outlines
    edge = np.flatnonzero((c.edge < 4.0) & (glitter[lab] > 0))
    grain = _hash(np.floor(c.x[edge] * 260.0), np.floor(c.y[edge] * 260.0),
                  float(np.floor(t * 14.0) % 97))
    out[edge] += (0.9 * (grain > 0.965) * glitter[lab[edge]])[:, None].astype(np.float32)

    size = (int(2 * c.center[0] * SKY) + 2, int(2 * c.center[1] * SKY) + 2)
    sky = _shared_sky((id(c.centers), t, every), size, bursts, t)
    column = np.clip((c.x * SKY).astype(np.int32), 0, size[0] - 1)
    row = np.clip((c.y * SKY).astype(np.int32), 0, size[1] - 1)
    out += sky.reshape(-1, 3).take(row * size[0] + column, axis=0) * np.float32(1 / 255)
    return np.minimum(out, 1.0, out=out)


EFFECTS: dict[str, Callable[[Canvas, float], np.ndarray]] = {
    "fireworks": fireworks,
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
    c: Canvas, t: float, names: tuple[str, ...], hold: float, fade: float,
    signals: Signals | None = None,
) -> np.ndarray:
    """Cycle through the named effects with a crossfade."""
    i, into = divmod(t, hold)
    out = _call(names[int(i) % len(names)], c, t, signals)
    left = hold - into
    if left < fade:
        mix = 1.0 - left / fade
        out = out * (1 - mix) + _call(names[(int(i) + 1) % len(names)], c, t, signals) * mix
    return out


def party(c: Canvas, t: float, hold: float = 20.0, fade: float = 2.0) -> np.ndarray:
    """Cycle through the favourite animations."""
    return _cycle(c, t, PARTY, hold, fade)


EFFECTS["party"] = party


# Music ---------------------------------------------------------------------
#
# Effects that take a `signals` argument (see audio.py) react to music; with
# none given they see silence. Anything needing history lives in the analyzer.


@functools.cache
def uses_signals(name: str) -> bool:
    """Whether the named effect listens to music."""
    return "signals" in _inspect.signature(EFFECTS[name]).parameters


def _call(name: str, c: Canvas, t: float, signals: Signals | None) -> np.ndarray:
    if uses_signals(name):
        return EFFECTS[name](c, t, signals=signals or Signals.silent())
    return EFFECTS[name](c, t)


@dataclass
class Bars:
    """The scene as a row of level meters. Segments that are stacked on each
    other with similar widths (a pile of books) form one bar; anything else
    is a bar of its own."""

    position: np.ndarray  # (n+1,) 0 left .. 1 right, of the bar a segment is in
    bottom: np.ndarray  # (n+1,) lowest y of its bar (y points down)
    height: np.ndarray  # (n+1,) height of its bar
    stacked: np.ndarray  # (n+1,) bool: bar made of several segments, lit one by one
    low: np.ndarray  # (n+1,) where in the bar the segment starts, 0..1
    span: np.ndarray  # (n+1,) how much of the bar it covers
    weight: np.ndarray  # (n+1,) 1 for book-sized things, less for doors and panels


def find_bars(box: np.ndarray, min_stack: int = 3) -> Bars:
    x0, y0, x1, y1 = box.T
    n = len(x0)
    w, h = x1 - x0, y1 - y0
    real = w > 0
    narrow = np.minimum(w[:, None], w[None, :])
    similar = narrow > 0.5 * np.maximum(w[:, None], w[None, :])
    overlap = np.minimum(x1[:, None], x1[None, :]) - np.maximum(x0[:, None], x0[None, :])
    gap = np.maximum(y0[:, None], y0[None, :]) - np.minimum(y1[:, None], y1[None, :])
    reach = np.maximum(0.5 * np.minimum(h[:, None], h[None, :]), 0.012)
    joined = similar & (overlap > 0.6 * narrow) & (gap < reach) & real[:, None] & real[None, :]

    parent = np.arange(n)

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in np.argwhere(np.triu(joined, 1)):
        parent[root(i)] = root(j)
    group = np.array([root(i) for i in range(n)])

    bottom, top = np.zeros(n), np.zeros(n)
    count, centre = np.zeros(n, int), np.zeros(n)
    for g in np.unique(group[real]):
        members = (group == g) & real
        bottom[members], top[members] = y1[members].max(), y0[members].min()
        count[members] = members.sum()
        centre[members] = (x0[members].min() + x1[members].max()) / 2
    height = np.maximum(bottom - top, 1e-6)
    left, right = (x0[real].min(), x1[real].max()) if real.any() else (0.0, 1.0)
    return Bars(
        position=np.clip((centre - left) / max(right - left, 1e-6), 0, 1).astype(np.float32),
        bottom=bottom.astype(np.float32), height=height.astype(np.float32),
        stacked=count >= min_stack,
        low=np.clip((bottom - y1) / height, 0, 1).astype(np.float32),
        span=np.clip(h / height, 0, 1).astype(np.float32),
        weight=np.clip(1.2 - 6.0 * w, 0.35, 1.0).astype(np.float32),
    )


_bars: tuple[np.ndarray, Bars] | None = None
_bars_lock = threading.Lock()


# Music effects only light small things (books, trinkets); a cupboard or a wall
# would swallow the show. Sizes are in x/y units (the content is 1 wide).
MAX_AREA = 0.012  # of a segment's bounding box
MAX_SIDE = 0.3


def small_ones(c: Canvas) -> np.ndarray:
    """(n+1,) bool: segments small enough for the music effects to light."""
    w, h = c.extent[:, 0], c.extent[:, 1]
    small = (w * h < MAX_AREA) & (np.maximum(w, h) < MAX_SIDE)
    small[0] = False
    return small


def _bars_of(c: Canvas) -> Bars:
    """`find_bars` for this canvas, computed once (canvas chunks share `box`)."""
    global _bars
    with _bars_lock:
        if _bars is None or _bars[0] is not c.box:
            box = np.where(small_ones(c)[:, None], c.box, 0.0)  # big ones: no bar
            _bars = (c.box, find_bars(box))
        return _bars[1]


def equalizer(c: Canvas, t: float, signals: Signals) -> np.ndarray:
    """Level meters: the spectrum runs left to right over the scene (bass on the
    left), every pile of books is a bar that fills book by book from the bottom,
    single objects fill from their own bottom. Peaks hang as white caps."""
    s, bars = signals, _bars_of(c)
    at = np.linspace(0.0, 1.0, BANDS)
    level = np.interp(bars.position, at, s.bands)
    peak = np.interp(bars.position, at, s.peaks)
    hue = (0.78 * bars.position + 0.02 * t) % 1.0
    colors = hsv(hue)

    lab = c.label
    stacked = bars.stacked[lab]
    pos = np.where(stacked, bars.low[lab], (bars.bottom[lab] - c.y) / bars.height[lab])
    soft = np.where(stacked, np.maximum(0.8 * bars.span[lab], 0.05), 0.05)
    lit = np.clip((level[lab] - pos) / soft, 0.0, 1.0)
    cap = np.clip(1.0 - np.abs(pos + 0.5 * soft - peak[lab]) / (0.7 * soft), 0.0, 1.0)
    cap *= peak[lab] > level[lab] + 0.02

    base = 0.05 + 0.15 * s.bass  # the bars never go fully dark; the bass thumps
    shape = (0.6 + 0.4 * _glow(c, 6.0)) * bars.weight[lab]  # big panels stay calmer
    out = colors[lab] * (base + (1.0 - base) * lit * shape)[:, None]
    out += (1.0 - out) * (0.85 * cap)[:, None]
    out *= small_ones(c)[lab][:, None]
    return np.minimum(out, 1.0)


def pulse(c: Canvas, t: float, signals: Signals) -> np.ndarray:
    """Locked to the beat, not the volume: on every beat a ring of light leaves
    an object and sweeps the scene, in the colour of the harmony of the music.
    Every fourth beat sends a bigger, whiter one."""
    s = signals
    colour_of = _random(c, 8)[c.label] * 0.12
    out = np.zeros((len(c.label), 3), np.float32)
    for back in range(3):  # this beat's ring and the two before it, still fading
        number = s.beat_count - back
        age = s.phase + back
        big = number % 4 == 0
        ox, oy = c.centers[np.random.default_rng(number + 5000).integers(1, c.n + 1)]
        d = np.hypot(c.x - ox, c.y - oy)
        radius = age * (0.7 if big else 0.45)
        fade = (1.0 - age / 3.0) ** 2
        ring = np.exp(-(((d - radius) / (0.05 if big else 0.035)) ** 2))
        wash = (d < radius) * 0.4  # what the ring has passed is still lit
        hue = s.tonal_hue + 0.1 * back + colour_of
        sat = 0.55 if big else 0.9
        out += hsv(hue, sat) * (fade * (1.3 * ring + wash))[:, None]
    out *= (0.55 + 0.45 * _glow(c, 8.0))[:, None]
    out += hsv(s.tonal_hue + colour_of, 0.8) * (0.06 * _glow(c))[:, None]  # idle glow
    return np.minimum(out, 1.0)


def melody(c: Canvas, t: float, signals: Signals) -> np.ndarray:
    """A note field: the pitch classes sounding right now light objects in their
    own column (C on the left to B on the right), at the height of the melody,
    so a tune climbs and falls over the shelves. Related notes share colours."""
    s = signals
    width = 2.0 * c.center[0]
    columns = (np.arange(12) + 0.5) / 12.0 * width
    near = np.exp(-(((c.centers[:, 0:1] - columns[None, :]) / (0.7 * width / 12)) ** 2))
    note_hue = ((np.arange(12) * 7) % 12) / 12.0
    seg = (near * (s.chroma**2)[None, :]) @ hsv(note_hue)  # (n+1, 3)
    seg = np.minimum(seg * 2.5, 1.0) * small_ones(c)[:, None]
    target = 2.0 * c.center[1] * (1.0 - s.pitch_height)
    band = np.exp(-(((c.y - target) / 0.16) ** 2))
    seg_band = np.exp(-(((c.centers[:, 1] - target) / 0.14) ** 2))
    shape = 0.2 + 0.8 * (0.6 * seg_band[c.label] + 0.4 * band)
    out = seg[c.label] * (shape * (0.4 + 0.6 * _glow(c, 8.0)))[:, None]
    idle = 0.03 * hsv(s.tonal_hue) * _glow(c)[:, None] * small_ones(c)[c.label][:, None]
    return np.minimum(out + idle, 1.0)


EFFECTS.update({"equalizer": equalizer, "pulse": pulse, "melody": melody})


_WORKERS = min(4, os.cpu_count() or 1)  # more only adds contention on a 4 core Deck
_POOL = ThreadPoolExecutor(_WORKERS)


def _chunks(c: Canvas, count: int) -> list[Canvas]:
    """The canvas split into pixel ranges that can be drawn independently."""
    cuts = np.linspace(0, len(c.index), count + 1).astype(int)
    return [
        replace(c, index=c.index[s], label=c.label[s], x=c.x[s], y=c.y[s],
                edge=c.edge[s], rise=c.rise[s])
        for s in map(slice, cuts[:-1], cuts[1:])
    ]


# Effects are smooth, so they are evaluated on every SCALE-th pixel in both
# directions and enlarged again (about SCALE**2 times less work, which is what
# keeps busy effects at frame rate on a handheld). Outlines stay crisp because
# the enlarged image is masked with the full resolution segments.
SCALE = 4

_low: tuple | None = None
_low_lock = threading.Lock()


def _reduced(c: Canvas, k: int):
    """The canvas sampled every `k` pixels, the full size segment mask (0/255)
    and which samples of the small image are inside a segment."""
    global _low
    with _low_lock:
        if _low is not None and _low[0] is c:
            return _low[1:]
        h, w = c.shape
        full = lambda a, dtype: np.zeros(h * w, dtype)
        planes = []
        for values, dtype in ((c.label, np.int32), (c.x, np.float32), (c.y, np.float32),
                              (c.edge, np.float32), (c.rise, np.float32)):
            plane = full(values, dtype)
            plane[c.index] = values
            planes.append(plane.reshape(h, w)[k // 2 :: k, k // 2 :: k])
        label, x, y, edge, rise = planes
        index = np.flatnonzero(label)
        small = replace(c, shape=label.shape, index=index, label=label.ravel()[index],
                        x=x.ravel()[index], y=y.ravel()[index],
                        edge=edge.ravel()[index], rise=rise.ravel()[index])
        mask = np.zeros(h * w, np.uint8)
        mask[c.index] = 255
        covered = ((label > 0) * 255).astype(np.uint8)
        _low = (c, small, mask.reshape(h, w), covered)
        return _low[1:]


def _enlarge(small: np.ndarray, shape: tuple[int, int], mask: np.ndarray,
             covered: np.ndarray) -> np.ndarray:
    """Scale `small` up to `shape`, letting colours spill one sample into the
    gaps beside the segments so outlines do not shrink, then mask."""
    spill = cv2.dilate(small, None)
    cv2.copyTo(small, covered, spill)
    small = spill
    big = cv2.resize(small, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.bitwise_and(big, big, mask=mask)


def draw(c: Canvas, effect: str, t: float = 0.0, brightness: float = 1.0,
         signals: Signals | None = None, scale: int | None = None) -> np.ndarray:
    """A uint8 BGR image of the canvas' size; black outside the segments.
    `signals` is the music, for effects that listen (see `uses_signals`).
    `scale` > 1 draws on a coarser grid and enlarges (default SCALE)."""
    k = SCALE if scale is None else scale
    source, mask, covered = _reduced(c, k) if k > 1 else (c, None, None)
    out = np.zeros((source.shape[0] * source.shape[1], 3), np.uint8)

    def work(part: Canvas) -> None:
        colors = _call(effect, part, t, signals) * (255.0 * brightness)
        out[part.index] = np.clip(colors, 0, 255).astype(np.uint8)

    list(_POOL.map(work, _chunks(source, _WORKERS)))
    out = out.reshape(*source.shape, 3)
    if mask is None:
        return out
    return _enlarge(out, c.shape, mask, covered)
