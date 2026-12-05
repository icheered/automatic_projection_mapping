"""Scan with a camera that lives in a browser (see web/camera.html)."""

from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np

from . import graycode
from .mapping import Mapping
from .scan import build_mapping

# Pause between starting a latency probe and switching the projector to white.
PROBE_LEAD = 0.5


class RemoteCamera:
    """`grab()` for `run_scan`, backed by `Hub.request`.

    The camera waits `delay` seconds after a request before using frames. The
    delay is measured with `probe`, so it covers projector, camera pipeline and
    browser latency; the network delay of the request cancels out.
    """

    def __init__(self, request: Callable, average: int = 2):
        self.request = request
        self.average = average
        self.delay = 0.8

    def probe(self, show: Callable, size: tuple[int, int], settle: float = 1.5) -> float:
        w, h = size
        black = np.zeros((h, w), np.uint8)
        show(black)
        time.sleep(settle)
        # The camera samples brightness; we flip to white while it does.
        reply = self.request(
            {"type": "probe", "duration": 3000},
            timeout=20.0,
            during=(PROBE_LEAD, lambda: show(black + 255)),
        )
        latency = latency_from_samples(reply["samples"], reply.get("shown_ms"))
        self.delay = max(latency, 0.1) * 1.3 + 0.1
        return latency

    def grab(self) -> np.ndarray:
        data = self.request(
            {"type": "capture", "delay": round(self.delay * 1000),
             "average": self.average},
            timeout=30.0,
        )
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("camera sent an unreadable image")
        return img


def latency_from_samples(samples: list, shown_ms: float | None = None) -> float:
    """Seconds between switching to white (`shown_ms` after the probe began,
    default `PROBE_LEAD`) and the brightness having risen 90% of the way.

    Each sample is [ms, brightness], brightness being a number or a list of
    cell values of a thumbnail; only the cells that respond are used.
    """
    shown = PROBE_LEAD * 1000 if shown_ms is None else shown_ms
    t = np.array([s[0] for s in samples], np.float64)
    v = np.array([np.ravel(s[1]) for s in samples], np.float64)
    before = t < shown
    lo = np.median(v[before] if before.any() else v[:1], axis=0)
    hi = np.median(v[-max(len(v) // 5, 1):], axis=0)
    rise = hi - lo
    if rise.max() < 0.7:
        raise RuntimeError(
            "the camera barely sees the projector change; check the aim, "
            "darken the room, and keep the camera page in front"
        )
    cells = rise >= 0.4 * rise.max()
    signal = v[:, cells].mean(axis=1)
    target = lo[cells].mean() + 0.9 * rise[cells].mean()
    reached = t[(signal >= target) & (t >= shown)]
    if len(reached) == 0:
        raise RuntimeError("the camera picture did not settle; try again")
    return float(reached[0] - shown) / 1000.0


def clipped_fraction(img: np.ndarray) -> float:
    return float((img.max(axis=2) >= 250).mean())


def settle_exposure(
    camera: RemoteCamera, max_clipped: float = 0.01
) -> tuple[bool, list[str]]:
    """Call with the projector white and the camera on automatic. Locks what
    the browser lets us lock, then makes the picture as bright as possible
    without much saturating (the projector's signal is usually the weak side).
    Returns (still locked, notes for the user)."""
    before = camera.grab()
    locked = camera.request({"type": "lock"}, timeout=20.0).get("locked", [])
    notes = [f"locked: {', '.join(locked) if locked else 'nothing (not supported)'}"]

    def expose(factor: float) -> bool:
        reply = camera.request({"type": "expose", "factor": factor}, timeout=20.0)
        return bool(reply.get("changed"))

    img = camera.grab()
    darkened = False
    for _ in range(12):
        if clipped_fraction(img) <= max_clipped:
            break
        if not expose(0.7):
            break
        darkened = True
        img = camera.grab()
    if not darkened and "exposure" in locked:
        for _ in range(8):
            if not expose(1.4):
                break
            brighter = camera.grab()
            if clipped_fraction(brighter) > max_clipped:
                expose(1 / 1.4)
                img = camera.grab()
                break
            img = brighter
    # compare highlights: automatic exposure inflates the mean of a mostly dark
    # scene by blowing out the lit part
    if locked and np.percentile(img, 99) < 0.4 * np.percentile(before, 99):
        camera.request({"type": "unlock"}, timeout=20.0)
        return False, notes + [
            "locking made the picture much darker; left on automatic"]
    if clipped_fraction(img) > max_clipped:
        notes.append(f"{clipped_fraction(img):.1%} of the picture is saturated")
    return bool(locked), notes


def usable_pixels(
    camera: RemoteCamera, show: Callable, pattern: np.ndarray, settle: float
) -> int:
    """How many pixels clearly tell a pattern from its inverse: what decoding
    needs from the current camera settings."""
    frames = []
    for img in (pattern, 255 - pattern):
        show(img)
        time.sleep(settle)
        frames.append(cv2.cvtColor(camera.grab(), cv2.COLOR_BGR2GRAY).astype(np.int16))
    return int((np.abs(frames[0] - frames[1]) >= 8).sum())


def choose_exposure(
    camera: RemoteCamera,
    show: Callable,
    white: np.ndarray,
    stripes: np.ndarray,
    settle: float = 2.0,
) -> tuple[bool, list[str]]:
    """Lock the camera, unless this device sees less that way (some cameras use
    gain in automatic mode that manual mode loses). Returns (locked, notes)."""
    show(white)
    time.sleep(settle)
    locked, notes = settle_exposure(camera)
    if not locked:
        return False, notes
    manual = usable_pixels(camera, show, stripes, 0.0)
    camera.request({"type": "unlock"}, timeout=20.0)
    automatic = usable_pixels(camera, show, stripes, settle)
    if manual >= 0.9 * automatic:
        show(white)
        time.sleep(settle)
        return settle_exposure(camera)
    return False, [notes[0].replace("locked:", "lockable:")] + [
        f"kept automatic exposure ({automatic} usable pixels, {manual} when locked)"
    ]


def framing(
    camera: RemoteCamera, show: Callable, proj_size: tuple[int, int],
    settle: float = 1.5,
) -> dict:
    """Where the projection lands in the camera picture, to compare cameras and
    positions: pixel size of its bounding box, share of the picture, and the
    picture edges it touches (probably cut off there)."""
    w, h = proj_size
    patterns = graycode.generate(w, h)
    lit = None
    # a column and a row pattern with their inverses: their union covers the
    # projection, and automatic exposure stays steady between the two of a pair
    for first in (2 + 2 * 3, 2 + 2 * graycode.num_bits(w) + 2 * 3):
        frames = []
        for pattern in patterns[first : first + 2]:
            show(pattern)
            time.sleep(settle)
            frames.append(cv2.cvtColor(camera.grab(), cv2.COLOR_BGR2GRAY).astype(np.int16))
        seen = np.abs(frames[0] - frames[1]) >= 8
        lit = seen if lit is None else lit | seen
    mask = cv2.morphologyEx(lit.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    # ignore specks such as reflections and noise
    keep = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= mask.size / 2000]
    height, width = mask.shape
    if not keep:
        return {"width": 0, "height": 0, "share": 0.0, "cut": [], "picture": (width, height)}
    ys, xs = np.nonzero(np.isin(labels, keep))
    edges = {"left": xs.min() <= 2, "right": xs.max() >= width - 3,
             "top": ys.min() <= 2, "bottom": ys.max() >= height - 3}
    return {
        "width": int(xs.max() - xs.min() + 1),
        "height": int(ys.max() - ys.min() + 1),
        "share": len(ys) / mask.size,
        "cut": [name for name, touches in edges.items() if touches],
        "picture": (width, height),
    }


def describe_framing(f: dict) -> str:
    if not f["width"]:
        return "the camera does not see the projection"
    text = (f"projection spans {f['width']}x{f['height']} of "
            f"{f['picture'][0]}x{f['picture'][1]} camera pixels "
            f"({f['share']:.0%} of the picture lit)")
    if f["cut"]:
        return text + f"; CUT OFF at the {', '.join(f['cut'])}"
    return text + "; fits in the picture"


def movement(first: np.ndarray, last: np.ndarray) -> float:
    """Image shift in pixels between two white frames of a still camera."""
    a, b = (cv2.cvtColor(i, cv2.COLOR_BGR2GRAY).astype(np.float32) for i in (first, last))
    (dx, dy), _ = cv2.phaseCorrelate(a, b)
    return float(np.hypot(dx, dy))


def scan(
    camera: RemoteCamera,
    show: Callable[[np.ndarray], None],
    proj_size: tuple[int, int],
    report: Callable[[str], None] = print,
    min_contrast: float = 5.0,
    lenient_bits: int = 4,
) -> tuple[Mapping, list[np.ndarray], list[str]]:
    """Full remote scan. Returns the mapping, gray captures (for re-decoding)
    and notes about its quality."""
    w, h = proj_size
    white = np.full((h, w), 255, np.uint8)
    report("measuring delay")
    camera.request({"type": "unlock"}, timeout=20.0)  # forget earlier locks
    show(white)
    time.sleep(1.5)
    latency = camera.probe(show, proj_size)
    notes = [f"delay {latency:.2f} s"]
    report("adjusting camera")
    patterns = graycode.generate(w, h)
    stripes = patterns[2 + 2 * 3]  # a column pattern with medium wide stripes
    locked, exposure_notes = choose_exposure(
        camera, show, white, stripes, settle=camera.delay + 1.5)
    notes += exposure_notes
    captures: list[np.ndarray] = []
    reference = None
    for i, pattern in enumerate(patterns):
        show(pattern)
        if i == 2 and not locked:
            time.sleep(1.5)  # automatic exposure recovers from the black frame
        frame = camera.grab()
        if reference is None:
            reference = frame
        # keep gray only: dozens of colour frames add up at high resolutions
        captures.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if captures[-1].shape != captures[0].shape:
            raise RuntimeError("camera image size changed (rotated?) during the scan")
        report(f"pattern {i + 1}/{len(patterns)}")
    show(white)
    last = camera.grab()
    shift = movement(reference, last) if last.shape == reference.shape else np.inf
    if shift > 1.5:
        notes.append(f"WARNING: the camera moved about {shift:.0f} px; scan again")

    report("decoding")
    mapping = build_mapping(captures, proj_size, min_contrast, lenient_bits)
    mapping.reference = reference
    return mapping, captures, notes
