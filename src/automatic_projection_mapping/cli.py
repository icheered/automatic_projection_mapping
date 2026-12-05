"""Command line: `apm scan | render | show`."""

from __future__ import annotations

import argparse

import cv2

from .mapping import Mapping
from .render import render


def _pair(s: str) -> tuple[int, int]:
    a, b = s.lower().split("x") if "x" in s.lower() else s.split(",")
    return int(a), int(b)


def cmd_scan(a) -> None:
    from .scan import OpenCVCamera, OpenCVProjector, run_scan

    proj = OpenCVProjector(a.proj_size, a.proj_offset)
    cam = OpenCVCamera(a.camera, a.cam_size, a.exposure, a.settle)
    try:
        # Warm up: show white so the camera's auto-gain settles before locking.
        import numpy as np

        proj.show(np.full((a.proj_size[1], a.proj_size[0]), 255, np.uint8))
        cam.grab()
        m = run_scan(
            proj.show,
            cam.grab,
            a.proj_size,
            a.min_contrast,
            progress=lambda i, n: print(f"\rpattern {i}/{n}", end="", flush=True),
        )
    finally:
        proj.close()
        cam.close()
    m.save(a.out)
    print(f"\nsaved {a.out}: {m.valid.mean():.1%} of camera pixels mapped")
    cv2.imwrite(a.out.rsplit(".", 1)[0] + "_reference.png", m.reference)


def cmd_render(a) -> None:
    m = Mapping.load(a.mapping)
    overlay = cv2.imread(a.overlay, cv2.IMREAD_COLOR)
    if overlay is None:
        raise SystemExit(f"cannot read {a.overlay}")
    out = render(overlay, m.invert())
    cv2.imwrite(a.out, out)
    print(f"saved {a.out} ({out.shape[1]}x{out.shape[0]})")


def cmd_show(a) -> None:
    from .scan import OpenCVProjector

    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    proj = OpenCVProjector((img.shape[1], img.shape[0]), a.proj_offset)
    proj.show(img)
    cv2.waitKey(0)
    proj.close()


def main() -> None:
    p = argparse.ArgumentParser(prog="apm")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("scan", help="Gray code scan -> mapping.npz")
    s.add_argument("--out", default="mapping.npz")
    s.add_argument("--proj-size", type=_pair, default=(1920, 1080), metavar="WxH")
    s.add_argument("--proj-offset", type=_pair, default=(1920, 0), metavar="X,Y",
                   help="desktop position of the projector monitor")
    s.add_argument("--camera", type=int, default=0)
    s.add_argument("--cam-size", type=_pair, default=None, metavar="WxH")
    s.add_argument("--exposure", type=float, default=None)
    s.add_argument("--settle", type=float, default=0.15)
    s.add_argument("--min-contrast", type=float, default=12.0)
    s.set_defaults(fn=cmd_scan)

    r = sub.add_parser("render", help="camera-space overlay -> projector image")
    r.add_argument("mapping")
    r.add_argument("overlay")
    r.add_argument("--out", default="projector.png")
    r.set_defaults(fn=cmd_render)

    w = sub.add_parser("show", help="fullscreen an image on the projector")
    w.add_argument("image")
    w.add_argument("--proj-offset", type=_pair, default=(1920, 0), metavar="X,Y")
    w.set_defaults(fn=cmd_show)

    a = p.parse_args()
    a.fn(a)
