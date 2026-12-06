"""Command line: `apm scan | decode | render | show | segment | compose | play | serve | link | service`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import audio, effects, lasers, segment
from .debug import write_debug
from .mapping import Mapping
from .render import render


def _pair(s: str) -> tuple[int, int]:
    a, b = s.lower().split("x") if "x" in s.lower() else s.split(",")
    return int(a), int(b)


def cmd_scan(a) -> None:
    from .scan import OpenCVCamera, SDLProjector, run_scan

    cam = OpenCVCamera(a.camera, a.cam_size, a.exposure, a.settle)
    captures = []
    try:
        proj = SDLProjector(a.proj_size, a.display)
        try:
            white = np.full((a.proj_size[1], a.proj_size[0]), 255, np.uint8)
            proj.hold(white, 1.5)
            if a.exposure is None:
                print("calibrating exposure...", flush=True)
                print(f"exposure {cam.calibrate_exposure()}")

            def grab():
                captures.append(cam.grab())
                return captures[-1]

            m = run_scan(
                proj.show,
                grab,
                a.proj_size,
                a.min_contrast,
                lenient_bits=a.lenient_bits,
                progress=lambda i, n: print(f"\rpattern {i}/{n}", end="", flush=True),
            )
            print()
        finally:
            proj.close()
    finally:
        cam.close()
    if a.save_captures:
        np.savez(a.save_captures, captures=np.stack(captures), proj_size=a.proj_size)
        print(f"saved {a.save_captures}")
    _save(m, captures, a)


def cmd_decode(a) -> None:
    from .scan import build_mapping

    with np.load(a.captures) as f:
        captures = list(f["captures"])
        proj_size = tuple(int(v) for v in f["proj_size"])
        reference = f["reference"] if "reference" in f else None
    m = build_mapping(captures, proj_size, a.min_contrast, a.lenient_bits)
    if reference is not None:  # remote scans store gray captures + colour photo
        m.reference = reference
    _save(m, captures, a)


def _save(m: Mapping, captures: list, a) -> None:
    m.save(a.out)
    print(f"saved {a.out}: {m.valid.mean():.1%} of camera pixels mapped")
    cv2.imwrite(str(Path(a.out).with_suffix("")) + "_reference.png", m.reference)
    if a.debug:
        write_debug(m, a.debug, captures)
        print(f"debug images in {a.debug}/")


def cmd_render(a) -> None:
    m = Mapping.load(a.mapping)
    overlay = cv2.imread(a.overlay, cv2.IMREAD_COLOR)
    if overlay is None:
        raise SystemExit(f"cannot read {a.overlay}")
    out = render(overlay, m.invert())
    cv2.imwrite(a.out, out)
    print(f"saved {a.out} ({out.shape[1]}x{out.shape[0]})")


def cmd_show(a) -> None:
    from .scan import SDLProjector

    img = cv2.imread(a.image, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {a.image}")
    proj = SDLProjector((img.shape[1], img.shape[0]), a.display)
    try:
        proj.hold(img, a.seconds)
    finally:
        proj.close()


def _write(path: str, img) -> None:
    if not cv2.imwrite(path, img):
        raise SystemExit(f"cannot write {path}")


def cmd_segment(a) -> None:
    m = Mapping.load(a.mapping)
    tty = sys.stdout.isatty()

    def progress(done: int, total: int) -> None:
        if tty:  # a live bar
            n = 30 * done // total
            print(f"\rsegmenting [{'#' * n}{'.' * (30 - n)}] {100 * done // total}%",
                  end="\n" if done == total else "", flush=True)
        else:  # parsed by `serve` to show progress in the browser
            print(f"progress {done}/{total}", flush=True)

    labels = segment.segment(
        m, a.model, iou_threshold=a.iou, stability_threshold=a.stability,
        crop_layers=a.layers, min_area=a.min_area, points_per_crop=a.points,
        grid=a.tiles, progress=progress)
    segment.save_labels(a.out, labels)
    preview = str(Path(a.out).with_suffix("")) + "_preview.png"
    image = segment.preview(m, labels)
    _write(preview, image)
    rotated = str(Path(a.out).with_suffix("")) + "_preview_rotated.png"
    _write(rotated, cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE))
    print(f"saved {a.out}: {labels.max()} segments (see {preview}, {rotated})")


def cmd_compose(a) -> None:
    down = effects.UPRIGHT
    if a.mapping:
        down = effects.camera_down(Mapping.load(a.mapping).invert())
    canvas = effects.camera_canvas(segment.load_labels(a.segments), down)
    _write(a.out, effects.draw(canvas, a.effect, a.time, a.brightness))
    print(f"saved {a.out} (camera space; project with `apm render` + `apm show`)")


def cmd_play(a) -> None:
    from .scan import SDLProjector

    m = Mapping.load(a.mapping)
    canvas = effects.projector_canvas(segment.load_labels(a.segments), m.invert())
    proj = SDLProjector(m.proj_size, a.display)
    listener = None
    if effects.uses_signals(a.effect):
        listener = audio.Listener(a.audio_source)
        if not listener.start():
            print(listener.error)
    frames = 0
    start = time.monotonic()
    try:
        while True:
            t = time.monotonic() - start
            if a.seconds is not None and t >= a.seconds:
                break
            signals = listener.signals if listener else None
            proj.show(effects.draw(canvas, a.effect, t * a.speed, a.brightness, signals))
            frames += 1
            time.sleep(max(0.0, frames / a.fps - (time.monotonic() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = time.monotonic() - start
        proj.close()
        if listener:
            listener.stop()
    print(f"{frames} frames, {frames / max(elapsed, 1e-6):.1f} fps")


def cmd_preview(a) -> None:
    from .preview import Preview
    from .stage import latest_scan

    folder = Path(a.scan) if a.scan else latest_scan(Path(a.dir).resolve())
    if folder is None or not (folder / "segments.npz").exists():
        raise SystemExit("no segmented scan found; pass a scan folder")
    Preview(folder, a.effect, a.brightness, a.speed, a.fps, a.audio_source,
            not a.no_reload, a.rotate).run()


def cmd_serve(a) -> None:
    import os
    import signal

    from . import server
    from .scan import SDLProjector
    from .stage import Stage

    os.environ["SDL_NO_SIGNAL_HANDLERS"] = "1"  # SIGTERM must stop the server

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    ip = a.host_ip or server.lan_ip()
    for _ in range(30):  # as a service we may start before the network
        if a.host_ip or ip != "127.0.0.1":
            break
        time.sleep(2)
        ip = server.lan_ip()
    token = server.load_token()
    camera_token = server.load_token(name="camera-token")
    base = f"https://{ip}:{a.port}"
    hub = server.Hub()
    if a.preview:
        from .preview import PreviewWindow

        def open_window():
            return PreviewWindow(lambda: stage.folder, a.rotate)
    else:
        def open_window():
            return SDLProjector(a.proj_size, a.display)
    stage = Stage(open_window, a.proj_size, hub,
                  Path(a.dir).resolve(), base, not a.no_segment,
                  audio_source=a.audio_source)
    stop = server.start(
        server.make_app(hub, token, camera_token, base, stage.preview_file),
        hub, a.port, server.ssl_context(ip))
    print(f"camera:  {ip}:{a.port}")
    print(f"control: https://localhost:{a.port}/?t={token}")
    print("(self-signed certificate: accept the browser warning once)", flush=True)
    try:
        if a.open or a.preview:
            stage.open_display()
        if a.effect or a.preview:
            stage.effect = a.effect or stage.effect
            stage.play()
        stage.run()
    finally:
        stop()


def cmd_laser(a) -> None:
    from .scan import SDLProjector

    proj = SDLProjector(a.proj_size, a.display)
    frames, start = 0, time.monotonic()
    try:
        while True:
            t = time.monotonic() - start
            if a.seconds is not None and t >= a.seconds:
                break
            proj.show(lasers.render(a.preset, a.proj_size, t * a.speed, a.brightness, a.beam,
                                     **{k: getattr(a, k) for k in lasers.LOOK}))
            frames += 1
            time.sleep(max(0.0, frames / a.fps - (time.monotonic() - start)))
    except KeyboardInterrupt:
        pass
    finally:
        proj.close()


def cmd_listen(a) -> None:
    """Print what the analysis hears; for checking the audio source."""
    listener = audio.Listener(a.audio_source)
    if not listener.start():
        raise SystemExit(listener.error)
    print(f"listening to {listener.source} (Ctrl-C to stop)")
    try:
        while listener.running:
            s = listener.signals
            bars = "".join(" ▁▂▃▄▅▆▇█"[int(v * 8.99)] for v in s.bands)
            tempo = f"{s.bpm:5.1f} bpm ({s.tempo_confidence:.1f})" if s.bpm else "  no tempo   "
            beat = "●" if s.beat > 0.5 else "○"
            # the strongest pitch class, if the harmony is clear
            names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
            pitch = names[int(s.chroma.argmax())] if s.tonal_clarity > 0.2 else " "
            print(f"\r{bars} {beat} {tempo} {pitch:2} high {s.pitch_height:.1f} "
                  f"trend {s.trend:+.1f} ", end="", flush=True)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        print()
    if listener.error:
        print(listener.error)


def cmd_link(a) -> None:
    from . import server

    token = server.load_token()
    print(f"this machine:  https://localhost:{a.port}/?t={token}")
    print(f"other devices: https://{server.lan_ip()}:{a.port}/?t={token}")


def cmd_service(a) -> None:
    from . import service

    service.run(a.action, Path(a.dir).resolve())


def _effect_args(p: argparse.ArgumentParser, default: str) -> None:
    p.add_argument("--effect", choices=sorted(effects.EFFECTS), default=default)
    p.add_argument("--brightness", type=float, default=1.0)


def _decode_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", default="mapping.npz")
    p.add_argument("--min-contrast", type=float, default=5.0)
    p.add_argument("--lenient-bits", type=int, default=4,
                   help="finest bits per axis exempt from the contrast check")
    p.add_argument("--debug", metavar="DIR", help="write debug images here")


def main() -> None:
    p = argparse.ArgumentParser(prog="apm")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("scan", help="Gray code scan -> mapping.npz")
    s.add_argument("--proj-size", type=_pair, default=(1920, 1080), metavar="WxH")
    s.add_argument("--display", type=int, default=None,
                   help="SDL display index (default: the one matching --proj-size)")
    s.add_argument("--camera", type=int, default=0)
    s.add_argument("--cam-size", type=_pair, default=(1920, 1080), metavar="WxH")
    s.add_argument("--exposure", type=float, default=None,
                   help="manual exposure in 100 us units (default: calibrate)")
    s.add_argument("--settle", type=float, default=0.3)
    s.add_argument("--save-captures", metavar="FILE.npz",
                   help="keep the raw captures for `apm decode`")
    _decode_args(s)
    s.set_defaults(fn=cmd_scan)

    d = sub.add_parser("decode", help="re-decode saved captures")
    d.add_argument("captures")
    _decode_args(d)
    d.set_defaults(fn=cmd_decode)

    r = sub.add_parser("render", help="camera-space overlay -> projector image")
    r.add_argument("mapping")
    r.add_argument("overlay")
    r.add_argument("--out", default="projector.png")
    r.set_defaults(fn=cmd_render)

    w = sub.add_parser("show", help="fullscreen an image on the projector")
    w.add_argument("image")
    w.add_argument("--display", type=int, default=None)
    w.add_argument("--seconds", type=float, default=None,
                   help="close after this long (default: until Esc/q)")
    w.set_defaults(fn=cmd_show)

    g = sub.add_parser("segment", help="find objects in the scan (SAM 2)")
    g.add_argument("mapping")
    g.add_argument("--out", default="segments.npz")
    g.add_argument("--model", default=segment.DEFAULT_MODEL)
    g.add_argument("--min-area", type=int, default=150, help="camera pixels")
    g.add_argument("--points", type=int, default=64,
                   help="prompt points per side and window (more finds smaller things)")
    g.add_argument("--tiles", type=_pair, default=(4, 3), metavar="NxM",
                   help="closer-look windows across x down")
    g.add_argument("--layers", type=int, default=1, help="extra crop levels, whole scene")
    g.add_argument("--iou", type=float, default=0.6, help="predicted mask quality cutoff")
    g.add_argument("--stability", type=float, default=0.7, help="mask stability cutoff")
    g.set_defaults(fn=cmd_segment)

    c = sub.add_parser("compose", help="still camera-space overlay from segments")
    c.add_argument("segments")
    c.add_argument("--out", default="overlay.png")
    c.add_argument("--time", type=float, default=0.0)
    c.add_argument("--mapping", help="orient effects upright for a rolled camera")
    _effect_args(c, "fill")
    c.set_defaults(fn=cmd_compose)

    y = sub.add_parser("play", help="animate the segments on the projector")
    y.add_argument("mapping")
    y.add_argument("segments")
    y.add_argument("--display", type=int, default=None)
    y.add_argument("--fps", type=float, default=30.0)
    y.add_argument("--speed", type=float, default=1.0, help="animation speed factor")
    y.add_argument("--seconds", type=float, default=None,
                   help="stop after this long (default: until Esc/q)")
    y.add_argument("--audio-source", help="PulseAudio/PipeWire source for effects that "
                   "listen (default: what the computer plays)")
    _effect_args(y, "party")
    y.set_defaults(fn=cmd_play)

    ls = sub.add_parser("laser", help="thin lines and points on black, for smoke (no scan)")
    ls.add_argument("preset", nargs="?", choices=lasers.NAMES, default="show")
    ls.add_argument("--proj-size", type=_pair, default=(1920, 1080), metavar="WxH")
    ls.add_argument("--display", type=int, default=None)
    ls.add_argument("--fps", type=float, default=30.0)
    ls.add_argument("--speed", type=float, default=1.0)
    ls.add_argument("--brightness", type=float, default=1.0)
    ls.add_argument("--beam", type=int, default=2, help="line width in pixels (1: one pixel)")
    for key, (low, high, default) in lasers.LOOK.items():
        ls.add_argument(f"--{key}", type=float, default=default,
                        help=f"{low} to {high} (default {default})")
    ls.add_argument("--seconds", type=float, default=None)
    ls.set_defaults(fn=cmd_laser)

    pv = sub.add_parser("preview", help="run an effect in a window on this computer")
    pv.add_argument("scan", nargs="?", help="scan folder (default: the latest)")
    pv.add_argument("--dir", default=".", help="where scans are kept")
    pv.add_argument("--fps", type=float, default=30.0)
    pv.add_argument("--speed", type=float, default=1.0)
    pv.add_argument("--audio-source", help="default: what the computer plays")
    pv.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=90,
                    help="turn the window counterclockwise by this many degrees")
    pv.add_argument("--no-reload", action="store_true",
                    help="do not reload effects.py when it changes")
    _effect_args(pv, "party")
    pv.set_defaults(fn=cmd_preview)

    v = sub.add_parser("serve", help="web server: remote camera and controls")
    v.add_argument("--port", type=int, default=8443)
    v.add_argument("--dir", default=".", help="where scans are kept")
    v.add_argument("--proj-size", type=_pair, default=(1920, 1080), metavar="WxH")
    v.add_argument("--display", type=int, default=None)
    v.add_argument("--host-ip", help="address to advertise (default: detected)")
    v.add_argument("--no-segment", action="store_true",
                   help="do not segment automatically after a scan")
    v.add_argument("--effect", choices=sorted(effects.EFFECTS),
                   help="start playing the latest scan right away")
    v.add_argument("--audio-source", help="PulseAudio/PipeWire source for effects "
                   "that listen (default: what the computer plays)")
    v.add_argument("--preview", action="store_true",
                   help="show the output in a window on this computer instead of the "
                   "projector (reloads effects.py on save, Tab: raw view)")
    v.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=90,
                   help="with --preview: turn the window counterclockwise")
    v.add_argument("--open", action="store_true",
                   help="open the projector window right away")
    v.set_defaults(fn=cmd_serve)

    n = sub.add_parser("listen", help="show what the music analysis hears")
    n.add_argument("--audio-source", help="default: what the computer plays")
    n.set_defaults(fn=cmd_listen)

    k = sub.add_parser("link", help="print the link that pairs a device")
    k.add_argument("--port", type=int, default=8443)
    k.set_defaults(fn=cmd_link)

    u = sub.add_parser("service", help="run `serve` in the background (systemd)")
    u.add_argument("action", choices=["install", "uninstall", "status"])
    u.add_argument("--dir", default=".", help="where scans are kept")
    u.set_defaults(fn=cmd_service)

    a = p.parse_args()
    a.fn(a)
