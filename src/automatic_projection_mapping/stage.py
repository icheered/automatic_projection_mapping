"""What the projector is doing. Runs on the main thread (SDL requires it)."""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from . import audio, effects, lasers, remote, segment
from .debug import write_debug
from .mapping import Mapping
from .scan import WindowClosed
from .server import Hub, qr_image


class Aborted(RuntimeError):
    pass


def latest_scan(workdir: Path) -> Path | None:
    """The newest folder holding a mapping: scans/<time>/, else `workdir`."""
    for folder in sorted((workdir / "scans").glob("*"), reverse=True):
        if (folder / "mapping.npz").exists():
            return folder
    return workdir if (workdir / "mapping.npz").exists() else None


def flat_spot(
    labels: np.ndarray, min_side: int = 200, candidates: int = 8
) -> tuple[int, int, int] | None:
    """(x, y, side) of the largest square lying within one segment of a
    projector-space label image: a flat, unbroken surface such as a door."""
    areas = np.bincount(labels.ravel())
    areas[0] = 0
    best = None
    for i in np.argsort(areas)[::-1][:candidates]:
        if areas[i] < min_side**2:
            break
        mask = cv2.morphologyEx(  # close pinholes left by the mapping
            (labels == i).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))

        def fits(side):
            return cv2.erode(mask, np.ones((side, side), np.uint8),
                             borderType=cv2.BORDER_CONSTANT, borderValue=0)

        lo, hi = min_side - 1, min(labels.shape)
        while hi - lo > 4:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if fits(mid).any() else (lo, mid)
        if lo < min_side or (best and lo <= best[2]):
            continue
        ys, xs = np.nonzero(fits(lo))
        k = np.argmin((ys - np.median(ys)) ** 2 + (xs - np.median(xs)) ** 2)
        best = (int(xs[k]) - lo // 2, int(ys[k]) - lo // 2, lo)
    return best


class Stage:
    def __init__(self, open_window, size: tuple[int, int], hub: Hub,
                 workdir: Path, camera_url: str, auto_segment: bool = True,
                 fps: float = 30.0, audio_source: str | None = None):
        """`open_window()` returns a projector (show/close); it is only called
        when something has to be shown."""
        self.open_window, self.size, self.hub = open_window, tuple(size), hub
        self.workdir, self.camera_url = Path(workdir), camera_url
        self.auto_segment, self.fps = auto_segment, fps
        self.projector = None
        self.audio_source = audio_source
        self.listener: audio.Listener | None = None
        self.folder = latest_scan(self.workdir)
        self.effect = "party"
        self.laser = "show"
        self.beam = 2  # laser line width in projector pixels
        self.look = {k: v[2] for k, v in lasers.LOOK.items()}  # other laser controls
        self.speed = self.brightness = 1.0
        self.mode = "idle"  # idle | aim | off | scan | play | laser | white
        self.canvas = None
        self.idle = None
        self.progress: dict | None = None
        self.started = time.monotonic()
        self.running = True
        self.segmenter: subprocess.Popen | None = None
        self.segment_folder: Path | None = None
        self.segment_queue: list[Path] = []
        self.segment_models: dict[Path, str] = {}  # model chosen for queued scans
        self.segment_model = segment.DEFAULT_MODEL  # of the running one
        self.segment_errors: dict[Path, str] = {}
        self._log = None
        self._counts: dict[Path, tuple[float, int]] = {}
        self._heartbeat = 0.0

    # scans -------------------------------------------------------------------

    def scan_folders(self) -> list[Path]:
        """Newest first."""
        folders = sorted((self.workdir / "scans").glob("*"), reverse=True)
        folders.append(self.workdir)
        return [f for f in folders if (f / "mapping.npz").exists()]

    def scan_name(self, folder: Path) -> str:
        return "project folder" if folder == self.workdir else folder.name

    def _write_info(self, folder: Path, m: Mapping) -> dict:
        info = {"mapped": float(m.valid.mean()),
                "camera": f"{m.valid.shape[1]}x{m.valid.shape[0]}"}
        (folder / "info.json").write_text(json.dumps(info))
        return info

    def _describe(self, folder: Path) -> dict:
        try:
            info = json.loads((folder / "info.json").read_text())
        except (OSError, ValueError):
            try:
                info = self._write_info(folder, Mapping.load(folder / "mapping.npz"))
            except (OSError, ValueError, KeyError):
                info = {}
        taken = (folder / "mapping.npz").stat().st_mtime
        count = None
        path = folder / "segments.npz"
        if path.exists() and folder != self.segment_folder:
            stamp = path.stat().st_mtime
            if self._counts.get(folder, (None,))[0] != stamp:
                try:
                    self._counts[folder] = (stamp, int(segment.load_labels(path).max()))
                except (OSError, ValueError, KeyError):
                    self._counts[folder] = (stamp, 0)
            count = self._counts[folder][1]
        if folder == self.segment_folder:
            state = "segmenting"
        elif folder in self.segment_queue:
            state = "waiting to be segmented"
        elif count:
            state = "ready"
        elif folder in self.segment_errors:
            state = f"segmentation failed: {self.segment_errors[folder]}"
        else:
            state = "not segmented"
        model = None
        if count:
            try:
                model = (folder / "segments.model").read_text().strip() or None
            except OSError:
                pass
        return {**info, "name": self.scan_name(folder), "taken": taken,
                "segments": count, "state": state, "model": model}

    # state -------------------------------------------------------------------

    def preview_file(self, name: str, scan: str | None = None) -> Path | None:
        names = {"reference.png": "mapping_reference.png",
                 "segments.png": "segments_preview.png",
                 "segments_rotated.png": "segments_preview_rotated.png"}
        folder = self.folder
        if scan:  # only known folders, never a path from the request
            folder = {self.scan_name(f): f for f in self.scan_folders()}.get(scan)
        if folder is None or name not in names:
            return None
        path = folder / names[name]
        if name == "segments_rotated.png" and not path.exists():
            # scans segmented before the rotated copy existed
            upright = cv2.imread(str(folder / names["segments.png"]))
            if upright is not None:
                cv2.imwrite(str(path), cv2.rotate(upright, cv2.ROTATE_90_COUNTERCLOCKWISE))
        return path

    def publish(self, message: str | None = None) -> None:
        segmenting = None
        if self.segment_folder is not None:
            segmenting = {"scan": self.scan_name(self.segment_folder),
                          "model": self.segment_model,
                          "seconds": int(time.monotonic() - self.segment_started),
                          **self.segment_progress()}
        status = dict(
            display=self.projector is not None, mode=self.mode,
            effect=self.effect, effects=sorted(effects.EFFECTS),
            lasers=lasers.NAMES, laser=self.laser, beam=self.beam,
            look=self.look, look_range=lasers.LOOK,
            neon=effects.NEON_NOW, neon_range=effects.NEON,
            speed=self.speed, brightness=self.brightness,
            selected=self.scan_name(self.folder) if self.folder else None,
            scans=[self._describe(f) for f in self.scan_folders()],
            segmenting=segmenting, progress=self.progress,
            models=segment.MODELS, default_model=segment.DEFAULT_MODEL,
        )
        if message is not None:
            status["message"] = message
            print(message, flush=True)
        self.hub.publish(**status)

    def _report(self, message: str) -> None:
        if message.startswith("pattern "):
            done, total = message.split()[1].split("/")
            self.progress = {"done": int(done), "total": int(total)}
        self.publish(message)

    # display -----------------------------------------------------------------

    def open_display(self) -> bool:
        if self.projector is None:
            try:
                self.projector = self.open_window()
            except Exception as e:  # SDL raises its own types
                self.publish(f"cannot open the projector window: {e}")
                return False
            self.idle = self.idle_image()
            self.mode = "idle"
            self.publish("projector window open")
        return True

    def close_display(self, why: str = "projector window closed") -> None:
        if self.projector is not None:
            self.projector.close()
            self.projector = None
        self.mode, self.canvas = "idle", None
        self.publish(why)

    # commands ----------------------------------------------------------------

    def handle(self, command: dict) -> None:
        action = command.get("action")
        if action == "display":
            self.open_display() if command.get("on") else self.close_display()
        elif action == "toggle":  # the hotkey: show the output, or hide it
            if self.projector is not None:
                self.close_display("projector window closed")
            else:
                self.handle({**command, "action": "play"})
        elif action == "play":
            if command.get("effect") in effects.EFFECTS:
                self.effect = command["effect"]
            self.play()
        elif action == "laser":  # needs no scan: just the projector's size
            if command.get("preset") in lasers.NAMES:
                self.laser = command["preset"]
            if self.open_display():
                if self.mode != "laser":
                    self.started = time.monotonic()
                self.mode = "laser"
                self.canvas = None
                self.publish(f"laser: {self.laser}")
        elif action == "set":
            self.beam = int(np.clip(command.get("beam", self.beam), 1, 8))
            for key, (low, high, _) in lasers.LOOK.items():
                if key in command:
                    self.look[key] = float(np.clip(command[key], low, high))
            for key, (low, high, _, _) in effects.NEON.items():
                if key in command:
                    effects.NEON_NOW[key] = float(np.clip(command[key], low, high))
            self.speed = float(np.clip(command.get("speed", self.speed), 0.05, 5))
            self.brightness = float(
                np.clip(command.get("brightness", self.brightness), 0.0, 1.0))
            self.publish()
        elif action == "aim":
            if self.open_display():
                self.mode = "aim"
                self.publish("showing white: aim the camera")
        elif action == "white":  # plain light, at the brightness setting
            if self.open_display():
                self.mode = "white"
                self.publish("showing white")
        elif action == "stop":
            self.mode = "off"
            self.publish("stopped")
        elif action == "scan":
            self.scan()
        elif action == "framing":
            self.check_framing()
        elif action == "select":
            folder = {self.scan_name(f): f for f in self.scan_folders()}.get(
                command.get("scan"))
            if folder is not None:
                self.folder = folder
                if self.mode == "play":
                    self.play()
                else:
                    self.publish(f"selected scan {self.scan_name(folder)}")
        elif action == "segment":
            if self.folder is None:
                self.publish("scan first")
            else:
                model = command.get("model") or segment.DEFAULT_MODEL
                if model in segment.MODELS:
                    self.request_segmentation(self.folder, model)
                else:
                    self.publish(f"unknown model {model}")
        elif action == "cancel_segmentation":
            self.cancel_segmentation()
        elif action == "quit":
            self.running = False

    def play(self) -> None:
        if self.folder is None or not (self.folder / "segments.npz").exists():
            self.publish("nothing to play yet: scan and segment first")
            return
        if not self.open_display():
            return
        try:
            m = Mapping.load(self.folder / "mapping.npz")
            if m.proj_size != self.size:
                raise ValueError("this scan was made for another projector size")
            labels = segment.load_labels(self.folder / "segments.npz")
            self.canvas = effects.projector_canvas(labels, m.invert())
        except (OSError, ValueError, KeyError) as e:
            self.publish(f"cannot play: {e}")
            return
        if self.mode != "play":
            self.started = time.monotonic()
        self.mode = "play"
        self.publish(f"playing {self.effect}")

    def _abort_requested(self) -> bool:
        while True:
            try:
                command = self.hub.commands.get_nowait()
            except queue.Empty:
                return False
            if command.get("action") in ("stop", "quit"):
                self.running = command["action"] != "quit"
                return True

    def _show_or_abort(self, img) -> None:
        if self._abort_requested():
            raise Aborted("stopped")
        self.projector.show(img)

    def check_framing(self) -> None:
        if not self.hub.has_camera:
            self.publish("connect a camera first")
            return
        if not self.open_display():
            return
        self.mode = "scan"
        self.publish("checking the framing")
        try:
            camera = remote.RemoteCamera(self.hub.request)
            camera.request({"type": "unlock"}, timeout=10.0)
            result = remote.framing(camera, self._show_or_abort, self.size)
            message = remote.describe_framing(result)
        except WindowClosed:
            self.close_display("window closed with the keyboard")
            return
        except RuntimeError as e:
            message = f"framing check failed: {e}"
        self.mode = "aim"
        self.publish(message)

    def scan(self) -> None:
        if not self.hub.has_camera:
            self.publish("connect a camera first")
            return
        if not self.open_display():
            return
        self.mode = "scan"
        self.canvas = None

        show = self._show_or_abort

        def request(message, timeout=20.0, during=None):
            return self._request(message, timeout, during)

        try:
            self.publish("scanning: do not touch the camera")
            time.sleep(2.0)  # let a tap on the phone die out
            m, captures, notes = remote.scan(
                remote.RemoteCamera(request), show, self.size, report=self._report)
            folder = self.workdir / "scans" / datetime.now().strftime("%Y%m%d-%H%M%S")
            folder.mkdir(parents=True)
            m.save(folder / "mapping.npz")
            np.savez(folder / "captures.npz", captures=np.stack(captures),
                     proj_size=self.size, reference=m.reference)
            cv2.imwrite(str(folder / "mapping_reference.png"), m.reference)
            write_debug(m, folder / "debug", captures)
            self._write_info(folder, m)
            self.folder = folder
            self.progress = None
            self.mode = "idle"
            self.publish(f"scan saved: {m.valid.mean():.1%} of camera pixels mapped; "
                         + "; ".join(notes))
            if self.auto_segment:
                self.request_segmentation(folder)
        except WindowClosed:
            self.progress = None
            self.close_display("scan aborted: window closed with the keyboard")
        except (RuntimeError, ValueError, OSError) as e:
            self.progress = None
            self.mode = "idle"
            self.publish(f"scan failed: {e}")
        finally:
            if self.hub.has_camera:
                try:
                    self._request({"type": "unlock"}, 5.0, None)
                except RuntimeError:
                    pass

    def _request(self, message, timeout, during):
        """`Hub.request`; `during=(delay, action)` runs `action` on this thread
        that long after the request went out."""
        if during is None:
            return self.hub.request(message, timeout)
        result: dict = {}

        def ask():
            try:
                result["value"] = self.hub.request(message, timeout)
            except Exception as e:  # re-raised on the stage thread
                result["error"] = e

        thread = threading.Thread(target=ask, daemon=True)
        sent = time.monotonic()
        thread.start()
        time.sleep(during[0])
        during[1]()
        shown = (time.monotonic() - sent) * 1000
        thread.join(timeout + 1)
        if "error" in result:
            raise result["error"]
        return {**result["value"], "shown_ms": shown}

    # segmentation --------------------------------------------------------------

    def request_segmentation(self, folder: Path, model: str | None = None) -> None:
        if importlib.util.find_spec("torch") is None:
            self.publish("segmentation packages missing: uv sync --group segment-cpu, segment-nvidia or segment-amd")
            return
        if folder != self.segment_folder and folder not in self.segment_queue:
            self.segment_queue.append(folder)
            self.segment_errors.pop(folder, None)
        if model and folder in self.segment_queue:
            self.segment_models[folder] = model
        self._next_segmentation()

    def _next_segmentation(self) -> None:
        if self.segmenter is not None or not self.segment_queue:
            self.publish()
            return
        folder = self.segment_queue.pop(0)
        self.segment_model = self.segment_models.pop(folder, segment.DEFAULT_MODEL)
        self._log = tempfile.TemporaryFile()
        # written under another name so a half finished or failed run never
        # replaces good segments
        self.segmenter = subprocess.Popen(
            self.segment_command(folder), stdout=self._log, stderr=subprocess.STDOUT)
        self.segment_folder, self.segment_started = folder, time.monotonic()
        self.publish(f"segmenting {self.scan_name(folder)} (takes a while)")

    def cancel_segmentation(self) -> None:
        """Stop the running segmentation and forget the queued ones."""
        queued, self.segment_queue = self.segment_queue, []
        self.segment_models.clear()
        if self.segmenter is None:
            self.publish("cancelled segmentation" if queued else "no segmentation running")
            return
        self.segmenter.terminate()
        try:
            self.segmenter.wait(5)
        except subprocess.TimeoutExpired:
            self.segmenter.kill()
            self.segmenter.wait()
        self.segmenter = None
        folder, self.segment_folder = self.segment_folder, None
        self._log.close()
        self.publish(f"cancelled segmentation of {self.scan_name(folder)}")

    def segment_command(self, folder: Path) -> list[str]:
        return [sys.executable, "-m", "automatic_projection_mapping", "segment",
                str(folder / "mapping.npz"), "--out", str(folder / "segments.npz"),
                "--model", self.segment_model]

    def segment_progress(self) -> dict:
        """{done, total} from the last `progress a/b` line the segmenter wrote.
        (pread: the child shares the file offset, which must not move.)"""
        try:
            text = os.pread(self._log.fileno(), 1 << 16, 0).decode(errors="replace")
        except (OSError, ValueError):
            return {}
        for line in reversed(text.splitlines()):
            if line.startswith("progress "):
                try:
                    done, total = line.split()[1].split("/")
                    return {"done": int(done), "total": int(total)}
                except ValueError:
                    break
        return {}

    def check_segmentation(self) -> None:
        if self.segmenter is None:
            return
        if self.segmenter.poll() is None:
            if time.monotonic() - self._heartbeat > 2.0:
                self._heartbeat = time.monotonic()
                self.publish()
            return
        code, self.segmenter = self.segmenter.returncode, None
        folder, self.segment_folder = self.segment_folder, None
        self._log.seek(0)
        lines = self._log.read().decode(errors="replace").strip().splitlines()
        self._log.close()
        name = self.scan_name(folder)
        if code != 0:
            self.segment_errors[folder] = lines[-1] if lines else f"exit code {code}"
            self.publish(f"segmentation of {name} failed: {self.segment_errors[folder]}")
        else:
            took = time.monotonic() - self.segment_started
            (folder / "segments.model").write_text(self.segment_model + "\n")
            self.publish(f"segmented {name} with {self.segment_model.split('/')[-1]} in {took:.0f} s")
            if folder == self.folder and self.projector is not None:
                self.idle = self.idle_image()
                if self.mode in ("idle", "aim"):
                    self.play()
        self._next_segmentation()

    # main loop ---------------------------------------------------------------

    def idle_image(self) -> np.ndarray:
        """The camera link as a QR code, on a flat part of the scene if the
        current scan tells us where one is, else in the middle."""
        w, h = self.size
        spot = None
        if self.folder and (self.folder / "segments.npz").exists():
            try:
                m = Mapping.load(self.folder / "mapping.npz")
                if m.proj_size == tuple(self.size):
                    c = effects.projector_canvas(
                        segment.load_labels(self.folder / "segments.npz"), m.invert())
                    labels = np.zeros(c.shape, np.int32)
                    labels.ravel()[c.index] = c.label
                    spot = flat_spot(labels)
            except (OSError, ValueError, KeyError) as e:
                print(f"cannot place the QR code from the scan: {e}")
        if spot is None:
            side = min(w, h) // 2
            spot = ((w - side) // 2, (h - side) // 2, side)
        x, y, side = spot
        img = np.zeros((h, w), np.uint8)
        img[y : y + side, x : x + side] = qr_image(self.camera_url, side)
        return img

    def signals(self) -> audio.Signals | None:
        """The music, if the current effect listens; capture starts on first use."""
        if not effects.uses_signals(self.effect):
            return None
        if self.listener is None:
            self.listener = audio.Listener(self.audio_source)
        if not self.listener.running and self.listener.error is None:
            if not self.listener.start():
                self.publish(self.listener.error)
        return self.listener.signals

    def frame(self) -> np.ndarray:
        w, h = self.size
        if self.mode == "play":
            t = (time.monotonic() - self.started) * self.speed
            return effects.draw(self.canvas, self.effect, t, self.brightness,
                                self.signals())
        if self.mode == "laser":
            t = (time.monotonic() - self.started) * self.speed
            return lasers.render(self.laser, self.size, t, self.brightness, self.beam,
                                 **self.look)
        if self.mode == "off":
            return np.zeros((h, w), np.uint8)
        if self.mode == "white":
            return np.full((h, w), round(255 * self.brightness), np.uint8)
        if self.mode == "aim" or self.hub.has_camera:
            return np.full((h, w), 255, np.uint8)
        return self.idle

    def step(self) -> None:
        """Handle pending commands and show one frame."""
        try:
            while self.running:
                self.handle(self.hub.commands.get_nowait())
        except queue.Empty:
            pass
        self.check_segmentation()
        if self.running and self.projector is not None:
            try:
                self.projector.show(self.frame())
            except WindowClosed:
                self.close_display("window closed with the keyboard")

    def run(self) -> None:
        self.publish("ready")
        try:
            while self.running:
                tick = time.monotonic()
                self.step()
                rate = self.fps if self.mode in ("play", "laser") else 10.0
                time.sleep(max(0.0, 1.0 / rate - (time.monotonic() - tick)))
        except KeyboardInterrupt:
            pass
        finally:
            if self.listener is not None:
                self.listener.stop()
            if self.segmenter:
                self.segmenter.terminate()
            if self.projector is not None:
                self.projector.close()
                self.projector = None
