"""Display on demand, scan list, segmentation queue and device pairing."""

import asyncio
import sys
import time

import aiohttp
import numpy as np
import pytest

from automatic_projection_mapping import segment, server
from automatic_projection_mapping.mapping import Mapping
from automatic_projection_mapping.scan import WindowClosed
from automatic_projection_mapping.stage import Stage

from test_remote import CAMERA, TOKEN, free_port

SIZE = (320, 200)


class Window:
    def __init__(self):
        self.frames, self.closed, self.escape = 0, False, False

    def show(self, img):
        if self.escape:
            raise WindowClosed
        self.frames += 1

    def close(self):
        self.closed = True


def add_scan(workdir, name, segmented=False):
    folder = workdir / "scans" / name
    folder.mkdir(parents=True)
    ys, xs = np.mgrid[0:200, 0:320].astype(np.float32)
    Mapping(xs, ys, np.ones(xs.shape, bool),
            np.zeros((200, 320, 3), np.uint8), SIZE).save(folder / "mapping.npz")
    if segmented:
        labels = np.zeros((200, 320), np.int32)
        labels[50:150, 50:150] = 1
        segment.save_labels(folder / "segments.npz", labels)
    return folder


def make_stage(tmp_path):
    windows = []

    def open_window():
        windows.append(Window())
        return windows[-1]

    hub = server.Hub()
    return Stage(open_window, SIZE, hub, tmp_path, "https://example"), hub, windows


def test_window_only_opens_when_asked_and_escape_closes_it(tmp_path):
    add_scan(tmp_path, "a", segmented=True)
    stage, hub, windows = make_stage(tmp_path)
    stage.step()
    assert not windows and not hub.status.get("display")
    hub.commands.put({"action": "play", "effect": "neon"})
    stage.step()
    assert len(windows) == 1 and stage.mode == "play" and windows[0].frames == 1
    windows[0].escape = True
    stage.step()
    assert windows[0].closed and stage.projector is None and stage.running
    hub.commands.put({"action": "display", "on": True})
    stage.step()
    assert len(windows) == 2 and hub.status["display"]


def test_second_scan_waits_its_turn_for_segmentation(tmp_path):
    first, second = add_scan(tmp_path, "1"), add_scan(tmp_path, "2")
    stage, hub, _ = make_stage(tmp_path)
    save = ("import sys, numpy as np; l = np.zeros((200, 320), np.int32); "
            "l[50:150, 50:150] = 1; np.savez(sys.argv[1], labels=l)")
    stage.segment_command = lambda f: [sys.executable, "-c", save,
                                       str(f / "segments.npz")]
    stage.folder = first
    stage.request_segmentation(first)
    stage.folder = second
    stage.request_segmentation(second)
    states = {s["name"]: s["state"] for s in hub.status["scans"]}
    assert states == {"1": "segmenting", "2": "waiting to be segmented"}
    deadline = time.monotonic() + 30
    while stage.segmenter or stage.segment_queue:
        assert time.monotonic() < deadline
        stage.step()
        time.sleep(0.05)
    assert [s["state"] for s in hub.status["scans"]] == ["ready", "ready"]


def test_select_ignores_unknown_names(tmp_path):
    old = add_scan(tmp_path, "1", segmented=True)
    add_scan(tmp_path, "2")
    stage, hub, _ = make_stage(tmp_path)
    stage.handle({"action": "select", "scan": "../.."})
    assert stage.folder.name == "2"
    stage.handle({"action": "select", "scan": "1"})
    assert stage.folder == old
    assert stage.preview_file("segments.png", "../..") is None


def test_paired_browser_needs_only_the_address(tmp_path):
    hub, port = server.Hub(), free_port()
    stop = server.start(
        server.make_app(hub, TOKEN, CAMERA, "https://x", lambda name, scan: None, auth=True),
        hub, port, server.ssl_context("127.0.0.1", tmp_path))
    base = f"https://127.0.0.1:{port}"

    async def run():
        jar = aiohttp.CookieJar(unsafe=True)  # allow cookies for an IP address
        async with aiohttp.ClientSession(
            cookie_jar=jar, connector=aiohttp.TCPConnector(ssl=False)
        ) as s:
            async with s.get(base + "/") as r:
                before = r.url.path
            async with s.get(f"{base}/?t={TOKEN}") as r:
                assert r.status == 200
            async with s.get(base + "/") as r:
                after = r.url.path
            async with s.ws_connect(base + "/ws?role=control",
                                    headers={"Origin": base}) as ws:
                await ws.receive_json()
            with pytest.raises(aiohttp.WSServerHandshakeError):
                await s.ws_connect(base + "/ws?role=control",
                                   headers={"Origin": "https://elsewhere"})
            return before, after

    try:
        assert asyncio.run(run()) == ("/camera", "/")
    finally:
        stop()


def test_toggle_shows_the_output_and_hides_it_again(tmp_path):
    add_scan(tmp_path, "a", segmented=True)
    stage, hub, windows = make_stage(tmp_path)
    hub.commands.put({"action": "toggle", "effect": "neon"})
    stage.step()
    assert stage.mode == "play" and stage.effect == "neon" and stage.projector is not None
    hub.commands.put({"action": "toggle"})
    stage.step()
    assert windows[0].closed and stage.projector is None
    hub.commands.put({"action": "toggle"})
    stage.step()
    assert stage.mode == "play" and stage.effect == "neon" and len(windows) == 2


def test_cancel_segmentation_stops_the_child_and_clears_the_queue(tmp_path):
    first = add_scan(tmp_path, "a")
    second = add_scan(tmp_path, "b")
    stage, _, _ = make_stage(tmp_path)
    stage.segment_command = lambda f: [sys.executable, "-c", "import time; time.sleep(60)"]
    stage.request_segmentation(first)
    stage.request_segmentation(second)
    child = stage.segmenter
    stage.cancel_segmentation()
    assert child.poll() is not None
    assert stage.segmenter is None and stage.segment_folder is None
    assert stage.segment_queue == []


def test_segment_command_uses_the_chosen_model_and_records_it(tmp_path):
    folder = add_scan(tmp_path, "a")
    stage, hub, _ = make_stage(tmp_path)
    seen = []
    save = ("import sys, numpy as np; l = np.zeros((200, 320), np.int32); "
            "l[50:150, 50:150] = 1; np.savez(sys.argv[1], labels=l)")
    stage.segment_command = lambda f: (seen.append(stage.segment_model),
                                       [sys.executable, "-c", save, str(f / "segments.npz")])[1]
    stage.folder = folder
    stage.handle({"action": "segment", "model": segment.MODELS[0]})
    deadline = time.monotonic() + 30
    while stage.segmenter or stage.segment_queue:
        assert time.monotonic() < deadline
        stage.step()
    assert seen == [segment.MODELS[0]]
    assert (folder / "segments.model").read_text().strip() == segment.MODELS[0]
    scan = next(s for s in hub.status["scans"] if s["name"] == "a")
    assert scan["model"] == segment.MODELS[0] and scan["state"] == "ready"


def test_unknown_model_is_refused(tmp_path):
    folder = add_scan(tmp_path, "a")
    stage, _, _ = make_stage(tmp_path)
    stage.folder = folder
    stage.handle({"action": "segment", "model": "evil/model"})
    assert stage.segmenter is None and not stage.segment_queue
