"""Remote scan over a real server, with a simulated projector and a fake camera
client in place of the browser."""

import asyncio
import json
import socket
import struct
import threading
import time

import aiohttp
import cv2
import numpy as np
import pytest

from automatic_projection_mapping import remote, server
from automatic_projection_mapping.mapping import Mapping
from automatic_projection_mapping.stage import Stage, flat_spot

from test_pipeline import PROJ, SimRig, ground_truth

TOKEN = "secret-token"
CAMERA = "camera-token"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class SimProjector:
    size = PROJ

    def __init__(self, rig):
        self.rig = rig

    def show(self, img):
        self.rig.show(img)

    def close(self):
        pass


async def fake_camera(url, rig, stop):
    async with aiohttp.ClientSession() as session:
        async with session.ws_connect(url) as ws:
            await ws.send_json({"type": "hello", "info": {"width": 400, "height": 300}})
            while not stop.is_set():
                try:
                    msg = await ws.receive(timeout=0.2)
                except TimeoutError:
                    continue
                if msg.type != aiohttp.WSMsgType.TEXT:
                    break
                data = json.loads(msg.data)
                kind = data["type"]
                if kind == "capture":
                    _, jpg = cv2.imencode(".jpg", rig.grab(),
                                          [cv2.IMWRITE_JPEG_QUALITY, 95])
                    await ws.send_bytes(struct.pack(">I", data["id"]) + jpg.tobytes())
                elif kind == "probe":
                    start, samples = time.monotonic(), []
                    while (t := time.monotonic() - start) < 1.0:
                        samples.append([t * 1000, float(rig.grab().mean())])
                        await asyncio.sleep(0.02)
                    await ws.send_json({"type": "reply", "id": data["id"],
                                        "samples": samples})
                elif kind in ("lock", "unlock", "expose"):
                    await ws.send_json({"type": "reply", "id": data["id"], "locked": []})


@pytest.fixture
def running(tmp_path):
    rig = SimRig()
    rig.show(np.zeros((PROJ[1], PROJ[0]), np.uint8))
    hub, port = server.Hub(), free_port()
    stage = Stage(lambda: SimProjector(rig), PROJ, hub, tmp_path,
                  "https://example", auto_segment=False)
    stop_server = server.start(
        server.make_app(hub, TOKEN, CAMERA, "https://example", stage.preview_file, auth=True),
        hub, port, None)
    yield rig, hub, stage, port
    stop_server()


def test_remote_scan_end_to_end(running, tmp_path):
    rig, hub, stage, port = running
    stop = threading.Event()
    url = f"http://127.0.0.1:{port}/ws?role=camera&t={TOKEN}"
    client = threading.Thread(target=lambda: asyncio.run(fake_camera(url, rig, stop)))
    client.start()
    try:
        deadline = time.monotonic() + 5
        while not hub.has_camera:
            assert time.monotonic() < deadline
            time.sleep(0.02)
        stage.scan()
    finally:
        stop.set()
        client.join(5)
    assert stage.folder is not None, hub.status.get("message")
    m = Mapping.load(stage.folder / "mapping.npz")
    gx, gy, inb = ground_truth()
    ok = m.valid & inb
    assert m.valid[inb].mean() > 0.9
    # fine bits are exempt from the contrast check, so allow a few pixels
    assert np.median(np.hypot(m.cam_to_proj_x - gx, m.cam_to_proj_y - gy)[ok]) < 3
    assert "WARNING" not in hub.status["message"]


def test_token_is_required(running):
    *_, port = running

    async def statuses():
        async with aiohttp.ClientSession() as s:
            out = []
            for path in ("/camera", "/camera?t=wrong", "/qr.png",
                         f"/camera?t={TOKEN}", f"/preview/mapping.npz?t={TOKEN}"):
                async with s.get(f"http://127.0.0.1:{port}{path}") as r:
                    out.append(r.status)
            return out

    assert asyncio.run(statuses()) == [403, 403, 403, 200, 404]


def test_bare_address_gives_camera_access_only(running):
    *_, port = running

    async def run():
        async with aiohttp.ClientSession() as s:
            async with s.get(f"http://127.0.0.1:{port}/", allow_redirects=False) as r:
                target = r.headers["Location"]
            out = []
            for path in (target, f"/control?t={CAMERA}", f"/qr.png?t={CAMERA}",
                         f"/preview/reference.png?t={CAMERA}",
                         f"/ws?role=control&t={CAMERA}"):
                async with s.get(f"http://127.0.0.1:{port}{path}") as r:
                    out.append(r.status)
            return target, out

    assert asyncio.run(run()) == (f"/camera?t={CAMERA}", [200, 403, 403, 403, 403])


def test_plain_and_tls_share_the_port(tmp_path):
    hub, port = server.Hub(), free_port()
    stop = server.start(
        server.make_app(hub, TOKEN, CAMERA, "https://x", lambda name, scan: None, auth=True),
        hub, port, server.ssl_context("127.0.0.1", tmp_path))

    async def run():
        async with aiohttp.ClientSession() as s:
            async with s.get(f"http://127.0.0.1:{port}", allow_redirects=False) as r:
                plain = r.headers["Location"]
            async with s.get(f"https://127.0.0.1:{port}/", ssl=False) as r:
                return plain, r.status, str(r.url.path)

    try:
        assert asyncio.run(run()) == (f"https://127.0.0.1:{port}/", 200, "/camera")
    finally:
        stop()


def test_flat_spot_picks_the_largest_unbroken_square():
    lab = np.zeros((600, 900), np.int32)
    lab[50:150, 50:850] = 1  # large in area, but a narrow shelf
    lab[200:520, 100:380] = 2  # door
    lab[300:305, 200:205] = 0  # with a pinhole
    x, y, side = flat_spot(lab)
    assert 265 <= side <= 280
    assert (lab[y : y + side, x : x + side] == 2).mean() > 0.99
    assert flat_spot(np.zeros((600, 900), np.int32)) is None


def test_latency_from_samples():
    samples = [[t, 10.0 if t < 700 else 60.0] for t in range(0, 2000, 33)]
    assert remote.latency_from_samples(samples) == pytest.approx(0.214, abs=0.04)
    with pytest.raises(RuntimeError):
        remote.latency_from_samples([[t, 10.0] for t in range(0, 2000, 33)])


def test_latency_uses_only_responding_cells():
    rng = np.random.default_rng(0)
    samples = []
    for t in range(0, 2000, 33):
        cells = rng.normal(30, 0.3, 500)  # a constant room
        cells[:20] += 40 if t >= 800 else 0  # the small projected area
        samples.append([t, cells.tolist()])
    assert remote.latency_from_samples(samples) == pytest.approx(0.314, abs=0.04)


class ExposureCamera:
    """Brightness proportional to exposure; automatic mode gives `auto`."""

    def __init__(self, auto, manual, can_lock=True):
        self.auto, self.exposure, self.can_lock = auto, manual, can_lock
        self.locked = False

    def grab(self):
        level = self.exposure if self.locked else self.auto
        scene = np.linspace(0, 1, 1000).reshape(20, 50, 1).repeat(3, 2)
        return np.clip(scene * level, 0, 255).astype(np.uint8)

    def request(self, message, timeout=0):
        kind = message["type"]
        if kind == "lock":
            self.locked = self.can_lock
            return {"locked": ["exposure"] if self.can_lock else []}
        if kind == "unlock":
            self.locked = False
        if kind == "expose":
            if not self.locked:
                return {"changed": False}
            self.exposure *= message["factor"]
        return {"changed": True}


def test_exposure_lock_survives_an_overexposing_automatic():
    camera = ExposureCamera(auto=2000.0, manual=100.0)
    remote.settle_exposure(camera)
    assert camera.locked and remote.clipped_fraction(camera.grab()) <= 0.01


@pytest.mark.parametrize("stale", [60.0, 200.0, 900.0])
def test_exposure_ends_bright_but_unclipped(stale):
    camera = ExposureCamera(auto=200.0, manual=stale)
    remote.settle_exposure(camera)
    img = camera.grab()
    assert remote.clipped_fraction(img) <= 0.01
    assert 160 < img.max() <= 255


@pytest.mark.parametrize("manual_gain, expected", [(1.0, True), (0.02, False)])
def test_lock_only_if_it_does_not_lose_signal(manual_gain, expected):
    class Camera(ExposureCamera):
        shown = None

        def grab(self):
            level = 200.0 * (manual_gain if self.locked else 1.0)
            return (self.shown[..., None].repeat(3, 2) / 255.0 * level).astype(np.uint8)

        def request(self, message, timeout=0):
            reply = super().request(message, timeout)
            return {"changed": False} if message["type"] == "expose" else reply

    camera = Camera(auto=200.0, manual=200.0)
    stripes = np.tile(np.repeat([0, 255], 5), (20, 5)).astype(np.uint8)

    def show(img):
        camera.shown = img

    locked, _ = remote.choose_exposure(
        camera, show, np.full_like(stripes, 255), stripes, settle=0.0)
    assert locked is expected and camera.locked is expected


@pytest.mark.parametrize("window, cut", [((100, 500, 150, 450), []),
                                         ((0, 400, 150, 450), ["left"])])
def test_framing_reports_size_and_cutoff(window, cut):
    x0, x1, y0, y1 = window

    class Camera:
        shown = None

        def grab(self):
            img = np.full((600, 800, 3), 30, np.uint8)
            part = cv2.resize(self.shown, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
            img[y0:y1, x0:x1] = (30 + part // 2)[..., None]
            return img

    camera = Camera()
    result = remote.framing(
        camera, lambda p: setattr(camera, "shown", p), (320, 200), settle=0.0)
    assert result["cut"] == cut
    assert abs(result["width"] - (x1 - x0)) < 20 and abs(result["height"] - (y1 - y0)) < 20
