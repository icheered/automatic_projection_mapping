"""HTTPS + WebSocket server linking browsers (camera, controls) to the stage.

Runs its own asyncio loop in a background thread; the projector (SDL) stays on
the main thread (`stage.py`), which talks to this through `Hub`.
"""

from __future__ import annotations

import asyncio
import json
import queue
import secrets
import socket
import ssl
import struct
import subprocess
import threading
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
from aiohttp import WSMsgType, web

WEB = Path(__file__).parent / "web"
CONFIG = Path.home() / ".config" / "apm"


def lan_ip() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))  # no packet is sent
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def load_token(directory: Path = CONFIG, name: str = "token") -> str:
    path = directory / name
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600)
        path.write_text(secrets.token_urlsafe(9))
    return path.read_text().strip()


def ssl_context(ip: str, directory: Path = CONFIG) -> ssl.SSLContext:
    """A self-signed certificate for `ip`, created once and reused (so a
    browser only has to accept it once per address)."""
    directory.mkdir(parents=True, exist_ok=True)
    cert, key = directory / f"cert-{ip}.pem", directory / f"key-{ip}.pem"
    if not (cert.exists() and key.exists()):
        subprocess.run(
            ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
             "-days", "825", "-subj", "/CN=apm projector",
             "-addext", f"subjectAltName=IP:{ip},IP:127.0.0.1,DNS:localhost",
             "-addext", "extendedKeyUsage=serverAuth",
             "-keyout", str(key), "-out", str(cert)],
            check=True,
            capture_output=True,
        )
        key.chmod(0o600)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(cert, key)
    return ctx


def qr_image(text: str, size: int = 600) -> np.ndarray:
    code = cv2.QRCodeEncoder_create().encode(text)
    code = cv2.copyMakeBorder(code, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
    return cv2.resize(code, (size, size), interpolation=cv2.INTER_NEAREST)


# What a camera device may ask for.
CAMERA_COMMANDS = ("aim", "framing", "scan", "stop")


class CameraGone(RuntimeError):
    pass


class Hub:
    """Connected browsers. `request`, `publish` and the properties may be used
    from the stage thread; everything else runs in the server's loop."""

    def __init__(self):
        self.commands: queue.Queue[dict] = queue.Queue()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.camera: web.WebSocketResponse | None = None
        self.camera_info: dict = {}
        self.controls: set[web.WebSocketResponse] = set()
        self.status: dict = {}
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0

    @property
    def has_camera(self) -> bool:
        return self.camera is not None and not self.camera.closed

    # from the stage thread -------------------------------------------------

    def request(self, message: dict, timeout: float = 20.0):
        """Send to the camera and wait for its reply: a dict, or the bytes of
        a captured image."""
        future = asyncio.run_coroutine_threadsafe(self._request(message), self.loop)
        try:
            return future.result(timeout)
        except TimeoutError:
            future.cancel()
            raise CameraGone(f"camera did not answer '{message['type']}'") from None

    def publish(self, **status) -> None:
        self.status.update(status)
        if self.loop:
            asyncio.run_coroutine_threadsafe(self._broadcast(), self.loop)

    # in the server loop ----------------------------------------------------

    async def _request(self, message: dict):
        if not self.has_camera:
            raise CameraGone("no camera connected")
        self._next_id += 1
        ident = self._next_id
        future = self.loop.create_future()
        self._pending[ident] = future
        try:
            await self.camera.send_json({**message, "id": ident})
            return await future
        finally:
            self._pending.pop(ident, None)

    def _resolve(self, ident: int, value=None, error: str | None = None) -> None:
        future = self._pending.get(ident)
        if future and not future.done():
            if error:
                future.set_exception(CameraGone(error))
            else:
                future.set_result(value)

    def _fail_all(self, reason: str) -> None:
        for ident in list(self._pending):
            self._resolve(ident, error=reason)

    async def _broadcast(self) -> None:
        message = {
            "type": "state",
            **self.status,
            "camera": self.camera_info if self.has_camera else None,
        }
        for ws in [*self.controls, *([self.camera] if self.has_camera else [])]:
            try:
                await ws.send_json(message)
            except (ConnectionError, RuntimeError):
                pass

    async def serve_camera(self, ws: web.WebSocketResponse) -> None:
        old, self.camera, self.camera_info = self.camera, ws, {}
        if old is not None and not old.closed:
            self._fail_all("another camera took over")
            await old.close(code=4000, message=b"replaced")
        await self._broadcast()
        try:
            async for msg in ws:
                if self.camera is not ws:
                    break
                if msg.type == WSMsgType.BINARY and len(msg.data) > 4:
                    (ident,) = struct.unpack(">I", msg.data[:4])
                    self._resolve(ident, msg.data[4:])
                elif msg.type == WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    kind = data.get("type")
                    if kind == "hello":
                        self.camera_info = data.get("info", {})
                        print("camera connected:", json.dumps(self.camera_info))
                        await self._broadcast()
                    elif kind == "reply":
                        self._resolve(data["id"], data)
                    elif kind == "error":
                        self._resolve(data.get("id"), error=data.get("message"))
                    elif kind == "command":
                        if data.get("action") in CAMERA_COMMANDS:
                            self.commands.put({"action": data["action"]})
        finally:
            if self.camera is ws:
                self.camera = None
                self._fail_all("camera disconnected")
                await self._broadcast()

    async def serve_control(self, ws: web.WebSocketResponse) -> None:
        self.controls.add(ws)
        try:
            await self._broadcast()
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    if data.get("type") == "command":
                        self.commands.put(data)
        finally:
            self.controls.discard(ws)


COOKIE = "apm"


def make_app(
    hub: Hub, token: str, camera_token: str, camera_url: str, files,
    auth: bool = False,
) -> web.Application:
    """With `auth` off (the default) there is no login: every request is
    trusted, which is only right on a private network. With it on:

    `token` opens everything. A browser that has used it once keeps it in a
    cookie ("paired"), so afterwards the bare address is enough. For anyone else
    the bare address hands out `camera_token`, which only allows acting as the
    camera. `camera_url` is the bare address; `files(name, scan)` returns the
    path of a preview image, or None."""

    def matches(given: str, expected: str) -> bool:
        return secrets.compare_digest(given.encode(), expected.encode())

    def paired(request) -> bool:
        if not matches(request.cookies.get(COOKIE, ""), token):
            return False
        origin = request.headers.get("Origin")  # refuse other sites' scripts
        return origin is None or urlsplit(origin).netloc == request.host

    @web.middleware
    async def authorise(request, handler):
        if not auth:
            response = await handler(request)
            if not response.prepared:
                response.headers["Cache-Control"] = "no-store"
            return response
        given = request.query.get("t", "")
        by_token = matches(given, token)
        full = by_token or paired(request)
        if request.path == "/" and not full:
            raise web.HTTPFound(f"/camera?t={camera_token}")
        camera_only = request.path == "/camera" or (
            request.path == "/ws" and request.query.get("role") == "camera"
        )
        if not (full or (camera_only and matches(given, camera_token))):
            raise web.HTTPForbidden(text="missing or wrong token")
        response = await handler(request)
        if not response.prepared:
            response.headers["Cache-Control"] = "no-store"
            response.headers["Referrer-Policy"] = "no-referrer"
            if by_token:
                response.set_cookie(COOKIE, token, max_age=365 * 24 * 3600,
                                    httponly=True, samesite="Strict",
                                    secure=request.secure)
        return response

    def page(name):
        async def handler(request):
            return web.FileResponse(WEB / name)

        return handler

    def code(text):
        async def handler(request):
            ok, png = cv2.imencode(".png", qr_image(text, 400))
            return web.Response(body=png.tobytes(), content_type="image/png")

        return handler

    async def preview(request):
        path = files(request.match_info["name"], request.query.get("scan"))
        if path is None or not path.exists():
            raise web.HTTPNotFound()
        return web.FileResponse(path)

    async def command(request):
        """For scripts (the hotkey): the same commands the control page sends."""
        try:
            data = await request.json()
        except ValueError:
            raise web.HTTPBadRequest(text="expected a JSON command") from None
        if not isinstance(data, dict):
            raise web.HTTPBadRequest(text="expected a JSON command")
        hub.commands.put(data)
        return web.Response(text="ok\n")

    async def socket_handler(request):
        ws = web.WebSocketResponse(max_msg_size=32 * 1024 * 1024, heartbeat=20)
        await ws.prepare(request)
        if request.query.get("role") == "camera":
            await hub.serve_camera(ws)
        else:
            await hub.serve_control(ws)
        return ws

    app = web.Application(middlewares=[authorise])
    app.add_routes([
        web.get("/", page("control.html")),
        web.get("/control", page("control.html")),
        web.get("/camera", page("camera.html")),
        web.get("/qr.png", code(camera_url if auth else f"{camera_url}/camera")),
        web.get("/pair.png", code(f"{camera_url}/?t={token}")),
        web.get("/preview/{name}", preview),
        web.get("/ws", socket_handler),
        web.post("/command", command),
    ])
    return app


async def _pipe(reader, writer) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


def _front(port: int, inner: int):
    """Handler for the public port: forwards TLS to the real server and
    redirects plain HTTP (what browsers try for a typed "host:port") to https."""

    seen: set[tuple[str, bool]] = set()

    async def handle(reader, writer):
        peer = writer.get_extra_info("peername")[0]
        try:
            first = await asyncio.wait_for(reader.read(65536), 30)
            kind = (peer, bool(first) and first[0] == 0x16)
            if kind not in seen:  # helps telling network and browser trouble apart
                seen.add(kind)
                what = "nothing" if not first else "https" if kind[1] else "plain http"
                print(f"connection from {peer}: {what}", flush=True)
            if not first:
                writer.close()
            elif first[0] == 0x16:  # TLS handshake record
                back_reader, back_writer = await asyncio.open_connection(
                    "127.0.0.1", inner)
                back_writer.write(first)
                await asyncio.gather(
                    _pipe(reader, back_writer), _pipe(back_reader, writer))
            else:
                host = writer.get_extra_info("sockname")[0]
                writer.write(
                    f"HTTP/1.1 302 Found\r\nLocation: https://{host}:{port}/\r\n"
                    "Content-Length: 0\r\nConnection: close\r\n\r\n".encode())
                await writer.drain()
                writer.close()
        except (ConnectionError, OSError, TimeoutError):
            writer.close()

    return handle


def start(app: web.Application, hub: Hub, port: int, ctx: ssl.SSLContext | None):
    """Serve in a background thread. Returns a function that stops it."""
    ready = threading.Event()
    failure: list[BaseException] = []
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
    front: list[asyncio.Server] = []

    async def listen():
        await runner.setup()
        if ctx is None:
            await web.TCPSite(runner, "0.0.0.0", port).start()
            return
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ctx).start()
        inner = runner.addresses[0][1]
        front.append(await asyncio.start_server(_front(port, inner), "0.0.0.0", port))

    def run():
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(listen())
        except BaseException as e:
            failure.append(e)
            ready.set()
            return
        hub.loop = loop
        ready.set()
        loop.run_forever()
        loop.run_until_complete(runner.cleanup())
        loop.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    ready.wait()
    if failure:
        raise failure[0]

    def stop():
        async def close_sockets():
            for server in front:
                server.close()
            for ws in [*hub.controls, *([hub.camera] if hub.camera else [])]:
                await ws.close()

        asyncio.run_coroutine_threadsafe(close_sockets(), loop).result(5)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)

    return stop
