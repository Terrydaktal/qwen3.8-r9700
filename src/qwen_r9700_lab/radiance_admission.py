"""Keep legacy HTTP requests and answer leases out of a fenced handoff."""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import stat
from pathlib import Path

DIRECTORY = Path("/dev/shm/qwen-radiance-admission-v1")
STARTUP_RECEIPT = re.compile(r"optimized-startup-([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})[.]json")
TOKEN = re.compile(r"[0-9a-f]{64}")


class Admission:
    def __init__(self, app, startup_id):
        self.app = app
        self.path = DIRECTORY / f"{startup_id}.sock"
        self.startup_id = startup_id
        self.lock = asyncio.Lock()
        self.in_flight = 0
        self.token = None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.lifespan(scope, receive, send)
        if scope["type"] == "http" and scope["method"] in {"GET", "HEAD", "OPTIONS"}:
            return await self.app(scope, receive, send)

        async with self.lock:
            fenced = self.token is not None
            if not fenced:
                self.in_flight += 1
        if fenced:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 1013})
            await send({
                "type": "http.response.start",
                "status": 503,
                "headers": [(b"content-type", b"application/json")],
            })
            return await send({
                "type": "http.response.body",
                "body": b'{"error":{"type":"service_unavailable","message":"Model admission is closed for handoff"}}',
            })
        try:
            # Remain counted through streaming, transport backpressure and cancellation.
            return await self.app(scope, receive, send)
        finally:
            self.in_flight -= 1

    async def listen(self, app):
        DIRECTORY.mkdir(mode=0o700, exist_ok=True)
        info = DIRECTORY.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("unsafe admission control directory")
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        bound = False
        try:
            listener.bind(str(self.path))
            bound = True
            return await asyncio.start_unix_server(
                lambda reader, writer: self.control(app, reader, writer), sock=listener, limit=1024
            )
        except BaseException:
            listener.close()
            if bound:
                self.path.unlink(missing_ok=True)
            raise

    async def lifespan(self, scope, receive, send):
        server = None

        async def send_lifespan(message):
            nonlocal server
            if message["type"] == "lifespan.startup.complete":
                try:
                    server = await self.listen(scope["app"])
                except (OSError, ValueError):
                    message = {
                        "type": "lifespan.startup.failed",
                        "message": "Could not start the private admission control socket",
                    }
            await send(message)

        try:
            return await self.app(scope, receive, send_lifespan)
        finally:
            if server is not None:
                server.close()
                await server.wait_closed()
                self.path.unlink(missing_ok=True)

    async def control(self, app, reader, writer):
        try:
            async with asyncio.timeout(3):
                try:
                    value = json.loads(await reader.readline())
                except (ValueError, UnicodeDecodeError):
                    value = None
                result = await self.set_state(app, value)
                writer.write(json.dumps(result).encode() + b"\n")
                await writer.drain()
        except (OSError, TimeoutError):
            pass
        finally:
            writer.close()

    async def set_state(self, app, value):
        if (
            not isinstance(value, dict)
            or set(value) != {"token", "admit"}
            or not isinstance(value["token"], str)
            or not TOKEN.fullmatch(value["token"])
            or type(value["admit"]) is not bool
        ):
            return {"status": "invalid"}
        token, admit = value["token"], value["admit"]
        async with self.lock:
            if self.token is not None and self.token != token:
                return {"status": "conflict"}
            if not admit and self.token is None:
                if self.in_flight:
                    return {"status": "busy"}
                # Request submissions and priority updates enter through the same
                # gate. Check for queued engine work and answer leases before closing.
                try:
                    idle = await asyncio.wait_for(
                        app.state.engine_client.engine_core.call_utility_async(
                            "qwen_idle_for_handoff"
                        ),
                        timeout=2,
                    )
                except Exception:  # noqa: BLE001 - an unconfirmed engine state blocks handoff.
                    return {"status": "unavailable"}
                if idle is not True:
                    return {"status": "busy"}
            self.token = None if admit else token
            return {"status": "ok", "instance": self.startup_id, "token": token, "admit": admit}


def wrap_admission(app):
    receipt = os.environ.get("QWEN_OPTIMIZED_STARTUP_RECEIPT", "")
    match = STARTUP_RECEIPT.fullmatch(Path(receipt).name)
    return Admission(app, match[1]) if match else app
