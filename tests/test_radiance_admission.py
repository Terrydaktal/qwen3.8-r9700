import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from qwen_r9700_lab import (
    radiance_admission,
    radiance_backend,
    radiance_request_timeline,
)

STARTUP_ID = "12345678-1234-1234-1234-123456789abc"
RECEIPT = f"/cache/runtime/optimized-startup-{STARTUP_ID}.json"
CHAT = "/v1/chat/completions"
PRIORITY = "/qwen-radiance/priority"


def test_legacy_admission_fences_queued_requests_and_answer_leases(monkeypatch):
    async def exercise():
        started = asyncio.Event()
        utility_started = asyncio.Event()
        utility_release = asyncio.Event()
        stream_started = asyncio.Event()
        stream_release = asyncio.Event()
        admitted = []
        idle = False

        async def engine_utility(method):
            assert method == "qwen_idle_for_handoff"
            utility_started.set()
            await utility_release.wait()
            return idle

        async def app(scope, receive, send):
            if scope["type"] == "lifespan":
                assert await receive() == {"type": "lifespan.startup"}
                await send({"type": "lifespan.startup.complete"})
                assert await receive() == {"type": "lifespan.shutdown"}
                await send({"type": "lifespan.shutdown.complete"})
                return
            path = scope["path"]
            admitted.append(path)
            await send({"type": "http.response.start", "status": 200})
            if path == CHAT:
                stream_started.set()
                await stream_release.wait()
            await send({"type": "http.response.body", "body": b""})

        engine = SimpleNamespace(engine_core=SimpleNamespace(call_utility_async=engine_utility))
        frontend = radiance_request_timeline.RequestTimelineMiddleware(app)
        scope = {"type": "lifespan", "app": SimpleNamespace(state=SimpleNamespace(engine_client=engine))}
        lifespan_messages = asyncio.Queue()

        async def send_lifespan(message):
            assert not message["type"].endswith("failed"), message
            if message["type"] == "lifespan.startup.complete":
                started.set()

        lifecycle = asyncio.create_task(frontend(scope, lifespan_messages.get, send_lifespan))
        lifespan_messages.put_nowait({"type": "lifespan.startup"})
        await started.wait()

        async def request(path, method="POST"):
            frames = []

            async def send(message):
                frames.append(message)

            await frontend({"type": "http", "method": method, "path": path}, None, send)
            return frames

        async def concurrent_request(path, arrived):
            arrived.set()
            return await request(path)

        row = {"Id": "a" * 64, "Config": {"Env": [f"QWEN_OPTIMIZED_STARTUP_RECEIPT={RECEIPT}"]}}
        controller = radiance_backend.Controller.__new__(radiance_backend.Controller)
        control = controller.set_admission
        try:
            stream = asyncio.create_task(request(CHAT))
            await stream_started.wait()
            with pytest.raises(radiance_backend.AdmissionBusy):
                await asyncio.to_thread(control, row, admit=False)
            assert not utility_started.is_set()
            stream_release.set()
            assert (await stream)[0]["status"] == 200

            utility_release.set()
            with pytest.raises(radiance_backend.AdmissionBusy):
                await asyncio.to_thread(control, row, admit=False)
            assert (await request(PRIORITY))[0]["status"] == 200

            idle = True
            utility_release.clear()
            utility_started.clear()
            close = asyncio.create_task(asyncio.to_thread(control, row, admit=False))
            await utility_started.wait()
            completion_arrived, priority_arrived = asyncio.Event(), asyncio.Event()
            next_completion = asyncio.create_task(concurrent_request("/v1/completions", completion_arrived))
            next_priority = asyncio.create_task(concurrent_request(PRIORITY, priority_arrived))
            await completion_arrived.wait()
            await priority_arrived.wait()
            assert not next_completion.done() and not next_priority.done()
            assert (await request("/health", "GET"))[0]["status"] == 200
            utility_release.set()
            await close
            for pending in (next_completion, next_priority):
                frames = await pending
                assert frames[0]["status"] == 503
                assert json.loads(frames[1]["body"])["error"]["type"] == "service_unavailable"
            assert admitted == [CHAT, PRIORITY, "/health"]

            await asyncio.to_thread(control, row, admit=False)
            with pytest.raises(RuntimeError, match="did not acknowledge"):
                await asyncio.to_thread(control, {**row, "Id": "b" * 64}, admit=True)
            assert (await request(PRIORITY))[0]["status"] == 503
            await asyncio.to_thread(control, row, admit=True)
            assert (await request(PRIORITY))[0]["status"] == 200
        finally:
            lifespan_messages.put_nowait({"type": "lifespan.shutdown"})
            await lifecycle
        assert list(radiance_admission.DIRECTORY.iterdir()) == []

    with TemporaryDirectory(prefix="qwen-admission-") as root:
        directory = Path(root) / "control"
        monkeypatch.setattr(radiance_admission, "DIRECTORY", directory)
        monkeypatch.setattr(radiance_backend, "ADMISSION_DIRECTORY", directory)
        monkeypatch.setenv("QWEN_OPTIMIZED_STARTUP_RECEIPT", RECEIPT)
        monkeypatch.setattr(radiance_request_timeline, "_api_recorder", lambda: None)
        asyncio.run(asyncio.wait_for(exercise(), timeout=10))
