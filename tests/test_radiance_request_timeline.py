from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def observer(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "request_timeline_test",
        ROOT / "src/qwen_r9700_lab/radiance_request_timeline.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    events, configurations = [], []
    recorder = SimpleNamespace(source_hashes={})
    monkeypatch.setattr(
        module.telemetry,
        "emit_at",
        lambda stage, a, b, **values: events.append(
            {"stage": stage, "start_ns": a, "end_ns": b, **values}
        ),
    )
    monkeypatch.setattr(
        module.telemetry,
        "configure",
        lambda *args: configurations.append(args) or recorder,
    )
    monkeypatch.setattr(module, "_retire_api_recorders", lambda _base: None)
    return module, events, configurations


def scope(path="/v1/chat/completions"):
    return {"type": "http", "method": "POST", "path": path}


@pytest.fixture
def prefill_phase_status(observer, tmp_path, monkeypatch):
    module, *_ = observer
    base = tmp_path / "scheduler"
    monkeypatch.setenv("QWEN_ROUND_EVENT_STATUS_PATH", str(base))
    row = {
        "request_id": module._hash("engine-request-id"),
        "input_tokens": 20,
        "phase": "generate",
        "first_token_ms": 458.9,
        "timings_ms": {"gpu_queue": 333.3, "prefill": 125.6},
    }
    status = {
        "schema": "urn:qwen-r9700:request-phases:v2",
        "updated_at": module.time.time(),
        "requests": [row],
        "recent": [],
    }
    return module, tmp_path / "scheduler-phases.json", status, row


@pytest.mark.parametrize("completed", [False, True])
def test_exact_prefill_receipts_share_one_completed_phase_read(
    prefill_phase_status, monkeypatch, completed
):
    module, path, status, row = prefill_phase_status
    row["prefill_started_ms"] = module.time.monotonic() * 1000 - 150
    if completed:
        row["phase"] = "complete"
        status["recent"] = status.pop("requests")
    path.write_text(json.dumps(status))
    state = {
        "identities": {},
        "token_continuation": {
            "admitted": True,
            "prompt": [0] * 20,
            "tool_prefill_ranges": [("call_1", 14, 17)],
            "query_prefill_ranges": [(3, 17, 19)],
        },
    }
    read_prefill = module._read_completed_prefill
    reads = []

    def record_read(request_id, prompt_tokens):
        reads.append((request_id, prompt_tokens))
        return read_prefill(request_id, prompt_tokens)

    monkeypatch.setattr(module, "_read_completed_prefill", record_read)
    context = module._request.set(state)
    try:
        # A count can be verified even when there is no engine-side identity yet.
        assert "prefill_ms" not in module.query_prefill_breakdown(20, 13)
        state["identities"]["request_id"] = row["request_id"]
        assert "prefill_ms" not in module.query_prefill_breakdown(20, 20)
        tool = module.tool_prefill_breakdown(20, 13)
        assert tool == {
            "total_tokens": 7,
            "shared_tokens": 4,
            "tools": [{"tool_call_id": "call_1", "tokens": 3}],
            "prefill_ms": 125.6,
            "prefill_started_ms": row["prefill_started_ms"],
            "clock_id": module._clock_id(),
        }
        path.unlink()  # The original phase can retire before final usage.
        assert module.query_prefill_breakdown(20, 13) == {
            "messages": [{"message_index": 3, "tokens": 2}],
            "prefill_ms": 125.6,
        }
        usage = SimpleNamespace(prompt_tokens=20)
        module.tool_prefill_usage(usage, 13)
        assert usage.qwen_tool_prefill == tool
        assert reads == [(row["request_id"], 20)]
    finally:
        module._request.reset(context)


@pytest.mark.parametrize(
    "change_status, change_row",
    [
        ({"schema": "unknown"}, {}),
        ({"updated_at": 0}, {}),
        ({"updated_at": float("inf")}, {}),
        ({}, {"request_id": "another request"}),
        ({}, {"input_tokens": 21}),
        ({}, {"phase": "prefill"}),
        ({}, {"first_token_ms": None}),
        ({}, {"first_token_ms": float("inf")}),
        ({}, {"timings_ms": {"prefill": 1_000}}),
        ({}, {"timings_ms": {"prefill": float("nan")}}),
        ({}, {"timings_ms": {"gpu_queue": 125.6}}),
    ],
)
def test_prefill_duration_requires_matching_completed_scheduler_phase(
    prefill_phase_status, change_status, change_row
):
    module, path, status, row = prefill_phase_status
    request_id = row["request_id"]
    status.update(change_status)
    row.update(change_row)
    path.write_text(json.dumps(status))
    assert module._read_completed_prefill(request_id, 20) is None


@pytest.mark.parametrize("started", [None, True, -1, float("nan"), float("inf")])
def test_missing_or_invalid_prefill_start_preserves_duration(prefill_phase_status, started):
    module, path, status, row = prefill_phase_status
    if started is not None:
        row["prefill_started_ms"] = started
    path.write_text(json.dumps(status))
    assert module._read_completed_prefill(row["request_id"], 20) == (125.6, None)


def test_missing_or_invalid_phase_file_omits_optional_duration(prefill_phase_status):
    module, path, _status, row = prefill_phase_status
    request_id = row["request_id"]
    assert module._read_completed_prefill(request_id, 20) is None
    path.write_bytes(b"[" * (module._REQUEST_PHASE_LIMIT + 1))
    assert module._read_completed_prefill(request_id, 20) is None
    path.write_bytes(b"[" * 10_000)
    assert module._read_completed_prefill(request_id, 20) is None


@pytest.mark.parametrize(
    "requested, models_status, health_status, expected_status, verified",
    [
        (False, 200, 503, 200, False),
        (True, 401, 200, 401, False),
        (True, 200, 200, 200, True),
        (True, 200, 503, 503, False),
    ],
)
def test_models_readiness_wraps_only_successful_opt_in_model_responses(
    observer,
    monkeypatch,
    requested,
    models_status,
    health_status,
    expected_status,
    verified,
):
    module, _events, _configs = observer
    header = (b"x-qwen-verify-readiness", b"1")
    frames, checks = [], []
    request = {
        "type": "http",
        "method": "GET",
        "path": "/v1/models",
        "headers": [header] if requested else [],
    }

    async def health(inner_scope):
        checks.append(inner_scope)
        return health_status

    async def app(_scope, _receive, send):
        await send(
            {
                "type": "http.response.start",
                "status": models_status,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": b'{"data":[]}'})

    async def send(message):
        frames.append(message)

    monkeypatch.setattr(module, "_models_readiness", health)
    asyncio.run(module.RequestTimelineMiddleware(app)(request, None, send))
    assert checks == ([request] if requested and models_status == 200 else [])
    assert len(frames) == 2
    assert frames[0]["status"] == expected_status
    assert (header in frames[0]["headers"]) is verified
    assert frames[1]["body"] == (b"" if expected_status == 503 else b'{"data":[]}')


def test_transport_and_id_bridge_observe_without_parsing_or_changing_messages(observer):
    module, events, configs = observer
    original_body = {
        "type": "http.request",
        "body": b"private request body",
        "more_body": False,
    }
    messages = [
        {"type": "http.response.start", "status": 200, "headers": []},
        {
            "type": "http.response.body",
            "body": b"role-only private SSE",
            "more_body": True,
        },
        {
            "type": "http.response.body",
            "body": b"private generated text",
            "more_body": False,
        },
    ]
    seen = []

    async def app(_scope, receive, send):
        assert await receive() is original_body
        with module.api_render():
            pass
        module.bind_external("external-secret")
        request = SimpleNamespace(
            external_req_id="external-secret", request_id="external-secret-random"
        )
        module.internal_id_bridge(request)
        module.first_engine_output(
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[])])
        )
        module.first_engine_output(
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[42])])
        )
        module.first_engine_output(
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[43])])
        )
        module.first_api_content(
            SimpleNamespace(content="", reasoning=None, tool_calls=None)
        )
        await send(messages[0])
        await send(messages[1])
        module.first_api_content(
            SimpleNamespace(
                content=None, reasoning="private reasoning", tool_calls=None
            )
        )
        await send(messages[2])

    async def receive():
        return original_body

    async def send(message):
        seen.append(message)

    asyncio.run(module.RequestTimelineMiddleware(app)(scope(), receive, send))
    assert all(a is b for a, b in zip(messages, seen, strict=True))
    assert configs == [(f"{module.telemetry.DEFAULT_STATUS}-api-{os.getpid()}",)]
    stages = [row["stage"] for row in events]
    assert stages.count("first_engine_output") == stages.count("first_api_content") == 1
    assert stages.index("http_first_body") < stages.index("first_api_content")
    bridge = next(row for row in events if row["stage"] == "internal_id_bridge")
    assert bridge["request_id"] == module._hash("external-secret-random")
    assert bridge["external_request_id"] == module._hash("external-secret")
    assert len(bridge["http_request_id"]) == 64
    assert events[-1]["stage"] == "http_end" and events[-1]["success"] is True
    serialized = json.dumps(events)
    assert "private" not in serialized and "external-secret" not in serialized
    assert module._request.get() is None


def test_http_entry_includes_initial_recorder_work(observer, monkeypatch):
    module, events, _ = observer
    clock = [100]
    monkeypatch.setattr(module.time, "monotonic_ns", lambda: clock[0])

    async def app(_scope, _receive, _send):
        pass

    middleware = module.RequestTimelineMiddleware(app)
    monkeypatch.setattr(module, "_api_recorder", lambda: clock.__setitem__(0, 1000))
    asyncio.run(middleware(scope(), None, None))
    start = next(row for row in events if row["stage"] == "http_request")
    assert start["start_ns"] == start["end_ns"] == 100
    assert events[-1]["end_ns"] == 1000 and not events[-1]["success"]


@pytest.mark.parametrize("values", [[], [b"A" * 32], [b"a" * 31], [b"a" * 33], [b"a" * 32, b"b" * 32]])
def test_invalid_or_duplicate_timing_ids_do_not_change_http_behavior(observer, values):
    module, events, _ = observer
    request = {**scope(), "headers": [(b"x-qwen-timing-id", value) for value in values]}
    response = {"type": "http.response.start", "status": 503, "headers": []}
    seen = []

    async def app(received_scope, _receive, send):
        assert received_scope is request
        await send(response)

    async def send(message):
        seen.append(message)

    asyncio.run(module.RequestTimelineMiddleware(app)(request, None, send))
    assert seen[0] is response
    assert next(row for row in events if row["stage"] == "http_request")["http_request_id"]
    assert all("client_attempt_id" not in row for row in events)


def test_first_http_request_is_inside_its_real_recorder_lifecycle(
    observer, monkeypatch, tmp_path
):
    module, _, _ = observer
    records = []
    monkeypatch.setenv("QWEN_REQUEST_TIMELINE_STATUS", str(tmp_path / "status"))

    def configure(status):
        recorder = module.telemetry.Recorder(status, start=False, gc_events=False)
        records.append(recorder)
        return recorder

    monkeypatch.setattr(module.telemetry, "configure", configure)
    monkeypatch.setattr(
        module.telemetry,
        "emit_at",
        lambda stage, start, end, **values: records[-1].emit(stage, start, end, values),
    )

    async def app(_scope, _receive, send):
        await send({"type": "http.response.body", "body": b"x", "more_body": False})

    async def send(_message):
        pass

    middleware = module.RequestTimelineMiddleware(app)
    attempt = b"0123456789abcdef" * 2
    request = {**scope(), "headers": [(b"X-Qwen-Timing-Id", attempt), (b"authorization", b"private")]}
    asyncio.run(middleware(request, None, send))
    recorder = records[0]
    start = next(row for row in recorder.pending if row["stage"] == "http_request")
    assert start["start_ns"] >= recorder.started_ns
    assert start["client_attempt_id"] == module._hash(attempt.decode("ascii"))
    assert attempt.decode("ascii") not in json.dumps(list(recorder.pending))
    assert "private" not in json.dumps(list(recorder.pending))
    assert all("client_attempt_id" not in row for row in recorder.pending if row is not start)
    stages = [row["stage"] for row in recorder.pending]
    assert stages.index("api_recorder_started") < stages.index("http_request")
    recorder.close()


@pytest.mark.parametrize(
    "error", [RuntimeError("private exception"), asyncio.CancelledError()]
)
def test_failure_and_cancellation_preserve_original_exception(observer, error):
    module, events, _ = observer

    async def app(_scope, _receive, send):
        await send({"type": "http.response.body", "body": b"done", "more_body": False})
        with module.span("engine_submit"):
            raise error

    async def send(_message):
        pass

    with pytest.raises(type(error)) as caught:
        asyncio.run(module.RequestTimelineMiddleware(app)(scope(), None, send))
    assert caught.value is error
    assert not events[-1]["success"]
    assert (
        next(row for row in events if row["stage"] == "engine_submit")["success"]
        is False
    )
    assert "private exception" not in json.dumps(events)


def test_concurrent_api_contexts_remain_separate(observer):
    module, events, _ = observer

    async def app(value, _receive, send):
        module.bind_external(value["external"])
        await asyncio.sleep(0)
        module.internal_id_bridge(
            SimpleNamespace(
                external_req_id=value["external"],
                request_id=value["external"] + "-rand",
            )
        )
        await send({"type": "http.response.body", "body": b"x", "more_body": False})

    async def send(_message):
        pass

    async def run():
        middleware = module.RequestTimelineMiddleware(app)
        await asyncio.gather(
            *(
                middleware({**scope(), "external": value}, None, send)
                for value in ("a", "b")
            )
        )

    asyncio.run(run())
    bridges = [row for row in events if row["stage"] == "internal_id_bridge"]
    assert len({row["http_request_id"] for row in bridges}) == 2
    assert {row["request_id"] for row in bridges} == {
        module._hash("a-rand"),
        module._hash("b-rand"),
    }
    assert module._request.get() is None


def test_recorder_failure_never_prevents_request(observer, monkeypatch):
    module, _, _ = observer

    def broken(*_args, **_kwargs):
        raise OSError("private failure")

    monkeypatch.setattr(module, "_api_recorder", broken)
    monkeypatch.setattr(module.telemetry, "emit_at", broken)
    returned = []

    async def app(_scope, _receive, _send):
        returned.append(True)

    asyncio.run(module.RequestTimelineMiddleware(app)(scope(), None, None))
    assert returned == [True]


def test_other_routes_do_not_start_or_record(observer):
    module, events, configs = observer

    async def app(_scope, _receive, _send):
        return "normal"

    middleware = module.RequestTimelineMiddleware(app)
    events.clear()
    configs.clear()
    assert asyncio.run(middleware(scope("/health"), None, None)) == "normal"
    assert events == configs == []


def test_base_warmup_observes_success_and_original_failure(observer):
    module, events, configs = observer
    value = object()

    @module.model_warmup
    def warmup():
        return value

    assert warmup() is value
    assert configs == [()]
    assert events[-1]["stage"] == "model_warmup" and events[-1]["success"]

    @module.model_warmup
    def failed():
        raise RuntimeError("private failure")

    with pytest.raises(RuntimeError):
        failed()
    assert events[-1]["stage"] == "model_warmup" and not events[-1]["success"]


def test_inactive_api_file_retention_preserves_live_and_latest_two(
    tmp_path, monkeypatch
):
    spec = importlib.util.spec_from_file_location(
        "retention_test", ROOT / "src/qwen_r9700_lab/radiance_request_timeline.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prefix = tmp_path / "status"
    for pid in (1, 2, 3, 4):
        path = tmp_path / f"status-api-{pid}-cache-jobs.jsonl"
        path.write_text("evidence")
        os.utime(path, ns=(pid, pid))
    unrelated = tmp_path / "status-cache-jobs.jsonl"
    unrelated.write_text("worker")
    link = tmp_path / "status-api-5-cache-jobs.jsonl"
    link.symlink_to(unrelated)

    def liveness(pid, _signal):
        if pid != 1:
            raise ProcessLookupError

    monkeypatch.setattr(module.os, "kill", liveness)
    module._retire_api_recorders(prefix)
    assert (tmp_path / "status-api-1-cache-jobs.jsonl").exists()
    assert not (tmp_path / "status-api-2-cache-jobs.jsonl").exists()
    assert (tmp_path / "status-api-3-cache-jobs.jsonl").exists()
    assert (tmp_path / "status-api-4-cache-jobs.jsonl").exists()
    assert link.is_symlink() and unrelated.read_text() == "worker"
