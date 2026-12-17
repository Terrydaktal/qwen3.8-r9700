from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


@pytest.mark.parametrize("route", ["/v1/completions", "/v1/chat/completions"])
@pytest.mark.parametrize("client_abi", [None, "old", "current"])
def test_stale_pi_request_is_rejected_before_engine_admission(
    monkeypatch, route, client_abi
):
    responses = ModuleType("starlette.responses")
    responses.JSONResponse = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setitem(sys.modules, "starlette.responses", responses)
    monkeypatch.setenv("QWEN_RADIANCE_CACHE_ABI", "current")
    source = (
        Path(__file__).resolve().parents[1]
        / "experiments/radiance-public/radiance_request_guard.py"
    )
    spec = importlib.util.spec_from_file_location("request_guard_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    admitted = []
    payload = {"kv_transfer_params": {"qwen_chat": {"id": "synthetic"}}}
    if client_abi is not None:
        payload["kv_transfer_params"]["qwen_snapshot_abi"] = client_abi

    async def body():
        return payload

    request = SimpleNamespace(method="POST", url=SimpleNamespace(path=route), json=body)

    async def proceed(value):
        admitted.append(value)
        return "accepted"

    response = asyncio.run(module.require_snapshot_abi(request, proceed))
    if client_abi == "current":
        assert response == "accepted" and admitted == [request]
    else:
        assert not admitted
        assert response.status_code == 409
        assert response.content["error"]["code"] == "snapshot_abi_mismatch"


@pytest.mark.parametrize(
    "case,status",
    [
        ("valid", 200),
        ("conflict", 409),
        ("stale", 409),
        ("malformed", 400),
        ("huge", 400),
        ("unavailable", 503),
    ],
)
def test_priority_route_reaches_cpu_utility_not_inference(monkeypatch, case, status):
    from test_radiance_fair_scheduler import load_module
    from test_radiance_priority import control, own_request

    scheduler = load_module(monkeypatch)
    levels = scheduler.AnswerPriorities()
    monkeypatch.setitem(sys.modules, "qwen_radiance_fair_scheduler", scheduler)
    responses = ModuleType("starlette.responses")
    responses.JSONResponse = lambda content, status_code=200: SimpleNamespace(
        content=content, status_code=status_code
    )
    monkeypatch.setitem(sys.modules, "starlette.responses", responses)
    monkeypatch.setenv("QWEN_RADIANCE_CACHE_ABI", "a" * 64)
    source = (
        Path(__file__).resolve().parents[1]
        / "experiments/radiance-public/radiance_request_guard.py"
    )
    spec = importlib.util.spec_from_file_location("priority_guard_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    called = []

    async def utility(name, value):
        called.append(name)
        if case == "unavailable":
            raise RuntimeError("not running")
        if case == "conflict":
            return {"applied": False, "error": levels.owner_conflict_error}
        return levels.update(value)

    payload = {**control(), "abi": "old" if case == "stale" else "a" * 64}
    if case == "malformed":
        payload["prompt"] = "synthetic forbidden field"
    raw = b" " * 4097 if case == "huge" else json.dumps(payload).encode()

    async def stream():
        for i in range(0, len(raw), 13):
            yield raw[i : i + 13]

    async def inference(_):
        raise AssertionError("priority must not create an inference request")

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/qwen-radiance/priority"),
        stream=stream,
        app=SimpleNamespace(
            state=SimpleNamespace(
                engine_client=SimpleNamespace(
                    engine_core=SimpleNamespace(call_utility_async=utility)
                )
            )
        ),
    )
    result = asyncio.run(module.require_snapshot_abi(request, inference))
    assert result.status_code == status
    assert called == (
        ["qwen_answer_priority"] if case in ("valid", "conflict", "unavailable") else []
    )
    if case == "valid":
        request = own_request(SimpleNamespace(kv_transfer_params={}), control()["chat_id"] + ":" + "0" * 64)
        assert levels.level(request) == 1
    if case == "conflict":
        assert result.content == {"applied": False, "error": levels.owner_conflict_error}


@pytest.mark.parametrize(
    "case,status",
    [
        ("valid", 200),
        ("unauthorized", 401),
        ("stale", 409),
        ("salt", 400),
        ("unknown_field", 400),
        ("huge", 400),
        ("unsafe_prefix", 409),
        ("unavailable", 503),
    ],
)
def test_compaction_preparation_authenticates_before_cpu_journal_access(
    monkeypatch, case, status
):
    responses = ModuleType("starlette.responses")
    responses.JSONResponse = lambda content, status_code=200: SimpleNamespace(
        content=content, status_code=status_code
    )
    monkeypatch.setitem(sys.modules, "starlette.responses", responses)
    protocol = ModuleType("vllm.entrypoints.openai.chat_completion.protocol")
    protocol.ChatCompletionRequest = SimpleNamespace(model_validate=lambda value: value)
    monkeypatch.setitem(sys.modules, protocol.__name__, protocol)
    runtime = ModuleType("qwen_radiance_token_continuation_runtime")
    called = []

    async def prepare(serving, chat_request, instruction, capacity):
        called.append((serving, chat_request, instruction, capacity))
        if case == "unsafe_prefix":
            raise ValueError("private synthetic content must not escape")
        if case == "unavailable":
            raise RuntimeError("private synthetic content must not escape")
        return {"contract": "radiance-compaction-prefix-v1", "prompt": [1, 2, 3]}

    runtime.prepare_compaction = prepare
    monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    monkeypatch.setenv("QWEN_RADIANCE_CACHE_ABI", "a" * 64)
    source = (
        Path(__file__).resolve().parents[1]
        / "experiments/radiance-public/radiance_request_guard.py"
    )
    spec = importlib.util.spec_from_file_location("compaction_guard_test", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class AuthenticationMiddleware:
        def __init__(self, app, tokens):
            assert app is None
            self.tokens = tokens

        def verify_token(self, headers):
            return headers.get("authorization") in [
                f"Bearer {token}" for token in self.tokens
            ]

    chat = {"id": "b" * 64, "generation": "c" * 64}
    payload = {
        "model": "synthetic",
        "messages": [{"role": "user", "content": "public fixture"}],
        "cache_salt": f"qwen-chat-cache-v1:{chat['id']}:{chat['generation']}",
        "kv_transfer_params": {"qwen_chat": chat, "qwen_snapshot_abi": "a" * 64},
        "instruction": "checkpoint",
        "context_window": 4096,
    }
    if case == "stale":
        payload["kv_transfer_params"]["qwen_snapshot_abi"] = "old"
    elif case == "salt":
        payload["cache_salt"] = "wrong"
    elif case == "unknown_field":
        payload["prompt"] = [1, 2, 3]
    raw = (
        b" " * (8 * 1024 * 1024 + 1) if case == "huge" else json.dumps(payload).encode()
    )
    reads = []

    async def stream():
        reads.append(True)
        yield raw

    async def inference(_request):
        raise AssertionError("checkpoint preparation must not create inference work")

    serving = object()
    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/qwen/prepare-compaction"),
        stream=stream,
        headers={
            "authorization": "Bearer wrong"
            if case == "unauthorized"
            else "Bearer fixture"
        },
        app=SimpleNamespace(
            user_middleware=[
                SimpleNamespace(
                    cls=AuthenticationMiddleware, kwargs={"tokens": ["fixture"]}
                )
            ],
            state=SimpleNamespace(openai_serving_chat=serving),
        ),
    )
    result = asyncio.run(module.require_snapshot_abi(request, inference))
    assert result.status_code == status
    assert bool(called) == (case in {"valid", "unsafe_prefix", "unavailable"})
    if case == "unauthorized":
        assert not reads
    assert "private synthetic" not in json.dumps(result.content)


@pytest.mark.parametrize(
    ("case", "code", "called", "reason"),
    [
        ("valid", 200, True, None),
        ("coalesced", 200, True, None),
        ("changed", 200, True, "continuation_changed"),
        ("unauthorized", 401, False, None),
        ("old_abi", 409, False, None),
        ("force_flush", 400, False, None),
    ],
)
def test_cache_reuse_preview_only_uses_authenticated_cpu_utility(
    monkeypatch, case, code, called, reason
):
    responses = ModuleType("starlette.responses")
    responses.JSONResponse = lambda content, status_code=200: SimpleNamespace(
        content=content, status_code=status_code
    )
    monkeypatch.setitem(sys.modules, responses.__name__, responses)
    spec = importlib.util.spec_from_file_location(
        "cache_preview_guard",
        Path(__file__).resolve().parents[1]
        / "experiments/radiance-public/radiance_request_guard.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    protocols = ModuleType("vllm.entrypoints.openai.chat_completion.protocol")
    protocols.ChatCompletionRequest = SimpleNamespace(
        model_validate=lambda value: SimpleNamespace(**value)
    )
    monkeypatch.setitem(sys.modules, protocols.__name__, protocols)
    adapter = ModuleType("qwen_radiance_token_continuation_runtime")

    render_started, render_finished = asyncio.Event(), asyncio.Event()

    async def render(_serving, request, *, cache_key, timings):
        assert request.stream and request.add_special_tokens is False
        assert cache_key[0] == "a" * 64
        timings["render_and_tokenize"] = 123.4
        if case == "coalesced":
            render_started.set()
            await render_finished.wait()
        return [1, 2, 3], lambda: case != "changed"

    adapter.prepare_cache_reuse = render
    monkeypatch.setitem(sys.modules, adapter.__name__, adapter)
    monkeypatch.setenv("QWEN_RADIANCE_CACHE_ABI", "a" * 64)
    chat = {"id": "b" * 64, "generation": "c" * 64}
    params = {
        "qwen_chat": chat,
        "qwen_snapshot_abi": "old" if case == "old_abi" else "a" * 64,
    }
    if case == "force_flush":
        params["qwen_force_tail_flush"] = True
    salt = f"qwen-chat-cache-v1:{chat['id']}:{chat['generation']}"

    async def stream():
        assert case != "unauthorized"
        yield json.dumps(
            {
                "model": "synthetic",
                "messages": [{"role": "user", "content": "fixture"}],
                "cache_salt": salt,
                "kv_transfer_params": params,
            }
        ).encode()

    utility_calls = []

    async def utility(*args):
        utility_calls.append(args)
        return {
            "status": "checked",
            "total_tokens": 3,
            "matched_tokens": 2,
            "disk_restore_pending": False,
        }

    class AuthenticationMiddleware:
        def __init__(self, app):
            assert app is None

        def verify_token(self, headers):
            return headers.get("authorization") == "Bearer fixture"

    async def inference(_request):
        raise AssertionError("a preview must not create an inference request")

    request = SimpleNamespace(
        method="POST",
        url=SimpleNamespace(path="/qwen/check-cache-reuse"),
        stream=stream,
        headers={
            "authorization": "Bearer wrong"
            if case == "unauthorized"
            else "Bearer fixture"
        },
        app=SimpleNamespace(
            user_middleware=[SimpleNamespace(cls=AuthenticationMiddleware, kwargs={})],
            state=SimpleNamespace(
                openai_serving_chat=SimpleNamespace(
                    models=SimpleNamespace(is_base_model=lambda _: True)
                ),
                engine_client=SimpleNamespace(
                    engine_core=SimpleNamespace(call_utility_async=utility)
                ),
            ),
        ),
    )
    if case == "coalesced":

        async def concurrent():
            request.headers["x-qwen-cache-preview-id"] = "1" * 32
            first = asyncio.create_task(module.require_snapshot_abi(request, inference))
            await render_started.wait()
            other = SimpleNamespace(
                **{
                    **vars(request),
                    "headers": {
                        **request.headers,
                        "x-qwen-cache-preview-id": "2" * 32,
                    },
                }
            )
            second = asyncio.create_task(module.require_snapshot_abi(other, inference))
            await asyncio.sleep(0)
            render_finished.set()
            original, duplicate = await asyncio.gather(first, second)
            assert original.content["preview_id"] == "1" * 32
            assert duplicate.content["preview_id"] == "2" * 32
            assert original.content["coalesced"] is False
            assert duplicate.content["coalesced"] is True
            assert duplicate.content["timings_ms"]["render_and_tokenize"] == 123.4
            return duplicate

        result = asyncio.run(concurrent())
    else:
        result = asyncio.run(module.require_snapshot_abi(request, inference))
    assert result.status_code == code
    assert utility_calls == (
        [("qwen_check_cache_reuse", [1, 2, 3], salt, params)] if called else []
    )
    assert result.content.get("reason") == reason
