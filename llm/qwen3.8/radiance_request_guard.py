"""Reject stale Pi cache identities at HTTP admission, before engine submission."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
import uuid

from starlette.responses import JSONResponse

_cache_preview_job = None
_cache_preview_clients = 0
_MAX_PREVIEW_CLIENTS = 4
_MAX_PREVIEW_BODY = 8 * 1024 * 1024
_ENGINE_PREVIEW_STAGES = (
    "engine_total", "block_hashes", "local_lookup", "snapshot_inventory",
    "offload_lookup", "promotion_capacity", "without_disk_lookup", "local_fallback",
)


async def require_snapshot_abi(request, call_next):
    if request.method == "POST" and request.url.path == "/qwen/prepare-compaction":
        return await prepare_compaction_control(request)
    if request.method == "POST" and request.url.path == "/qwen/check-cache-reuse":
        return await check_cache_reuse_control(request)
    if request.method == "POST" and request.url.path == "/qwen-radiance/priority":
        return await priority_control(request)
    if request.method == "POST" and request.url.path in (
        "/v1/chat/completions",
        "/v1/completions",
    ):
        try:
            payload = await request.json()
        except (ValueError, UnicodeDecodeError):
            return await call_next(request)
        if isinstance(payload, dict):
            params = payload.get("kv_transfer_params")
            if isinstance(params, dict) and params.get("qwen_chat") is not None:
                expected = os.environ.get("QWEN_RADIANCE_CACHE_ABI")
                if not expected or params.get("qwen_snapshot_abi") != expected:
                    return JSONResponse(
                        status_code=409,
                        content={
                            "error": {
                                "message": (
                                    "Radiance was upgraded. Exit and resume this Pi chat with "
                                    "pi-remote-qwen-radiance so its cache controls use the new "
                                    "snapshot version. Your transcript is unchanged."
                                ),
                                "type": "stale_snapshot_client",
                                "code": "snapshot_abi_mismatch",
                            }
                        },
                    )
    return await call_next(request)


def _preview_elapsed(timings, stage, started):
    timings[stage] = round((time.monotonic_ns() - started) / 1e6, 3)


def _preview_response(payload, code, timings, preview_id, coalesced, include_timings):
    try:
        try:
            import qwen_radiance_request_timeline as timeline
        except ModuleNotFoundError as error:
            if error.name != "qwen_radiance_request_timeline":
                raise
            from qwen_r9700_lab import radiance_request_timeline as timeline
        timeline._api_recorder()
        now = time.monotonic_ns()
        request_id = hashlib.sha256(preview_id.encode()).hexdigest()
        for name, elapsed in timings.items():
            timeline._emit(
                "cache_preview_" + name,
                point_ns=now,
                request_id=request_id,
                cache_preview_ms=elapsed,
            )
    except Exception:  # noqa: BLE001, S110 - diagnostics never fail the preview
        pass
    return JSONResponse(
        {
            **payload,
            "timings_ms": timings,
            "preview_id": preview_id,
            "coalesced": coalesced,
        }
        if include_timings
        else payload,
        status_code=code,
    )


async def check_cache_reuse_control(request):
    """Inspect the exact supplied chat payload with no scheduler submission."""
    global _cache_preview_job, _cache_preview_clients
    for middleware in request.app.user_middleware:
        if middleware.cls.__name__ == "AuthenticationMiddleware":
            verifier = middleware.cls(app=None, **middleware.kwargs)
            if not verifier.verify_token(request.headers):
                return JSONResponse({"error": "Unauthorized"}, status_code=401)
    started = time.monotonic_ns()
    preview_id = request.headers.get("x-qwen-cache-preview-id", "")
    include_timings = (
        isinstance(preview_id, str)
        and re.fullmatch(r"[0-9a-f]{32}", preview_id) is not None
    )
    if not include_timings:
        preview_id = uuid.uuid4().hex
    timings = {}
    coalesced = False
    status = 200
    if _cache_preview_clients >= _MAX_PREVIEW_CLIENTS:
        payload = {"status": "unchecked", "reason": "preview_busy"}
    else:
        _cache_preview_clients += 1
        try:
            async with asyncio.timeout(6):
                raw = bytearray()
                async for chunk in request.stream():
                    if len(chunk) > _MAX_PREVIEW_BODY - len(raw):
                        raise ValueError("cache preview request too large")
                    raw.extend(chunk)
                _preview_elapsed(timings, "body", started)

                # Match exact bytes. Tool/schema key order can affect rendering.
                key = (id(request.app), hashlib.sha256(raw).digest())
                job = _cache_preview_job
                if job is not None and not job[1].done() and job[0] != key:
                    payload = {"status": "unchecked", "reason": "preview_busy"}
                else:
                    coalesced = job is not None and not job[1].done()
                    if not coalesced:
                        job = (
                            key,
                            asyncio.create_task(
                                _run_cache_reuse_control(request.app, raw, key)
                            ),
                        )
                        _cache_preview_job = job
                    # Disconnecting a Pi window leaves the shared work available
                    # to any other window with the same request.
                    payload, status, measured = await asyncio.shield(job[1])
                    timings.update(measured)
        except TimeoutError:
            payload = {"status": "unchecked", "reason": "preview_timeout"}
        except (ValueError, TypeError, UnicodeDecodeError):
            payload, status = {"error": "invalid cache preview request"}, 400
        finally:
            _cache_preview_clients -= 1
    _preview_elapsed(timings, "total", started)
    return _preview_response(
        payload, status, timings, preview_id, coalesced, include_timings
    )


async def _run_cache_reuse_control(app, raw, key):
    timings = {}
    try:
        async with asyncio.timeout(5.75):
            return await _render_cache_reuse_control(app, raw, key, timings)
    except TimeoutError:
        return {"status": "unchecked", "reason": "preview_timeout"}, 200, timings


async def _render_cache_reuse_control(app, raw, key, timings):
    started = time.monotonic_ns()
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict) or set(payload) - {
            "model",
            "messages",
            "tools",
            "chat_template_kwargs",
            "cache_salt",
            "kv_transfer_params",
        }:
            raise ValueError("unsupported cache preview parameters")
        params = payload.get("kv_transfer_params")
        if (
            not isinstance(params, dict)
            or not isinstance(params.get("qwen_chat"), dict)
            or set(params) - {"qwen_chat", "qwen_snapshot_abi"}
        ):
            raise ValueError("unsupported cache preview identity")
        abi = os.environ.get("QWEN_RADIANCE_CACHE_ABI")
        if not abi or params.get("qwen_snapshot_abi") != abi:
            return {"error": "cache preview ABI differs"}, 409, timings
        try:
            from qwen_radiance_cache import cache_salt
        except ModuleNotFoundError as error:
            if error.name != "qwen_radiance_cache":
                raise
            from qwen_r9700_lab.radiance_cache import cache_salt
        if payload.get("cache_salt") != cache_salt(params["qwen_chat"]):
            raise ValueError("cache preview salt differs")
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionRequest,
        )

        chat_request = ChatCompletionRequest.model_validate(
            {**payload, "stream": True, "add_special_tokens": False}
        )
    except (ValueError, TypeError, UnicodeDecodeError):
        return {"error": "invalid cache preview request"}, 400, timings
    finally:
        _preview_elapsed(timings, "validation", started)

    try:
        try:
            from qwen_radiance_token_continuation_runtime import prepare_cache_reuse
        except ModuleNotFoundError as error:
            if error.name != "qwen_radiance_token_continuation_runtime":
                raise
            from qwen_r9700_lab.radiance_token_continuation_runtime import (
                prepare_cache_reuse,
            )

        serving = app.state.openai_serving_chat
        if not serving.models.is_base_model(chat_request.model):
            return {"status": "unchecked", "reason": "unsupported_model"}, 200, timings

        started = time.monotonic_ns()
        try:
            tokens, still_current = await prepare_cache_reuse(
                serving,
                chat_request,
                cache_key=(abi, *key),
                timings=timings,
            )
        finally:
            _preview_elapsed(timings, "preparation", started)

        started = time.monotonic_ns()
        try:
            result = await asyncio.wait_for(
                app.state.engine_client.engine_core.call_utility_async(
                    "qwen_check_cache_reuse", tokens, chat_request.cache_salt, params
                ),
                timeout=5,
            )
        finally:
            _preview_elapsed(timings, "scheduler_rpc", started)
        result = dict(result)
        measured = result.pop("_timings_ms", {})
        for name in _ENGINE_PREVIEW_STAGES:
            elapsed = measured.get(name)
            if (
                type(elapsed) in (int, float)
                and math.isfinite(elapsed)
                and 0 <= elapsed <= 60_000
            ):
                timings[name] = elapsed
        started = time.monotonic_ns()
        try:
            if result.get("status") == "checked" and not still_current():
                return (
                    {"status": "unchecked", "reason": "continuation_changed"},
                    200,
                    timings,
                )
        finally:
            timings["journal_revalidate"] = round(
                timings.get("journal_revalidate", 0)
                + (time.monotonic_ns() - started) / 1e6,
                3,
            )
    except Exception:  # noqa: BLE001 - keep private rendering errors out of HTTP responses.
        return {"status": "unchecked", "reason": "preview_unavailable"}, 200, timings
    return result, 200, timings


async def prepare_compaction_control(request):
    """CPU-only checkpoint preparation with the configured API authentication.

    User middleware runs outside vLLM's authentication middleware, and this
    control path is outside /v1. Therefore authentication must happen here too,
    before accepting a body or opening a generated-token journal.
    """
    try:
        for middleware in request.app.user_middleware:
            if middleware.cls.__name__ == "AuthenticationMiddleware":
                verifier = middleware.cls(app=None, **middleware.kwargs)
                if not verifier.verify_token(request.headers):
                    return JSONResponse({"error": "Unauthorized"}, status_code=401)
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > 8 * 1024 * 1024:
                raise ValueError("compaction preparation request too large")
        value = json.loads(raw)
        allowed = {
            "model",
            "messages",
            "tools",
            "chat_template_kwargs",
            "cache_salt",
            "kv_transfer_params",
            "instruction",
            "context_window",
        }
        if not isinstance(value, dict) or set(value) - allowed:
            raise ValueError("invalid compaction preparation request")
        params = value.get("kv_transfer_params")
        if not isinstance(params, dict) or not isinstance(
            params.get("qwen_chat"), dict
        ):
            raise TypeError("compaction cache identity is missing")
        expected = os.environ.get("QWEN_RADIANCE_CACHE_ABI")
        if not expected or params.get("qwen_snapshot_abi") != expected:
            return JSONResponse(
                {"error": "compaction snapshot ABI differs"}, status_code=409
            )
        try:
            from qwen_radiance_cache import cache_salt
        except ModuleNotFoundError as error:
            if error.name != "qwen_radiance_cache":
                raise
            from qwen_r9700_lab.radiance_cache import cache_salt
        if value.get("cache_salt") != cache_salt(params["qwen_chat"]):
            raise ValueError("compaction cache salt differs")
        instruction = value.pop("instruction")
        capacity = value.pop("context_window")
        from vllm.entrypoints.openai.chat_completion.protocol import (
            ChatCompletionRequest,
        )

        chat_request = ChatCompletionRequest.model_validate(
            {
                **value,
                "stream": True,
                "add_special_tokens": False,
            }
        )
    except (ValueError, TypeError, KeyError, UnicodeDecodeError):
        return JSONResponse(
            {"error": "invalid compaction preparation request"}, status_code=400
        )
    try:
        try:
            from qwen_radiance_token_continuation_runtime import prepare_compaction
        except ModuleNotFoundError as error:
            if error.name != "qwen_radiance_token_continuation_runtime":
                raise
            from qwen_r9700_lab.radiance_token_continuation_runtime import (
                prepare_compaction,
            )
        result = await prepare_compaction(
            request.app.state.openai_serving_chat, chat_request, instruction, capacity
        )
    except ValueError:
        return JSONResponse(
            {"error": "checkpoint prefix could not be prepared safely"}, status_code=409
        )
    except Exception:  # noqa: BLE001 - keep private rendering errors out of HTTP responses.
        return JSONResponse(
            {"error": "compaction preparation is unavailable"}, status_code=503
        )
    return JSONResponse(result)


async def priority_control(request):
    """Small control-plane IPC, independently serviceable during an SSE response."""
    from qwen_radiance_fair_scheduler import AnswerPriorities

    try:
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > 4096:
                raise ValueError("priority request too large")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("invalid priority request")
        value = dict(value)
        abi = value.pop("abi", None)
        if (
            not os.environ.get("QWEN_RADIANCE_CACHE_ABI")
            or abi != os.environ["QWEN_RADIANCE_CACHE_ABI"]
        ):
            return JSONResponse(
                {
                    "error": "Priority control requires the current Radiance connection; exit and resume Pi."
                },
                status_code=409,
            )
        AnswerPriorities.validate(value)
    except (ValueError, TypeError, UnicodeDecodeError):
        return JSONResponse({"error": "invalid priority request"}, status_code=400)
    try:
        result = await asyncio.wait_for(
            request.app.state.engine_client.engine_core.call_utility_async(
                "qwen_answer_priority", value
            ),
            timeout=5,
        )
    except ValueError as error:
        return JSONResponse({"error": str(error)}, status_code=409)
    except Exception:
        return JSONResponse(
            {
                "error": "Priority was not confirmed; the scheduler is unavailable or needs the priority update."
            },
            status_code=503,
        )
    if result.get("applied") is False:
        return JSONResponse(result, status_code=409)
    return JSONResponse(result)
