"""Content-free request boundaries, including the work before engine admission.

The ASGI observer does not decode a body or inspect a streamed response. Timing
hooks retain opaque identifier hashes and output-field presence. Tool previews
are ephemeral parser-side display data and are never added to telemetry.
All timings are host monotonic clocks; no GPU wait is added.
"""

from __future__ import annotations

import contextvars
import functools
import hashlib
import json
import os
import re
import stat
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

try:
    import qwen_radiance_cache_telemetry as telemetry
except ModuleNotFoundError as error:
    if error.name != "qwen_radiance_cache_telemetry":
        raise
    from qwen_r9700_lab import radiance_cache_telemetry as telemetry


_request = contextvars.ContextVar("qwen_request_timeline", default=None)
_READY_HEADER = b"x-qwen-verify-readiness"


async def _models_readiness(scope):
    from fastapi import Request
    from vllm.entrypoints.serve.instrumentator.health import health

    return (await health(Request(scope))).status_code


_api_recorder_pid = None
_worker_recorder_pid = None


def _failed_diagnostic():
    recorder = getattr(telemetry, "_recorder", None)
    if recorder is not None:
        recorder.dropped += 1


def _hash(value):
    try:
        return (
            hashlib.sha256(value.encode()).hexdigest()
            if isinstance(value, str)
            else None
        )
    except UnicodeError:
        return None


def _client_attempt_id(scope):
    """Accept one opaque client timing header without changing admission."""
    attempt = None
    for name, value in scope.get("headers", ()):
        if name.lower() != b"x-qwen-timing-id":
            continue
        if attempt is not None or not re.fullmatch(rb"[0-9a-f]{32}", value):
            return None
        attempt = value
    return hashlib.sha256(attempt).hexdigest() if attempt is not None else None


def _context():
    state = _request.get()
    return dict(state["identities"]) if state is not None else {}


def _emit(stage, started=None, *, point_ns=None, **values):
    """Diagnostics must not affect cancellation, admission or output delivery."""
    try:
        now = time.monotonic_ns() if point_ns is None else point_ns
        telemetry.emit_at(
            stage, now if started is None else started, now, **_context(), **values
        )
    except Exception:  # noqa: BLE001 - optional diagnostics are not serving logic
        _failed_diagnostic()


def _api_recorder():
    global _api_recorder_pid
    if _api_recorder_pid == os.getpid():
        return
    # The API and EngineCore are separate processes. Never rotate or replace
    # the scheduler's recorder or health files from an API writer.
    base = os.environ.get("QWEN_REQUEST_TIMELINE_STATUS", telemetry.DEFAULT_STATUS)
    try:
        _retire_api_recorders(base)
    except OSError:
        pass
    recorder = telemetry.configure(f"{base}-api-{os.getpid()}")
    _api_recorder_pid = os.getpid()
    if recorder is not None:
        recorder.source_hashes["request_timeline"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
        _emit("api_recorder_started")


def _retire_api_recorders(base):
    """Keep live API writers and two previous dead-PID diagnostic sets."""
    prefix = Path(base)
    pattern = re.compile(
        re.escape(prefix.name)
        + r"-api-([0-9]+)-cache-jobs(?:\.jsonl(?:\.1)?|-health\.json)\Z"
    )
    dead = {}
    for path in prefix.parent.glob(prefix.name + "-api-*-cache-jobs*"):
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            continue
        pid = int(match[1])
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            rows = dead.setdefault(pid, [])
            rows.append((info.st_mtime_ns, path))
        except PermissionError:
            continue
    ordered = sorted(
        dead.values(), key=lambda rows: max(row[0] for row in rows), reverse=True
    )
    for rows in ordered[2:]:
        for _, path in rows:
            # Recheck each entry; never unlink a symlink substituted meanwhile.
            if stat.S_ISREG(path.lstat().st_mode):
                path.unlink()


@contextmanager
def span(stage):
    started = time.monotonic_ns()
    success = False
    try:
        yield
        success = True
    finally:
        _emit(stage, started, success=success)


def api_render():
    return span("api_render")


def _prefix(method, *args, **kwargs):
    try:
        try:
            import qwen_radiance_prefix_runtime as runtime
        except ModuleNotFoundError as error:
            if error.name != "qwen_radiance_prefix_runtime":
                raise
            from qwen_r9700_lab import radiance_prefix_runtime as runtime
        return getattr(runtime, method)(_request.get(), *args, **kwargs)
    except Exception:  # noqa: BLE001 - optional diagnostics never change inference
        _failed_diagnostic()
        return None


def _continuation(method, *args):
    """Independent serving contract; diagnostics may be entirely disabled."""
    try:
        try:
            import qwen_radiance_token_continuation_runtime as runtime
        except ModuleNotFoundError as error:
            if error.name != "qwen_radiance_token_continuation_runtime":
                raise
            from qwen_r9700_lab import radiance_token_continuation_runtime as runtime
        return getattr(runtime, method)(_request.get(), *args)
    except Exception:  # noqa: BLE001 - unavailable adapter retains canonical input
        state = _request.get() or {}
        if (
            method in ("rendered", "input_processor")
            and state.get("token_continuation", {}).get("incremental_prompt")
            is not None
        ):
            raise ValueError(
                "incremental prompt admission is no longer valid"
            ) from None
        # No request is mutated by this adapter. An unavailable journal retains
        # the canonical prompt and the existing exact cache validation path.
        _failed_diagnostic()
        return None


def prefix_begin(request, tokenizer, config):
    configuration = {
        "template_kwargs": config,
        "request_template": getattr(request, "chat_template", None),
        "model": getattr(request, "model", None),
        "tools": getattr(request, "tools", None),
        "tokenizer_class": type(tokenizer).__qualname__,
        "tokenizer_name": getattr(tokenizer, "name_or_path", None),
    }
    _continuation("begin", request, tokenizer, configuration)
    return _prefix("begin", request, tokenizer, configuration)


def prefix_rendered(serving, engine_inputs):
    turn = (_request.get() or {}).get("token_continuation", {})
    if turn.get("incremental_prompt") is not None:
        _prefix("call", "prompt_construction", "incremental_generated_tokens")
    _prefix("rendered", serving, engine_inputs)
    admitted = _continuation("rendered", serving, engine_inputs)
    if admitted is None:
        admitted = engine_inputs
    if admitted is not engine_inputs:
        _prefix(
            "call",
            "admitted_prompt",
            serving._extract_prompt_components(admitted[0]).token_ids,
        )
    return admitted


def prefix_full_choices(choices):
    _continuation("full_choices", choices)
    return _prefix("full_choices", choices)


def tool_prefill_breakdown(prompt_tokens, cached_tokens):
    """Return per-tool counts for the admitted prompt and observed cache hit."""
    return _continuation("tool_prefill_usage", prompt_tokens, cached_tokens)


def tool_prefill_usage(usage, cached_tokens):
    """Attach optional per-tool counts to the final streaming usage report."""
    if usage is not None:
        breakdown = tool_prefill_breakdown(usage.prompt_tokens, cached_tokens)
        if breakdown is not None:
            usage.qwen_tool_prefill = breakdown


class GeneratedBlockUsage:
    """Verify semantic counts against the raw Qwen3 wrapper-token boundaries."""

    def __init__(self, terminals):
        self.terminals = terminals
        self.raw_kind = None
        self.raw_counts = {"reasoning": 0, "text": 0}
        self.semantic_counts = {"reasoning": 0, "text": 0}
        self.undecoded_counts = {"reasoning": 0, "text": 0}
        self.reasoning_handoff_tokens = 0
        self._text_prefix_matches = True
        self.raw_closed = set()
        self.semantic_closed = set()
        self.visible = set()
        self.ambiguous = set()
        self._reported = {}
        self.published = []

    def observe_events(self, kind, events):
        if self.raw_kind is None:
            self.raw_kind = kind
        chunk, close = (
            ("REASONING_CHUNK", "REASONING_END")
            if kind == "reasoning"
            else ("TEXT_CHUNK", "TOOL_CALL_START")
        )
        for event in events:
            name = event.type.name
            if name == chunk:
                if kind in self.semantic_closed and (event.value or event.token_count):
                    self.ambiguous.add(kind)
                self.semantic_counts[kind] += event.token_count
            elif name == close:
                self.semantic_closed.add(kind)
            elif kind == "reasoning" and name == "TEXT_CHUNK":
                self.reasoning_handoff_tokens += event.token_count

    def _observe_ids(self, token_ids, delta_text):
        if not delta_text and self.raw_kind != "tool" and not any(
            token_id in self.terminals for token_id in token_ids
        ):
            # The detokenizer can withhold a partial UTF-8 character. The raw
            # IDs still belong to this phase, even if the lexer sees no text.
            self.undecoded_counts[self.raw_kind] += len(token_ids)
        for token_id in token_ids:
            terminal = self.terminals.get(token_id)
            kind = self.raw_kind
            if terminal is None:
                if kind != "tool":
                    self.raw_counts[kind] += 1
            elif terminal == "THINK_END" and kind == "reasoning":
                self.raw_closed.add(kind)
                self.raw_kind = "text"
            elif terminal == "TOOL_START" and kind != "tool":
                self.raw_closed.add(kind)
                self.raw_kind = "tool"
            elif terminal == "TOOL_END" and kind == "tool":
                self.raw_kind = "text"
            elif (
                terminal == "THINK_START" and kind == "text"
                or terminal == "TOOL_END" and kind != "tool"
            ):
                self.ambiguous.add(kind)

    def _matches_terminal_text(self, previous_kind, delta, token_ids, delta_text):
        if (
            not token_ids
            or self.terminals.get(token_ids[-1]) != "__DROP__"
            or self.raw_kind != "text"
            or not delta.content
        ):
            return False
        # vLLM keeps the last stop ID but withholds its decoded text. An
        # absent DROP anchor can leave both parser adapters' text counts at
        # zero. Verify that the visible delta is the whole raw text region.
        terminals = [
            terminal for token_id in token_ids[:-1]
            if (terminal := self.terminals.get(token_id)) is not None
        ]
        if previous_kind == "text" and not terminals:
            return delta.content == delta_text
        if previous_kind == "reasoning" and terminals == ["THINK_END"]:
            prefix, marker, answer = delta_text.partition("</think>")
            return bool(
                marker and prefix == (delta.reasoning or "")
                and answer == delta.content and marker not in answer
            )
        return False

    def publish(self, delta, token_ids, delta_text, *, finished, stopped=False):
        if self.raw_kind is None:
            return None
        previous_kind = self.raw_kind
        previous_text_matches = self._text_prefix_matches
        self._observe_ids(token_ids, delta_text)
        plain_answer = "text" not in self.raw_closed and "text" not in self.semantic_closed
        text_missing = self.raw_counts["text"] - self.semantic_counts["text"]
        self._text_prefix_matches = 0 <= text_missing <= self.undecoded_counts["text"]
        if finished:
            self.raw_closed.update(self.raw_counts)
            self.semantic_closed.update(self.semantic_counts)
        if delta.reasoning:
            self.visible.add("reasoning")
        if delta.content:
            self.visible.add("text")

        changed = False
        for kind in self.raw_counts:
            if kind not in self.visible or kind not in self.semantic_closed:
                continue
            count = self.raw_counts[kind]
            missing = count - self.semantic_counts[kind]
            matches = 0 <= missing <= self.undecoded_counts[kind]
            if kind == "text" and finished and plain_answer and not matches:
                # A terminal frame can pass the post-reasoning text through
                # the first parser's flush without IDs in the tool adapter.
                matches = missing == count == self.reasoning_handoff_tokens
                if not matches and stopped and previous_text_matches and missing > 0:
                    matches = self._matches_terminal_text(previous_kind, delta, token_ids, delta_text)
            exact = (
                count > 0
                and kind in self.raw_closed
                and kind not in self.ambiguous
                and matches
            )
            tokens = count if exact else None
            if kind not in self._reported or self._reported[kind] != tokens:
                self._reported[kind] = tokens
                changed = True
        if not changed:
            return None
        self.published = [
            {"kind": kind, "tokens": self._reported[kind]}
            for kind in self.raw_counts
            if kind in self._reported
        ]
        return self.published


def generated_block_usage(parser, request):
    """Enable numeric receipts for the pinned Qwen3 reasoning/tool adapters."""
    if not request.include_reasoning or request.stop:
        return None
    reasoning_adapter = getattr(parser, "reasoning_parser", None)
    tool_adapter = getattr(parser, "tool_parser", None)
    reasoning = getattr(getattr(reasoning_adapter, "_parser_engine", None), "_engine", None)
    tool = getattr(getattr(tool_adapter, "_parser_engine", None), "_engine", None)
    if reasoning is None or tool is None or reasoning is tool:
        return None
    if reasoning.config.name != "qwen3" or tool.config.name != "qwen3":
        return None
    terminals = reasoning._resolved_token_ids
    required = {"THINK_START", "THINK_END", "TOOL_START", "TOOL_END"}
    actual = set(terminals.values())
    if not required <= actual <= (required | {"__DROP__"}) or tool._resolved_token_ids != terminals:
        return None

    tracker = GeneratedBlockUsage(terminals)
    reasoning._qwen_generated_blocks = tracker
    reasoning._qwen_generated_block_kind = "reasoning"
    tool._qwen_generated_blocks = tracker
    tool._qwen_generated_block_kind = "text"
    return tracker


_TOOL_PREVIEW_CHARACTERS = 512
_TOOL_PREVIEW_CALLS = 16
_TOOL_PREVIEW_KEY_CHARACTERS = 128


class _ToolPreviewSlot:
    def __init__(self, name):
        self.name = name
        self.parameter = ""
        self.field = None
        self.prefix = ""
        self.value = ""


class ToolArgumentPreviews:
    """Bounded provisional previews of values the canonical XML parser buffers."""

    def __init__(self, fields_by_tool):
        self.fields_by_tool = fields_by_tool
        self._slots = {}
        self._pending = {}
        self._published = set()

    def _clear(self, index, name):
        if index in self._published:
            self._pending[index] = {"index": index, "name": name, "text": ""}
        else:
            self._pending.pop(index, None)

    def observe(self, index, name, fragment, committed):
        fields = self.fields_by_tool.get(name)
        if not fields or not 0 <= index < _TOOL_PREVIEW_CALLS:
            return
        slot = self._slots.get(index)
        # The XML lexer emits complete marker events. A parameter name can
        # still straddle arbitrarily many subsequent text events.
        if fragment == "<parameter=":
            self._clear(index, name)
            self._slots[index] = _ToolPreviewSlot(name)
            return
        if slot is None or slot.name != name:
            return
        if fragment == "</parameter>":
            # Keep the last preview until canonical data or the end of the
            # call arrives. The parser can still buffer a closed last field.
            slot.parameter = slot.field = None
            return
        start = 0
        if slot.parameter is not None:
            limit = _TOOL_PREVIEW_KEY_CHARACTERS - len(slot.parameter)
            close = fragment.find(">", 0, limit + 1)
            if close < 0 and len(fragment) > limit:
                slot.parameter = None
                return
            if close < 0:
                slot.parameter += fragment
                return
            slot.parameter += fragment[:close]
            start = close + 1
            if slot.parameter in fields:
                slot.field = slot.parameter
                field = json.dumps(slot.field, ensure_ascii=False) + ": "
                # Preserve already emitted fields when there is room for a
                # useful preview. Never copy a large existing argument.
                slot.prefix = (
                    committed
                    if len(committed) < _TOOL_PREVIEW_CHARACTERS // 2
                    and committed.endswith(field)
                    else "{" + field
                )
            slot.parameter = None
        if slot.field is None:
            return
        remaining = _TOOL_PREVIEW_CHARACTERS - len(slot.prefix) - len(slot.value)
        if remaining <= 0 or start >= len(fragment):
            return
        if not slot.value:
            while start < len(fragment) and fragment[start] in " \t\r\n":
                start += 1
            if start == len(fragment):
                return
            if fragment[start] not in fields[slot.field]:
                slot.field = None
                return
        slot.value += fragment[start : start + remaining]
        self._pending[index] = {
            "index": index, "name": name, "text": slot.prefix + slot.value
        }

    def close(self, index):
        slot = self._slots.pop(index, None)
        if slot is not None:
            self._clear(index, slot.name)

    def publish(self):
        if not self._pending:
            return None
        rows = list(self._pending.values())
        self._pending.clear()
        for row in rows:
            if row["text"]:
                self._published.add(row["index"])
            else:
                self._published.discard(row["index"])
        return rows


def tool_argument_preview_usage(parser, request):
    """Attach ephemeral tool previews only to the pinned Qwen3 XML parser."""
    adapter = getattr(parser, "tool_parser", None)
    tool = getattr(adapter, "_parser_engine", None)
    if getattr(getattr(tool, "parser_engine_config", None), "name", None) != "qwen3":
        return None
    fields_by_tool = {}
    for spec in request.tools or ():
        function = getattr(spec, "function", None)
        parameters = getattr(function, "parameters", None)
        properties = parameters.get("properties") if isinstance(parameters, dict) else None
        if not isinstance(properties, dict):
            continue
        fields = {}
        for name, schema in properties.items():
            kind = schema.get("type") if isinstance(schema, dict) else None
            kinds = kind if isinstance(kind, list) else (kind,)
            openers = ("[" if "array" in kinds else "") + ("{" if "object" in kinds else "")
            if openers:
                fields[name] = openers
        if fields:
            fields_by_tool[function.name] = fields
    if not fields_by_tool:
        return None
    tracker = ToolArgumentPreviews(fields_by_tool)
    tool._qwen_tool_argument_previews = tracker
    return tracker


def prefix_render_params(conversation, kwargs):
    _continuation("render_params", conversation, kwargs)
    return _prefix("render_params", conversation, kwargs)


def prefix_tokenize(
    tokenizer,
    conversation,
    tools,
    template,
    resolved_kwargs,
    tokenize,
    return_assistant_tokens_mask,
    *,
    continuation=None,
):
    if return_assistant_tokens_mask or (
        tokenize is not True
        and not (
            tokenize is False
            and getattr(continuation, "_coherence_text_to_tokens", False)
        )
    ):
        return None
    try:
        args = (tokenizer, conversation, tools, template, resolved_kwargs)
        if callable(continuation):
            return continuation(*args)
        return _continuation("encode_prompt", *args)
    except Exception:  # noqa: BLE001 - callback has not supplied any prompt IDs
        _failed_diagnostic()
        return None


def prefix_template(template, kwargs):
    authenticate = kwargs.pop("_coherence_token_template", None)
    if callable(authenticate):
        try:
            authenticate(template)
        except Exception:  # noqa: BLE001 - unavailable authentication keeps canonical input
            _failed_diagnostic()
    else:
        _continuation("template", template)
    try:
        try:
            import qwen_radiance_prefix_runtime as runtime
        except ModuleNotFoundError as error:
            if error.name != "qwen_radiance_prefix_runtime":
                raise
            from qwen_r9700_lab import radiance_prefix_runtime as runtime
        return runtime.instrument_template(template, kwargs)
    except Exception:  # noqa: BLE001 - retain the original numerical prompt
        _failed_diagnostic()
        kwargs.pop("_coherence_prefix_trace", None)
        kwargs.pop("_coherence_prefix_support", None)
        return template


def bind_external(request_id):
    state = _request.get()
    value = _hash(request_id)
    if state is not None and value is not None:
        state["identities"]["external_request_id"] = value
        _emit("external_id_bridge")


def internal_id_bridge(request):
    state = _request.get()
    if state is None:
        return
    external = _hash(getattr(request, "external_req_id", None))
    internal = _hash(getattr(request, "request_id", None))
    if external is not None:
        state["identities"]["external_request_id"] = external
    if internal is not None:
        state["identities"]["request_id"] = internal
    _emit("internal_id_bridge")
    _continuation("input_processor", getattr(request, "prompt_token_ids", None))
    _prefix("call", "input_processor", getattr(request, "prompt_token_ids", None))


def _once(stage):
    state = _request.get()
    if state is None or stage in state["observed"]:
        return False
    state["observed"].add(stage)
    return True


def first_engine_output(output):
    state = _request.get()
    _continuation("output", output)
    _prefix("output", output)
    if state is None or "first_engine_output" in state["observed"]:
        return
    # CPU token-list lengths are the boundary, never the token values/text.
    if any(
        len(getattr(row, "token_ids", ())) for row in getattr(output, "outputs", ())
    ) and _once("first_engine_output"):
        _emit("first_engine_output")


def first_api_content(delta):
    state = _request.get()
    _continuation("delivered", delta)
    _prefix("call", "delivered_delta", delta)
    if state is None or "first_api_content" in state["observed"]:
        return
    # Empty role/usage chunks are protocol activity, not generated content.
    if (
        delta is not None
        and any(
            bool(getattr(delta, field, None))
            for field in ("content", "reasoning", "tool_calls")
        )
        and _once("first_api_content")
    ):
        _emit("first_api_content")


def model_warmup(function):
    """Capture base GPUWorker warmup before readiness, including deferred work."""

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        global _worker_recorder_pid
        if _worker_recorder_pid != os.getpid():
            try:
                recorder = telemetry.configure()
                _worker_recorder_pid = os.getpid()
                if recorder is not None:
                    recorder.source_hashes["request_timeline"] = hashlib.sha256(
                        Path(__file__).read_bytes()
                    ).hexdigest()
                    _emit("request_recorder_start")
            except Exception:  # noqa: BLE001 - diagnostics cannot abort startup
                _failed_diagnostic()
        with span("model_warmup"):
            return function(*args, **kwargs)

    return wrapped


class RequestTimelineMiddleware:
    """Observe ASGI transport milestones without buffering or parsing bodies."""

    def __init__(self, app):
        self.app = app
        # ASGI builds middleware before its lifespan/readiness handshake. Start
        # the observer here so the first HTTP arrival belongs to an established
        # recorder lifecycle, rather than creating that lifecycle mid-request.
        try:
            _api_recorder()
        except Exception:  # noqa: BLE001 - diagnostics cannot prevent startup
            _failed_diagnostic()

    async def __call__(self, scope, receive, send):
        entered = time.monotonic_ns()
        if (
            scope.get("type") == "http"
            and scope.get("method") == "GET"
            and scope.get("path") == "/v1/models"
            and (_READY_HEADER, b"1") in scope.get("headers", ())
        ):
            # Preserve the model route's authentication and response. Only a
            # successful model response can attest that the engine is healthy.
            rejected = False

            async def send_ready_models(message):
                nonlocal rejected
                if (
                    message["type"] == "http.response.start"
                    and message["status"] == 200
                ):
                    status = await _models_readiness(scope)
                    if status != 200:
                        rejected = True
                        await send(
                            {
                                "type": "http.response.start",
                                "status": status,
                                "headers": [],
                            }
                        )
                        await send({"type": "http.response.body", "body": b""})
                        return
                    message = {
                        **message,
                        "headers": [*message.get("headers", ()), (_READY_HEADER, b"1")],
                    }
                if not rejected:
                    await send(message)

            return await self.app(scope, receive, send_ready_models)
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") not in ("/v1/chat/completions", "/v1/completions")
        ):
            return await self.app(scope, receive, send)
        try:
            _api_recorder()
        except Exception:  # noqa: BLE001 - logging failure cannot reject inference
            _failed_diagnostic()
        state = {
            "identities": {"http_request_id": _hash(uuid.uuid4().hex)},
            "observed": set(),
        }
        token = _request.set(state)
        # Only the HTTP arrival bridges the independently generated client
        # attempt to this server request. The digest never affects serving.
        attempt = _client_attempt_id(scope)
        bridge = {"client_attempt_id": attempt} if attempt is not None else {}
        _emit("http_request", point_ns=entered, **bridge)
        body_started = None
        body_complete = False
        stream_complete = False
        normal_return = False

        async def observed_receive():
            nonlocal body_started, body_complete
            if body_started is None:
                body_started = time.monotonic_ns()
            message = await receive()
            if (
                message.get("type") == "http.request"
                and not message.get("more_body", False)
                and not body_complete
            ):
                body_complete = True
                _emit("http_body_receive", body_started, success=True)
            return message

        async def observed_send(message):
            nonlocal stream_complete
            await send(message)
            kind = message.get("type")
            if kind == "http.response.start":
                status = message.get("status")
                _emit(
                    "http_headers",
                    **({"status_code": status} if type(status) is int else {}),
                )
            elif kind == "http.response.body":
                if message.get("body") and _once("http_first_body"):
                    _emit("http_first_body")
                if not message.get("more_body", False):
                    stream_complete = True

        try:
            await self.app(scope, observed_receive, observed_send)
            normal_return = True
        finally:
            if body_started is not None and not body_complete:
                _emit("http_body_receive", body_started, success=False)
            _emit("http_end", success=stream_complete and normal_return)
            _continuation("finish", stream_complete and normal_return)
            _prefix("finish", stream_complete and normal_return)
            _request.reset(token)
