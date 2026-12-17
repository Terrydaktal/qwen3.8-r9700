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

try:
    from qwen_radiance_admission import wrap_admission
except ModuleNotFoundError as error:
    if error.name != "qwen_radiance_admission":
        raise
    from qwen_r9700_lab.radiance_admission import wrap_admission

_request = contextvars.ContextVar("qwen_request_timeline", default=None)
_READY_HEADER = b"x-qwen-verify-readiness"
_REQUEST_PHASE_SCHEMA = "urn:qwen-r9700:request-phases:v2"
_REQUEST_PHASE_LIMIT = 65_536
_clock_identity = (None, None)


def _clock_id():
    """Identify a serving process's host monotonic clock across responses."""
    global _clock_identity
    pid = os.getpid()
    if _clock_identity[0] != pid:
        _clock_identity = (pid, uuid.uuid4().hex)
    return _clock_identity[1]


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


def _read_completed_prefill(request_id, prompt_tokens):
    base = os.environ.get("QWEN_ROUND_EVENT_STATUS_PATH", telemetry.DEFAULT_STATUS)
    try:
        fd = os.open(f"{base}-phases.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            meta = os.fstat(stream.fileno())
            if not stat.S_ISREG(meta.st_mode) or meta.st_size > _REQUEST_PHASE_LIMIT:
                return None
            data = stream.read(_REQUEST_PHASE_LIMIT + 1)
        if len(data) > _REQUEST_PHASE_LIMIT:
            return None
        status = json.loads(data)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(status, dict) or status.get("schema") != _REQUEST_PHASE_SCHEMA:
        return None
    updated_at = status.get("updated_at")
    now = time.time()
    if type(updated_at) not in (int, float) or not now - 30 <= updated_at <= now + 5:
        return None

    # The scheduler publishes the transition to generate before returning the
    # first output. A one-step response can already be in the completed rows.
    for key, phase in (("requests", "generate"), ("recent", "complete")):
        rows = status.get(key)
        if not isinstance(rows, list):
            continue
        for row in rows:
            if (
                not isinstance(row, dict)
                or row.get("request_id") != request_id
                or row.get("phase") != phase
                or type(row.get("input_tokens")) is not int
                or row["input_tokens"] != prompt_tokens
            ):
                continue
            first_token_ms = row.get("first_token_ms")
            timings = row.get("timings_ms")
            if (
                not isinstance(timings, dict)
                or type(first_token_ms) not in (int, float)
                or not 0 <= first_token_ms <= 2**53 - 1
            ):
                continue
            prefill_ms = timings.get("prefill")
            # Published phase totals are rounded to a microsecond.
            if type(prefill_ms) in (int, float) and 0 <= prefill_ms <= first_token_ms + 0.001:
                started = row.get("prefill_started_ms")
                if type(started) not in (int, float) or not 0 <= started <= time.monotonic() * 1000:
                    started = None
                return prefill_ms, started
    return None


def _with_prefill_timing(
    breakdown, prompt_tokens, cached_tokens, *, include_start=False
):
    state = _request.get()
    if breakdown is None or state is None or cached_tokens >= prompt_tokens:
        return breakdown
    request_id = state["identities"].get("request_id")
    if not request_id:
        return breakdown
    # Both receipt kinds and final usage can follow the same initial role
    # frame. Read the atomic scheduler snapshot once for this request.
    if "prefill_timing" not in state:
        state["prefill_timing"] = (
            request_id,
            prompt_tokens,
            _read_completed_prefill(request_id, prompt_tokens),
        )
    observed_id, observed_tokens, timing = state["prefill_timing"]
    if (observed_id, observed_tokens) != (request_id, prompt_tokens) or timing is None:
        return breakdown
    duration, started = timing
    timing = {"prefill_ms": duration}
    if include_start and started is not None:
        timing.update(prefill_started_ms=started, clock_id=_clock_id())
    return {**breakdown, **timing}


def tool_prefill_breakdown(prompt_tokens, cached_tokens):
    """Return per-tool counts for the admitted prompt and observed cache hit."""
    return _with_prefill_timing(
        _continuation("tool_prefill_usage", prompt_tokens, cached_tokens),
        prompt_tokens,
        cached_tokens,
        include_start=True,
    )


def tool_prefill_usage(usage, cached_tokens):
    """Attach optional per-tool counts to the final streaming usage report."""
    if usage is not None:
        breakdown = tool_prefill_breakdown(usage.prompt_tokens, cached_tokens)
        if breakdown is not None:
            usage.qwen_tool_prefill = breakdown


def query_prefill_breakdown(prompt_tokens, cached_tokens):
    """Return uncached content token counts for verified trailing user messages."""
    return _with_prefill_timing(
        _continuation("query_prefill_usage", prompt_tokens, cached_tokens),
        prompt_tokens,
        cached_tokens,
    )


_GENERATED_TOOL_CALLS = 128
_GENERATED_TEXT_COMPARISON_CHARS = 4096


class GeneratedBlockUsage:
    """Verify semantic counts against the raw Qwen3 wrapper-token boundaries."""

    def __init__(self, terminals, *, json_tools=False):
        self.terminals = terminals
        self.json_tools = json_tools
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
        self._tool_tokens = []
        self._tool_starts = 0
        self._confirmed_tool_ends = set()
        self._visible_tools = set()
        self._pending_tool_receipts = set()
        self._reported_tools = {}
        self._tools_ambiguous = False
        self._tool_batch_started_ms = None
        self._stopped = False
        self._raw_json_text_closed = False
        self._raw_json_text = ""
        self._visible_json_text = ""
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
                if kind == "text":
                    self._observe_tool_start(event.tool_index, event.value)
            elif kind == "reasoning" and name == "TEXT_CHUNK":
                self.reasoning_handoff_tokens += event.token_count
            elif kind == "text" and name == "TOOL_CALL_END" and event.value == "</function>":
                self._observe_tool_end(event.tool_index)
            elif kind == "text" and name == "ARG_VALUE_CHUNK" and "</tool_call>" in event.value:
                # A literal closer inside an argument is not a raw boundary.
                self._tools_ambiguous = True

    def _observe_tool_start(self, index, marker):
        # The lexer can recover XML without the outer wrapper. Such calls do
        # not have a raw token boundary that can be matched to the API index.
        if (
            marker != "<tool_call>"
            or index != self._tool_starts
            or self._tool_starts >= _GENERATED_TOOL_CALLS
        ):
            self._tools_ambiguous = True
            return
        self._tool_starts += 1

    def _observe_tool_end(self, index):
        if 0 <= index < self._tool_starts:
            self._confirmed_tool_ends.add(index)
        else:
            self._tools_ambiguous = True

    def observe_json_tool_start(self, index):
        self.semantic_closed.add("text")
        self._observe_tool_start(index, "<tool_call>")

    def observe_json_tool_end(self, index):
        self._observe_tool_end(index)

    def invalidate_json_tool_boundaries(self):
        self._tools_ambiguous = True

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
                if kind == "tool":
                    if not self._tools_ambiguous:
                        self._tool_tokens[-1] += 1
                else:
                    self.raw_counts[kind] += 1
            elif terminal == "THINK_END" and kind == "reasoning":
                self.raw_closed.add(kind)
                self.raw_kind = "text"
            elif terminal == "TOOL_START" and kind != "tool":
                self.raw_closed.add(kind)
                self.raw_kind = "tool"
                if len(self._tool_tokens) == _GENERATED_TOOL_CALLS:
                    self._tools_ambiguous = True
                elif not self._tools_ambiguous:
                    if not self._tool_tokens:
                        self._tool_batch_started_ms = time.monotonic() * 1000
                    self._tool_tokens.append(0)
            elif terminal == "TOOL_END" and kind == "tool":
                self.raw_kind = "text"
                if not self._tools_ambiguous:
                    index = len(self._tool_tokens) - 1
                    # The parser confirms the closing boundary of a complete
                    # call. A raw marker inside an argument does not close it.
                    if index in self._confirmed_tool_ends:
                        self._pending_tool_receipts.add(index)
                    else:
                        self._tools_ambiguous = True
            elif kind == "tool" and terminal != "__DROP__":
                self._tools_ambiguous = True
            elif terminal == "TOOL_END":
                self._tools_ambiguous = True
                self.ambiguous.add(kind)
            elif terminal == "THINK_START" and kind == "text":
                self.ambiguous.add(kind)

    def _publish_tool_counts(self, delta):
        # The parser can defer a raw opener until the function prefix arrives.
        # A semantic start cannot precede its corresponding sampled opener.
        self._tools_ambiguous |= self._tool_starts > len(self._tool_tokens)
        if self._tools_ambiguous:
            if not any(tokens is not None for tokens in self._reported_tools.values()):
                return False
            self._reported_tools = dict.fromkeys(self._reported_tools)
            return True
        for call in getattr(delta, "tool_calls", None) or ():
            if (
                0 <= call.index < self._tool_starts and call.id
                and call.function and call.function.name
            ):
                self._visible_tools.add(call.index)
        if not self._pending_tool_receipts:
            return False
        changed = False
        for index in self._pending_tool_receipts & self._visible_tools:
            tokens = self._tool_tokens[index]
            if tokens:
                self._reported_tools[index] = tokens
                changed = True
            self._pending_tool_receipts.remove(index)
        return changed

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

    def _observe_json_text(self, token_ids, delta_text, visible):
        # The JSON tool parser does not use the Qwen3 XML engine's semantic
        # events. Compare the raw text before the first tool to exactly what
        # the API emitted, accounting for small delays across streaming frames.
        if "text" in self.ambiguous:
            return
        raw = ""
        if not self._raw_json_text_closed:
            kind = self.raw_kind
            for token_id in token_ids:
                terminal = self.terminals.get(token_id)
                if terminal == "THINK_END" and kind == "reasoning":
                    _, marker, delta_text = delta_text.partition("</think>")
                    if not marker:
                        self.ambiguous.add("text")
                        return
                    kind = "text"
                elif terminal == "TOOL_START":
                    self._raw_json_text_closed = True
                    if kind == "text":
                        raw, marker, _ = delta_text.partition("<tool_call>")
                        if not marker:
                            self.ambiguous.add("text")
                            return
                    break
            else:
                if kind == "text":
                    raw = delta_text
        raw = self._raw_json_text + raw
        visible = self._visible_json_text + visible
        if raw.startswith(visible):
            raw, visible = raw[len(visible) :], ""
        elif visible.startswith(raw):
            raw, visible = "", visible[len(raw) :]
        else:
            self.ambiguous.add("text")
            return
        if max(len(raw), len(visible)) > _GENERATED_TEXT_COMPARISON_CHARS:
            self.ambiguous.add("text")
            return
        self._raw_json_text, self._visible_json_text = raw, visible

    def publish(self, delta, token_ids, delta_text, *, finished, stopped=False):
        if self.json_tools:
            # With thinking disabled there is no reasoning-engine event to
            # initialize the phase. The JSON adapter starts in content mode.
            if self.raw_kind is None:
                self.raw_kind = "text"
            self._observe_json_text(token_ids, delta_text, delta.content or "")
        if self.raw_kind is None:
            return None
        previous_kind = self.raw_kind
        previous_text_matches = self._text_prefix_matches
        self._observe_ids(token_ids, delta_text)
        plain_answer = "text" not in self.raw_closed and "text" not in self.semantic_closed
        text_missing = self.raw_counts["text"] - self.semantic_counts["text"]
        self._text_prefix_matches = 0 <= text_missing <= self.undecoded_counts["text"]
        if finished:
            self._stopped = stopped
            self.raw_closed.update(self.raw_counts)
            self.semantic_closed.update(self.semantic_counts)
        if delta.reasoning:
            self.visible.add("reasoning")
        if delta.content:
            self.visible.add("text")

        changed = self._publish_tool_counts(delta)
        for kind in self.raw_counts:
            if kind not in self.visible or kind not in self.semantic_closed:
                continue
            count = self.raw_counts[kind]
            missing = count - self.semantic_counts[kind]
            matches = 0 <= missing <= self.undecoded_counts[kind]
            if kind == "text" and self.json_tools:
                matches = not self._raw_json_text and not self._visible_json_text
            elif kind == "text" and finished and plain_answer and not matches:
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
        ] + [
            {"kind": "tool", "index": index, "tokens": tokens}
            for index, tokens in sorted(self._reported_tools.items())
        ]
        return self.published

    def tool_batch_start(self):
        """Report the first sampled opener once every call has been verified."""
        count = len(self._reported_tools)
        if (
            self._stopped and not self._tools_ambiguous
            and self._tool_batch_started_ms is not None
            and count > 1 and count == len(self._tool_tokens) == self._tool_starts
        ):
            return {
                "clock_id": _clock_id(),
                "started_ms": self._tool_batch_started_ms,
                "call_count": count,
            }
        return None


def generated_block_usage(parser, request):
    """Enable numeric receipts for the pinned Qwen3 reasoning/tool adapters."""
    if not request.include_reasoning or request.stop:
        return None
    reasoning_adapter = getattr(parser, "reasoning_parser", None)
    tool_adapter = getattr(parser, "tool_parser", None)
    reasoning = getattr(getattr(reasoning_adapter, "_parser_engine", None), "_engine", None)
    tool = getattr(getattr(tool_adapter, "_parser_engine", None), "_engine", None)
    json_tools = getattr(tool_adapter, "_qwen_monitors_json_tool_calls", False) is True
    if reasoning is None or reasoning.config.name != "qwen3":
        return None
    if not json_tools and (tool is None or reasoning is tool or tool.config.name != "qwen3"):
        return None
    terminals = reasoning._resolved_token_ids
    required = {"THINK_START", "THINK_END", "TOOL_START", "TOOL_END"}
    actual = set(terminals.values())
    if not required <= actual <= (required | {"__DROP__"}):
        return None
    if not json_tools and tool._resolved_token_ids != terminals:
        return None

    tracker = GeneratedBlockUsage(terminals, json_tools=json_tools)
    reasoning._qwen_generated_blocks = tracker
    reasoning._qwen_generated_block_kind = "reasoning"
    if json_tools:
        tool_adapter._qwen_generated_blocks = tracker
    else:
        tool._qwen_generated_blocks = tracker
        tool._qwen_generated_block_kind = "text"
    return tracker


_TOOL_PREVIEW_CHARACTERS = 512
_TOOL_PREVIEW_CALLS = 16
_TOOL_PREVIEW_KEY_CHARACTERS = 128
_EDIT_PREVIEW_TOOLS = {"edit", "edit_file"}


class _ToolPreviewSlot:
    def __init__(self, name):
        self.name = name
        self.parameter = ""
        self.field = None
        self.prefix = ""
        self.value = ""
        self.streamed = False


class ToolArgumentPreviews:
    """Display updates for composite values the canonical XML parser buffers."""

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
            if slot is None or not slot.streamed:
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
        openers = fields[slot.field]
        stream = name in _EDIT_PREVIEW_TOOLS and slot.field == "edits" and "[" in openers
        if not slot.value and not slot.streamed:
            while start < len(fragment) and fragment[start] in " \t\r\n":
                start += 1
            if start == len(fragment):
                return
            if fragment[start] not in ("[" if stream else openers):
                slot.field = None
                return
        if start == len(fragment):
            return
        if stream:
            pending = self._pending.get(index)
            if not slot.streamed or pending is None:
                pending = self._pending[index] = {
                    "index": index, "name": name, "field": slot.field,
                    "delta": [], "reset": not slot.streamed,
                }
            pending["delta"].append(fragment[start:])
            slot.streamed = True
            return
        remaining = _TOOL_PREVIEW_CHARACTERS - len(slot.prefix) - len(slot.value)
        if remaining <= 0:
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
            if "delta" in row:
                row["delta"] = "".join(row["delta"])
            if row.get("delta") or row.get("text"):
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


def prepare_canonical_query_attribution(prompt):
    return _continuation("prepare_canonical_query_attribution", prompt)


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
        self.admission = wrap_admission(self.observe)
        # ASGI builds middleware before its lifespan/readiness handshake. Start
        # the observer here so the first HTTP arrival belongs to an established
        # recorder lifecycle, rather than creating that lifecycle mid-request.
        try:
            _api_recorder()
        except Exception:  # noqa: BLE001 - diagnostics cannot prevent startup
            _failed_diagnostic()

    async def __call__(self, scope, receive, send):
        return await self.admission(scope, receive, send)

    async def observe(self, scope, receive, send):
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
