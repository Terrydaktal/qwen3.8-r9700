"""Preserve generated token history for authenticated, unchanged chat turns.

This is an explicit generated-token session contract, not a promise of equality
to re-tokenizing all historical text. Cache/state validation remains unchanged.
All work here uses existing CPU IDs; no GPU imports or synchronization occur.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import time
from array import array
from bisect import bisect_left, bisect_right
from collections import deque

try:
    import qwen_radiance_token_continuation as journal
except ModuleNotFoundError as error:
    if error.name != "qwen_radiance_token_continuation":
        raise
    from qwen_r9700_lab import radiance_token_continuation as journal

TEMPLATE_SHA256 = "6e1439c913ad7df4a966493ad70de7e7fc5a548d41bbe417c1571f766603629b"
# Bind normalization, pretokenization, merges, AddedToken flags and decoding,
# rather than assuming an unchanged vocabulary specifies the tokenizer.
INCREMENTAL_BACKEND_SHA256 = (
    "ffb7a28b27dabcc333662fd3e0b0005d9e79a1c22e31453ab5a3017fbd5f25c0"
)
MAX_TEXT_BYTES = 8 * 1024 * 1024
_ledger = None
_ledger_pid = None
_tokenizers = {}
_UNSET = object()
# At most eight process-local witnesses, containing only digests and lengths.
_decoded_prefixes = deque(maxlen=8)
_prepared_previews = {}
_PREPARED_PREVIEW_LIMIT = 2
_PREPARED_PREVIEW_SECONDS = 120


def _get(value, name, default=None):
    return (
        value.get(name, default)
        if isinstance(value, dict)
        else getattr(value, name, default)
    )


def _plain(value):
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or type(value) in (bool, int, float, str):
        return value
    if hasattr(value, "model_dump"):
        return _plain(value.model_dump(exclude_none=True))
    raise TypeError("unsupported continuation metadata")


def _digest(value):
    digest, size = hashlib.sha256(), 0
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    for part in encoder.iterencode(_plain(value)):
        encoded = part.encode()
        size += len(encoded)
        if size > MAX_TEXT_BYTES:
            raise ValueError("continuation metadata budget exceeded")
        digest.update(encoded)
    return digest.hexdigest()


def _unique_json_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate tool argument key")
        result[key] = value
    return result


def _invalid_json_constant(_value):
    raise ValueError("nonfinite tool argument")


_TOOL_JSON_DECODER = json.JSONDecoder(
    object_pairs_hook=_unique_json_pairs, parse_constant=_invalid_json_constant
)


def _json_arguments(text):
    """Parse a complete argument object without losing ambiguous JSON data."""

    if not isinstance(text, str) or len(text.encode()) > MAX_TEXT_BYTES:
        raise ValueError("unsupported tool argument representation")
    value = _TOOL_JSON_DECODER.decode(text)
    if not isinstance(value, dict):
        raise TypeError("tool arguments must be an object")
    _json_identity(value)
    return value


def _json_identity(value):
    # Object insertion order is intentionally retained: unlike whitespace or
    # Unicode escaping, reordering a tool's nested mapping can be observable.
    if isinstance(value, dict):
        return ["object", [[key, _json_identity(item)] for key, item in value.items()]]
    if isinstance(value, list):
        return ["array", [_json_identity(item) for item in value]]
    if value is None:
        return ["null"]
    if type(value) is bool:
        return ["boolean", value]
    if type(value) is int:
        return ["integer", str(value)]
    if type(value) is float and math.isfinite(value):
        return ["float", value.hex()]
    if isinstance(value, str):
        return ["string", value]
    raise ValueError("unsupported tool argument value")


def _assistant_fields(message, *, semantic_arguments=False):
    content = _get(message, "content") or ""
    reasoning = _get(message, "reasoning_content")
    if reasoning is None:
        reasoning = _get(message, "reasoning")
    if reasoning is None:
        reasoning = _get(message, "thinking")
    reasoning = reasoning or ""
    if not isinstance(content, str) or not isinstance(reasoning, str):
        raise TypeError("unsupported assistant fields")
    tools = []
    for call in _get(message, "tool_calls") or ():
        function = _get(call, "function") or {}
        tools.append(
            {
                "id": _get(call, "id") or "",
                "type": _get(call, "type") or "function",
                "function": {
                    "name": _get(function, "name") or "",
                    "arguments": (
                        json.dumps(
                            _json_identity(
                                _json_arguments(_get(function, "arguments"))
                            ),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        if semantic_arguments
                        else _get(function, "arguments") or ""
                    ),
                },
            }
        )
    if len(tools) > 64 or any(
        not isinstance(item[key], str) for item in tools for key in ("id", "type")
    ):
        raise TypeError("unsupported tool fields")
    if any(
        not isinstance(value, str)
        for item in tools
        for value in item["function"].values()
    ):
        raise TypeError("unsupported tool function")
    return {"content": content, "reasoning": reasoning, "tool_calls": tools}


def _output_digest(message, previous=None):
    return _digest(
        _assistant_fields(
            message,
            semantic_arguments=previous is None
            or previous.output_identity_format == "json_semantics_v1",
        )
    )


def _canonical_prefix(tokenizer, conversation, tools, template_text, kwargs):
    values = {
        key: value for key, value in kwargs.items() if not key.startswith("_coherence_")
    }
    values["add_generation_prompt"] = False
    text = tokenizer.apply_chat_template(
        conversation=conversation,
        tools=tools,
        chat_template=template_text,
        tokenize=False,
        **values,
    )
    if (
        not isinstance(text, str)
        or len(text.encode()) > MAX_TEXT_BYTES
        or not text.endswith("<|im_end|>\n")
    ):
        raise ValueError("unsupported canonical history boundary")
    return text[:-1]


def _raw_output_matches(turn, fields):
    """Conservatively validate exact decoded fields and complete tool calls.

    This is not a replacement parser. Unsupported/ambiguous syntax disables
    normalization replay; ordinary canonical admission remains available.
    """
    tokenizer = turn["tokenizer"]
    # The authenticated generation header is short ASCII. Decode its bounded
    # token tail jointly with output, preserving boundary decoding semantics
    # without rereading a 140K--250K prompt twice after every response.
    tail = list(turn["prompt"][-128:])
    prompt = _decode(tokenizer, tail)
    raw = _decode(tokenizer, [*tail, *turn["output"]])
    if not raw.startswith(prompt) or not raw.endswith("<|im_end|>"):
        return False
    marker = "<|im_start|>assistant\n"
    generation = next(
        (
            suffix
            for suffix in ("<think>\n\n</think>\n\n", "<think>\n", "")
            if prompt.endswith(marker + suffix)
        ),
        None,
    )
    if generation is None:
        return False
    body = generation + raw[len(prompt) : -len("<|im_end|>")]
    if not body.startswith("<think>\n") or body.count("</think>") != 1:
        return False
    reasoning, body = body[len("<think>\n") :].split("</think>", 1)
    if reasoning.strip("\n") != fields["reasoning"].strip("\n"):
        return False
    calls = fields["tool_calls"]
    if not calls:
        return "<tool_call>" not in body and body.strip("\n") == fields[
            "content"
        ].strip("\n")
    first = body.find("<tool_call>")
    if first < 0 or body[:first].strip("\n") != fields["content"].strip("\n"):
        return False
    body = body[first:]
    for call in calls:
        body = body.lstrip("\n")
        if call["type"] != "function" or not body.startswith("<tool_call>"):
            return False
        arguments = _json_arguments(call["function"]["arguments"])
        payload = body[len("<tool_call>") :].lstrip(" \t\r\n")
        if payload.startswith("{"):
            try:
                value, end = _TOOL_JSON_DECODER.raw_decode(payload)
                if (
                    set(value) != {"name", "arguments"}
                    or value["name"] != call["function"]["name"]
                    or _json_identity(value["arguments"]) != _json_identity(arguments)
                ):
                    return False
            except (ValueError, RecursionError):
                return False
            rest = payload[end:].lstrip(" \t\r\n")
            if not rest.startswith("</tool_call>"):
                return False
            body = rest[len("</tool_call>") :]
            continue
        match = re.match(r"<tool_call>\n<function=([A-Za-z_][A-Za-z0-9_.-]*)>\n", body)
        if match is None or match[1] != call["function"]["name"]:
            return False
        body = body[match.end() :]
        for key, expected in arguments.items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]*", key):
                return False
            start = f"<parameter={key}>\n"
            if not body.startswith(start):
                return False
            value, delimiter, rest = body[len(start) :].partition("\n</parameter>")
            if not delimiter:
                return False
            if isinstance(expected, str):
                if value != expected:
                    return False
            else:
                # Reuse the duplicate-key/nonfinite/type checks for every
                # nested scalar/array/object without interpreting XML as data.
                wrapped = _json_arguments('{"value":' + value + "}")
                if list(wrapped) != ["value"] or _json_identity(
                    wrapped["value"]
                ) != _json_identity(expected):
                    return False
            body = rest.removeprefix("\n")
        end = "</function>\n</tool_call>"
        if not body.startswith(end):
            return False
        body = body[len(end) :]
    return not body.strip("\n")


def _completed_canonical_prefix(turn, fields):
    context = turn.get("render_context")
    if context is None or not _raw_output_matches(turn, fields):
        return None
    conversation, tools, template_text, kwargs = context
    assistant = {
        "role": "assistant",
        "content": fields["content"],
        "reasoning_content": fields["reasoning"],
        "tool_calls": [
            {
                **call,
                "function": {
                    **call["function"],
                    "arguments": _json_arguments(call["function"]["arguments"]),
                },
            }
            for call in fields["tool_calls"]
        ],
    }
    return _canonical_prefix(
        turn["tokenizer"], [*conversation, assistant], tools, template_text, kwargs
    )


def _get_ledger():
    global _ledger, _ledger_pid, _tokenizers
    if _ledger_pid != os.getpid():
        _ledger = journal.TokenContinuationLedger()
        _ledger_pid = os.getpid()
        _tokenizers = {}
        _decoded_prefixes.clear()
    return _ledger


def _backend_identity(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    if type(backend).__module__ == "tokenizers":
        from tokenizers import Tokenizer
        from tokenizers import __version__ as native_version

        if type(backend) is Tokenizer and native_version == "0.22.2":
            # The pinned PyO3 implementation pickles the exact compact JSON as
            # bytes. Keep authenticating every mutable field without making a
            # large Python Unicode object and then re-encoding it to UTF-8.
            encoded = backend.__getstate__()
            if isinstance(encoded, bytes) and len(encoded) <= 64 * 1024 * 1024:
                return hashlib.sha256(encoded).hexdigest()
    serialized = backend.to_str()
    if not isinstance(serialized, str) or len(serialized) > 64 * 1024 * 1024:
        raise ValueError("unsupported tokenizer backend")
    # Bind the exact artifact serialization. A benign serializer change can
    # conservatively fall back; sorting a 12 MiB vocabulary on every turn would
    # itself recreate first-token latency without strengthening this pin.
    return hashlib.sha256(serialized.encode()).hexdigest()


def _incremental_boundary_supported(tokenizer, backend=_UNSET):
    cached = _tokenizers.get(id(tokenizer))
    if backend is _UNSET:
        backend = _backend_identity(tokenizer)
    # The pinned backend isolates BPE/NFC at the non-normalized im_end special
    # token. Unknown tokenizers keep the ordinary full-render path.
    return (
        backend == INCREMENTAL_BACKEND_SHA256
        and (cached is None or cached[0] is not tokenizer or cached[3] == backend)
        and getattr(tokenizer, "split_special_tokens", True) is False
        and getattr(tokenizer, "clean_up_tokenization_spaces", True) is False
    )


def _tokenizer_identity(tokenizer, backend=_UNSET):
    key = id(tokenizer)
    cached = _tokenizers.get(key)
    if backend is _UNSET:
        backend = _backend_identity(tokenizer)
    settings = {
        "class": type(tokenizer).__qualname__,
        "name": getattr(tokenizer, "name_or_path", None),
        "special_tokens": tokenizer.special_tokens_map,
        "split_special_tokens": getattr(tokenizer, "split_special_tokens", None),
        "cleanup": getattr(tokenizer, "clean_up_tokenization_spaces", None),
    }
    settings_hash = _digest(settings)
    if (
        cached is not None
        and cached[0] is tokenizer
        and cached[3:] == (backend, settings_hash)
    ):
        return cached[1:3]
    vocabulary = tokenizer.get_vocab()
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if (
        type(end) is not int
        or end not in tokenizer.all_special_ids
        or vocabulary.get("<|im_end|>") != end
    ):
        raise ValueError("chat boundary is not an authenticated special token")
    identity = _digest({**settings, "vocabulary": vocabulary, "backend": backend})
    if len(_tokenizers) >= 4:
        _tokenizers.clear()
    _tokenizers[key] = (tokenizer, identity, end, backend, settings_hash)
    return identity, end


def _report(state, reason, **counts):
    # Fixed reason codes/counts only. Journals and exceptions never enter logs.
    if state is not None:
        state["token_continuation_reason"] = reason
        if state.get("cache_reuse_preview"):
            return
    try:
        try:
            import qwen_radiance_cache_telemetry as telemetry
        except ModuleNotFoundError:
            from qwen_r9700_lab import radiance_cache_telemetry as telemetry
        now = time.monotonic_ns()
        telemetry.emit_at(
            "token_continuation",
            now,
            now,
            reason=reason,
            **(state or {}).get("identities", {}),
            **counts,
        )
    except Exception:  # noqa: BLE001, S110 - optional telemetry never authorizes a proposal
        pass  # Optional logging does not authorize or invalidate a proposal.


def begin(state, request, tokenizer, config):
    if state is None:
        return
    try:
        # The pinned streaming serving path supplies DELTA output IDs. Other
        # output modes need their own accounting, rather than guessing here.
        if (
            not _get(request, "stream", False)
            or _get(request, "n", 1) != 1
            or _get(request, "use_beam_search", False)
        ):
            return _report(state, "unsupported_output_mode")
        if (
            any(
                _get(request, field)
                for field in (
                    "truncate_prompt_tokens",
                    "pad_prompt_tokens",
                    "continue_final_message",
                    "add_special_tokens",
                    "return_assistant_tokens_mask",
                    "echo",
                )
            )
            or _get(request, "add_generation_prompt", True) is False
        ):
            return _report(state, "unsupported_prompt_mode")
        salt = _get(request, "cache_salt")
        abi = os.environ.get("QWEN_RADIANCE_CACHE_ABI", "")
        if (
            not isinstance(salt, str)
            or not salt
            or len(abi) != 64
            or any(c not in "0123456789abcdef" for c in abi)
        ):
            return _report(state, "missing_identity")
        ledger = _get_ledger()
        cached = _tokenizers.get(id(tokenizer))
        # A previously bound instance can reserve its chat lease immediately.
        # Its current content is authenticated in the renderer before the lease
        # can authorize token substitution or seed another completed journal.
        known = cached is not None and cached[0] is tokenizer
        tokenizer_id, boundary = (
            cached[1:3] if known else _tokenizer_identity(tokenizer)
        )
        identity = journal.ContinuationIdentity(
            cache_salt=salt,
            model=_digest({"model": _get(request, "model"), "data_abi": abi}),
            tokenizer=tokenizer_id,
            template=TEMPLATE_SHA256,
            configuration=_digest(config),
        )
        messages = _plain(_get(request, "messages"))
        if not isinstance(messages, list) or not messages:
            return _report(state, "unsupported_messages")
        for message in messages:
            content = _get(message, "content")
            if (
                content is not None
                and not isinstance(content, str)
                and (
                    not isinstance(content, list)
                    or any(
                        not isinstance(part, dict) or part.get("type") != "text"
                        for part in content
                    )
                )
            ):
                return _report(state, "unsupported_messages")
        history = _digest(messages)
        if state.get("cache_reuse_preview"):
            started = time.monotonic_ns()
            try:
                ledger, state["cache_preview_current"] = ledger.fork_preview(identity)
            finally:
                _preview_time(state.get("preview_timings"), "journal_open", started)
        lease = ledger.begin(identity)
        if lease is None:
            return _report(state, "overlapping_or_unavailable")
        state["token_continuation"] = {
            "ledger": ledger,
            "lease": lease,
            "identity": identity,
            "tokenizer": tokenizer,
            "boundary": boundary,
            "messages": messages,
            "history": history,
            "message_count": len(messages),
            "output": array("i"),
            "content": [],
            "reasoning": [],
            "tools": {},
            "bytes": 0,
            "terminal": False,
            "admitted": False,
            "template_supported": False,
            "tokenizer_check_pending": known,
        }
    except Exception:  # noqa: BLE001 - retain canonical input on unsupported journal data
        _report(state, "setup_unavailable")


def _preview_time(timings, stage, started):
    if timings is not None:
        timings[stage] = round(timings.get(stage, 0) + (time.monotonic_ns() - started) / 1e6, 3)


def template(state, text):
    turn = (state or {}).get("token_continuation")
    if turn is not None:
        turn["template_supported"] = (
            isinstance(text, str)
            and hashlib.sha256(text.encode()).hexdigest() == TEMPLATE_SHA256
        )
        if turn["template_supported"]:
            turn["template_text"] = text


def render_params(state, conversation, kwargs):
    turn = (state or {}).get("token_continuation")
    if turn is not None:
        if not (state.get("cache_reuse_preview") or state.get("compaction_prepare")):
            turn["query_messages"] = _query_messages(turn["messages"], conversation)
            turn["tool_assistant_index"] = _trailing_tool_assistant(turn["messages"])

        # The pinned HF renderer uses run_in_executor without copying ContextVars.
        # Carry only this request's authentication callback across that boundary.
        # prefix_template removes it before resolving or executing Jinja kwargs.
        kwargs["_coherence_token_template"] = lambda text: template(state, text)

        def encode(*args):
            return encode_prompt(state, *args)

        # OnlineRenderer normally renders text (tokenize=False) before a later
        # tokenization stage. Its prompt parser also accepts validated raw IDs.
        # Only this request-bound session adapter may choose that representation.
        encode._coherence_text_to_tokens = True
        kwargs["_coherence_token_encode"] = encode


def _decode(tokenizer, ids):
    text = tokenizer.decode(
        ids if type(ids) is list else list(ids),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    if not isinstance(text, str) or len(text.encode()) > MAX_TEXT_BYTES:
        raise ValueError("continuation text budget exceeded")
    return text


def _decode_witness(tokenizer_id, previous):
    key = (tokenizer_id, previous.version)
    for existing, raw_digest, chars, digest in reversed(tuple(_decoded_prefixes)):
        if existing == key and previous.tokens.digest() == raw_digest:
            return chars, digest
    return None


def _retained_text(tokenizer, previous, rendered, backend, tokenizer_id, *, preview):
    if backend == INCREMENTAL_BACKEND_SHA256:
        witness = _decode_witness(tokenizer_id, previous)
        if witness is not None:
            chars, digest = witness
            prefix = rendered[:chars]
            if (
                len(prefix) == chars
                and hashlib.sha256(prefix.encode()).digest() == digest
            ):
                return prefix
    text = _decode(tokenizer, previous.tokens)
    if preview and backend == INCREMENTAL_BACKEND_SHA256:
        _decoded_prefixes.append(
            (
                (tokenizer_id, previous.version),
                previous.tokens.digest(),
                len(text),
                hashlib.sha256(text.encode()).digest(),
            )
        )
    return text


def _canonical_end(previous, conversation, rendered_text):
    length = previous.canonical_prefix_characters
    count = previous.message_count
    if (
        previous.canonical_prefix_sha256 is None
        or previous.prompt_tokens is None
        or type(length) is not int
        or not 0 < length < len(rendered_text)
        or type(count) is not int
        or not isinstance(conversation, (list, tuple))
        or count >= len(conversation)
        or _get(conversation[count], "role") != "assistant"
    ):
        return None
    # This check authenticates the actual new rendering back through the real
    # assistant boundary, including any retroactive changes the template made.
    if (
        hashlib.sha256(rendered_text[:length].encode()).hexdigest()
        == previous.canonical_prefix_sha256
    ):
        return length
    return None


def _native_boundary_decoder(tokenizer, backend, boundary):
    """Recognize the pinned Qwen2 native ByteLevel decoding path only."""
    if backend != INCREMENTAL_BACKEND_SHA256:
        return None
    cls = type(tokenizer)
    if (
        cls.__module__ != "vllm.tokenizers.hf"
        or cls.__qualname__ != "maybe_make_thread_pool.<locals>.TokenizerPool"
        or "decode" in vars(tokenizer)
        or "_decode" in vars(tokenizer)
    ):
        return None
    from tokenizers import Tokenizer
    from tokenizers import __version__ as native_version

    if native_version != "0.22.2":
        return None
    from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer
    from transformers.tokenization_utils_tokenizers import TokenizersBackend
    from vllm.tokenizers.hf import ThreadSafeHFTokenizerMixin

    if (
        not isinstance(tokenizer, Qwen2Tokenizer)
        or not isinstance(tokenizer, ThreadSafeHFTokenizerMixin)
        or cls._decode is not TokenizersBackend._decode
        or cls.decode.__module__ != "vllm.tokenizers.hf"
        or cls.decode.__qualname__
        != "maybe_make_thread_pool.<locals>.TokenizerPool.decode"
    ):
        return None
    native = tokenizer.backend_tokenizer
    if type(native) is Tokenizer and native.id_to_token(boundary) == "<|im_end|>":
        return native
    return None


def _previous(turn, state):
    previous = turn["ledger"].get_record(turn["identity"])
    if previous is None:
        _report(state, "no_previous_journal")
        return None
    count, messages = previous.message_count, turn["messages"]
    if (
        type(count) is not int
        or count >= len(messages)
        or _digest(messages[:count]) != previous.history_identity
    ):
        _report(state, "history_changed")
        return None
    if (
        _get(messages[count], "role") != "assistant"
        or _output_digest(messages[count], previous) != previous.output_identity
    ):
        _report(state, "output_changed")
        return None
    return previous


def _append(turn, suffix, previous):
    return turn["ledger"].append_verified_suffix(
        turn["identity"],
        suffix,
        history_identity=previous.history_identity,
        output_identity=previous.output_identity,
        expected_version=previous.version,
        boundary_token_ids={turn["boundary"]},
        lease=turn["lease"],
    )


def _authenticate_render_tokenizer(turn, backend):
    # Re-read even when the Python object is unchanged: its normalizer, merges,
    # or special tokens may have been mutated in place since a previous turn.
    identity, boundary = _tokenizer_identity(turn["tokenizer"], backend)
    turn["tokenizer_check_pending"] = False
    if identity != turn["identity"].tokenizer or boundary != turn["boundary"]:
        turn["failed"] = True
        return False
    return True


def _trailing_tool_assistant(messages):
    index = len(messages) - 1
    while index >= 0 and _get(messages[index], "role") == "tool":
        index -= 1
        if len(messages) - index > 65:
            return None
    if 0 <= index < len(messages) - 1 and _get(messages[index], "role") == "assistant":
        return index
    return None


def _tool_payloads(messages, conversation, assistant_index, kwargs):
    if (
        len(messages) != len(conversation)
        or _get(conversation[assistant_index], "role") != "assistant"
    ):
        return None
    calls = _get(messages[assistant_index], "tool_calls") or ()
    count = len(messages) - assistant_index - 1
    if not 0 < count == len(calls) <= 64:
        return None
    ids = [_get(call, "id") for call in calls]
    if any(not isinstance(i, str) or not 0 < len(i) <= 256 for i in ids):
        return None
    pending = set(ids)
    if len(pending) != count:
        return None
    limit = kwargs.get("max_tool_response_chars", 0)
    if type(limit) is not int:
        return None
    payloads = []
    for index in range(assistant_index + 1, len(messages)):
        source, parsed = messages[index], conversation[index]
        call_id = _get(source, "tool_call_id")
        if (
            _get(source, "role") != "tool"
            or _get(parsed, "role") != "tool"
            or not isinstance(call_id, str)
            or call_id not in pending
            or _get(parsed, "tool_call_id") != call_id
        ):
            return None
        pending.remove(call_id)
        content = _get(source, "content")
        if isinstance(content, list):
            if not all(
                _get(part, "type") == "text" and isinstance(_get(part, "text"), str)
                for part in content
            ):
                return None
            # The OpenAI string-format parser joins text parts with newlines.
            content = "\n".join(_get(part, "text") for part in content)
        if not isinstance(content, str) or _get(parsed, "content") != content:
            return None
        content = content.strip()
        marker = ""
        if kwargs.get("tool_call_format", "xml") != "json" and 0 < limit < len(content):
            marker = f"\n[TRUNCATED - original length {len(content)} chars]"
            content = content[:limit]
        payloads.append((call_id, content, marker))
    return payloads


_TOOL_USER_OPEN = "\n<|im_start|>user"
_TOOL_RESPONSE_OPEN = "\n<tool_response>\n"
_TOOL_RESPONSE_CLOSE = "\n</tool_response>"
_TOOL_WARNING = "\n\n⚠️ SYSTEM WARNING: "
_TOOL_TURN_END = "<|im_end|>"


def _tool_payload_start(rendered, end, content, marker):
    start = end - len(marker) - len(content)
    frame = start - len(_TOOL_RESPONSE_OPEN)
    if (
        frame >= 0
        and rendered.startswith(_TOOL_RESPONSE_OPEN, frame)
        and rendered.startswith(content, start)
        and rendered.startswith(marker, end - len(marker))
    ):
        return start
    return None


def _tool_batch_spans(messages, conversation, assistant_index, rendered, kwargs):
    """Anchor the exact trailing batch at the pinned assistant generation header."""
    payloads = _tool_payloads(messages, conversation, assistant_index, kwargs)
    if not payloads:
        return None
    for trailer in _QUERY_TRAILERS:
        footer = _TOOL_TURN_END + "\n" + trailer
        if rendered.endswith(footer):
            cursor = len(rendered) - len(footer)
            break
    else:
        return None
    spans = []
    for call_id, content, marker in reversed(payloads):
        end = cursor - len(_TOOL_RESPONSE_CLOSE)
        if end < 0 or not rendered.startswith(_TOOL_RESPONSE_CLOSE, end):
            return None
        start = _tool_payload_start(rendered, end, content, marker)
        if start is None:
            # The pinned template can append one bounded warning line. Match
            # the payload again before it, without looking through old history.
            end = rendered.rfind(_TOOL_WARNING, max(0, end - 256), end)
            if (
                end < 0
                or rendered.find(
                    "\n", end + len(_TOOL_WARNING), cursor - len(_TOOL_RESPONSE_CLOSE)
                )
                >= 0
            ):
                return None
            start = _tool_payload_start(rendered, end, content, marker)
            if start is None:
                return None
        spans.append((call_id, start, start + len(content)))
        cursor = start - len(_TOOL_RESPONSE_OPEN)
    start = cursor - len(_TOOL_USER_OPEN)
    if (
        start < 0
        or not rendered.startswith(_TOOL_USER_OPEN, start)
        or (start and rendered[start - len(_TOOL_TURN_END) : start] != _TOOL_TURN_END)
    ):
        return None
    return start, list(reversed(spans))


def _tool_content_spans(messages, conversation, assistant_index, suffix, kwargs):
    batch = _tool_batch_spans(messages, conversation, assistant_index, suffix, kwargs)
    return batch[1] if batch is not None and batch[0] == 0 else None


def _tool_token_ranges(spans, offsets, count, characters, base):
    """Convert whole-content offsets to absolute ranges; crossing tokens are shared."""
    if len(offsets) != count:
        return None
    index = 0
    ranges = [[call_id, 0, 0] for call_id, _, _ in spans]
    previous_start = previous_end = 0
    for position, (start, end) in enumerate(offsets, base):
        # Split UTF-8 code points may occur in several consecutive tokens with
        # overlapping character offsets. Each such token was actually processed.
        if not (
            previous_start <= start <= previous_end <= end <= characters and start < end
        ):
            return None
        previous_start, previous_end = start, end
        while index < len(spans) and spans[index][2] <= start:
            index += 1
        if index < len(spans) and spans[index][1] <= start and end <= spans[index][2]:
            row = ranges[index]
            if row[1] == row[2]:
                row[1] = position
            row[2] = position + 1
    return ranges if previous_end == characters else None


def _native_offsets_supported(tokenizer):
    cls = type(tokenizer)
    return (
        getattr(tokenizer, "split_special_tokens", None) is False
        and getattr(tokenizer.encode, "__func__", None) is cls.encode
        and cls.encode.__module__ == "vllm.tokenizers.hf"
        and cls.encode.__qualname__
        == "maybe_make_thread_pool.<locals>.TokenizerPool.encode"
        and cls.__call__.__qualname__
        == "maybe_make_thread_pool.<locals>.TokenizerPool.__call__"
    )


_QUERY_OPEN = "<|im_start|>user\n"
_QUERY_CLOSE = "<|im_end|>\n"
_QUERY_ASSISTANT = "<|im_start|>assistant\n<think>\n"
_QUERY_TRAILERS = (_QUERY_ASSISTANT, _QUERY_ASSISTANT + "\n</think>\n\n")
_QUERY_THINK_CONTROLS = tuple(
    "<|think_" + setting + "|>"
    for setting in (
        "off",
        "on",
        "xhigh",
        "high",
        "ultracode",
        "extreme",
        "max",
        "medium",
        "low",
        "minimal",
    )
)


def _query_messages(messages, conversation):
    """Bind trailing user text to its wire indexes before template rendering."""
    if len(messages) != len(conversation):
        return None
    queries = []
    for index in range(len(messages) - 1, -1, -1):
        source, parsed = messages[index], conversation[index]
        if _get(source, "role") != "user":
            break
        if len(queries) == 64 or _get(parsed, "role") != "user":
            return None
        content, parsed_content = _get(source, "content"), _get(parsed, "content")
        if isinstance(content, list):
            if not all(
                _get(part, "type") == "text" and isinstance(_get(part, "text"), str)
                for part in content
            ):
                return None
            if isinstance(parsed_content, list) and _plain(parsed_content) == content:
                content = parsed_content = "".join(
                    _get(part, "text") for part in content
                )
            else:
                content = "\n".join(_get(part, "text") for part in content)
        elif isinstance(content, str) and parsed_content == [
            {"type": "text", "text": content}
        ]:
            # vLLM's OpenAI content format wraps plain wire strings in one text part.
            parsed_content = content
        if not isinstance(content, str) or parsed_content != content:
            return None
        content = content.strip()
        for control in _QUERY_THINK_CONTROLS:
            if control in content:
                content = content.replace(control, "").strip()
        queries.append((index, content))
    return queries


def _query_content_spans(queries, rendered):
    """Check exact rendered positions from the end, even with literal role markers."""
    for trailer in _QUERY_TRAILERS:
        if rendered.endswith(trailer):
            cursor = len(rendered) - len(trailer)
            break
    else:
        return None
    spans = []
    for index, content in queries:
        end = cursor - len(_QUERY_CLOSE)
        start = end - len(content)
        frame_start = start - len(_QUERY_OPEN)
        if (
            frame_start < 0
            or not rendered.startswith(_QUERY_CLOSE, end)
            or not rendered.startswith(content, start)
            or not rendered.startswith(_QUERY_OPEN, frame_start)
        ):
            return None
        spans.append((index, start, end))
        cursor = frame_start
    return list(reversed(spans))


def _query_token_ranges(spans, batch, count, base):
    """Find tokens touching actual user text without materializing history offsets."""
    if not spans:
        return None
    try:
        offset = batch.encodings[0].token_to_chars
        tokens = range(count)
        ranges = []
        for index, start, end in spans:
            if start == end:
                ranges.append((index, 0, 0))
                continue
            # The pinned native ByteLevel/NFC offsets are ordered, with
            # overlapping ranges for split UTF-8 characters.
            first = bisect_right(tokens, start, key=lambda i: offset(i)[1])
            last = bisect_left(tokens, end, key=lambda i: offset(i)[0])
            if last < first:
                return None
            ranges.append((index, first + base, last + base))
        return ranges
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _canonical_tool_token_ranges(tool_batch, batch, count):
    """Find fully contained tool tokens without materializing history offsets."""
    if tool_batch is None:
        return None
    try:
        prefix, spans = tool_batch
        offset = batch.encodings[0].token_to_chars
        tokens = range(count)
        # The authenticated native offsets are ordered, including split
        # Unicode tokens. Boundary-crossing tokens remain shared.
        prefix_tokens = bisect_right(tokens, prefix, key=lambda i: offset(i)[1])
        ranges = []
        for call_id, start, end in spans:
            first = bisect_left(tokens, start, key=lambda i: offset(i)[0])
            last = bisect_right(tokens, end, key=lambda i: offset(i)[1])
            if first >= last:
                ranges.append((call_id, 0, 0))
            elif first < prefix_tokens:
                return None
            else:
                ranges.append((call_id, first, last))
        return prefix_tokens, ranges
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def prepare_canonical_query_attribution(state, prompt):
    """Capture query or tool boundaries for the existing tokenization executor."""
    turn = (state or {}).get("token_continuation") or {}
    if not turn.get("canonical_offset_tokenizer"):
        return None
    rendered = prompt.get("prompt")
    if (
        not isinstance(rendered, str)
        or prompt.get("multi_modal_data")
        or prompt.get("multi_modal_uuids")
    ):
        return None
    query_spans = _query_content_spans(turn.get("query_messages") or (), rendered)
    tool_batch = None
    if (index := turn.get("tool_assistant_index")) is not None:
        conversation, _, _, kwargs = turn["render_context"]
        try:
            tool_batch = _tool_batch_spans(
                turn["messages"], conversation, index, rendered, kwargs
            )
        except (AttributeError, IndexError, TypeError, ValueError):
            # Attribution never changes the canonical tokenizer's result.
            pass
    if not query_spans and tool_batch is None:
        return None

    def observed(tokenizer, batch):
        if tokenizer is not turn["tokenizer"]:
            return
        try:
            ids = batch["input_ids"]
            queries = _query_token_ranges(query_spans, batch, len(ids), 0)
            tools = _canonical_tool_token_ranges(tool_batch, batch, len(ids))
            if queries is not None or tools is not None:
                turn["canonical_prefill_observation"] = array("i", ids), queries, tools
        except (KeyError, TypeError, ValueError, OverflowError):
            # Attribution never changes the canonical tokenizer's result.
            return

    return observed


def _encode_suffix(tokenizer, native, turn, conversation, previous, suffix, kwargs):
    if native is not None and _native_offsets_supported(tokenizer):
        tool_spans = _tool_content_spans(
            turn["messages"], conversation, previous.message_count, suffix, kwargs
        )
        query_spans = _query_content_spans(turn.get("query_messages") or (), suffix)
        if tool_spans or query_spans:
            # This pool's encode and __call__ borrow the same underlying HF
            # tokenizer and run the same _encode_plus. The native encoding
            # already contains offsets; read them before discarding the batch.
            batch = tokenizer(
                suffix,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            ids = batch["input_ids"]
            try:
                tool_ranges = (
                    _tool_token_ranges(
                        tool_spans,
                        batch.encodings[0].offsets,
                        len(ids),
                        len(suffix),
                        len(previous.tokens),
                    )
                    if tool_spans
                    else None
                )
            except (AttributeError, IndexError, TypeError, ValueError):
                tool_ranges = None
            return (
                ids,
                tool_ranges,
                _query_token_ranges(query_spans, batch, len(ids), len(previous.tokens)),
            )
    return tokenizer.encode(suffix, add_special_tokens=False), None, None


def tool_prefill_usage(state, prompt_tokens, cached_tokens):
    """Partition the admitted request's actual uncached suffix using the engine count."""
    turn = (state or {}).get("token_continuation") or {}
    ranges = turn.get("tool_prefill_ranges")
    if (
        not ranges
        or not turn.get("admitted")
        or type(prompt_tokens) is not int
        or prompt_tokens != len(turn["prompt"])
        or type(cached_tokens) is not int
        or not 0 <= cached_tokens <= prompt_tokens
    ):
        return None
    total = prompt_tokens - cached_tokens
    tools = [
        {"tool_call_id": call_id, "tokens": max(0, end - max(start, cached_tokens))}
        for call_id, start, end in ranges
    ]
    prefix = max(0, turn.get("tool_prefill_prefix", 0) - cached_tokens)
    return {
        "total_tokens": total,
        "shared_tokens": total - prefix - sum(row["tokens"] for row in tools),
        "tools": tools,
        **({"prefix_tokens": prefix} if prefix else {}),
    }


def query_prefill_usage(state, prompt_tokens, cached_tokens):
    """Report only actual uncached tokens within an authenticated user span."""
    turn = (state or {}).get("token_continuation") or {}
    ranges = turn.get("query_prefill_ranges")
    if (
        not ranges
        or not turn.get("admitted")
        or turn.get("failed")
        or type(prompt_tokens) is not int
        or prompt_tokens != len(turn["prompt"])
        or type(cached_tokens) is not int
        or not 0 <= cached_tokens <= prompt_tokens
    ):
        return None
    return {
        "messages": [
            {"message_index": index, "tokens": max(0, end - max(start, cached_tokens))}
            for index, start, end in ranges
        ]
    }


def encode_prompt(
    state, tokenizer, conversation, tools, text_template, resolved_kwargs
):
    """Render text for validation, then tokenize only the authenticated suffix.

    Runs inside the actual HF executor, before its full-history tokenization.
    Rendering all text is intentional: a template can retroactively alter old
    thinking or tool framing. Fingerprints alone cannot establish text equality.
    """
    turn = (state or {}).get("token_continuation")
    if turn is None:
        return None
    turn.pop("tool_prefill_ranges", None)
    turn.pop("tool_prefill_prefix", None)
    turn.pop("query_prefill_ranges", None)
    turn.pop("canonical_offset_tokenizer", None)
    try:
        if not turn["template_supported"] or tokenizer is not turn["tokenizer"]:
            _report(state, "incremental_unsupported_tokenizer_or_template")
            return None
        backend = _backend_identity(tokenizer)
        if not _authenticate_render_tokenizer(
            turn, backend
        ) or not _incremental_boundary_supported(tokenizer, backend):
            _report(state, "incremental_unsupported_tokenizer_or_template")
            return None
        kwargs = dict(resolved_kwargs)
        if any(
            key in kwargs
            for key in ("_coherence_token_template", "_coherence_token_encode")
        ):
            raise ValueError("private renderer callback not consumed")
        if kwargs.get("return_dict") not in (None, False):
            return None
        if (
            turn.get("query_messages") or turn.get("tool_assistant_index") is not None
        ) and _native_offsets_supported(tokenizer):
            turn["canonical_offset_tokenizer"] = True
        turn["render_context"] = (
            _plain(conversation),
            _plain(tools),
            turn["template_text"],
            {
                key: _plain(value)
                for key, value in kwargs.items()
                if not key.startswith("_coherence_")
            },
        )
        previous = _previous(turn, state)
        if previous is None:
            return None
        if previous.tokens[-1] != turn["boundary"]:
            _report(state, "unsupported_boundary")
            return None
        preview_timings = state.get("preview_timings")
        started = time.monotonic_ns() if preview_timings is not None else 0
        rendered_text = tokenizer.apply_chat_template(
            conversation=conversation,
            tools=tools,
            chat_template=text_template,
            tokenize=False,
            **kwargs,
        )
        _preview_time(preview_timings, "template_render", started)
        if (
            not isinstance(rendered_text, str)
            or len(rendered_text.encode()) > MAX_TEXT_BYTES
        ):
            raise ValueError("unsupported rendered text")
        native = _native_boundary_decoder(tokenizer, backend, turn["boundary"])
        canonical_end = _canonical_end(previous, conversation, rendered_text)
        old_text = None
        raw_length = None
        raw_digest = None
        if (
            native is not None
            and canonical_end is not None
            and previous.message_count + 1 < len(conversation)
            and _get(conversation[previous.message_count + 1], "role") == "tool"
        ):
            # The journal authenticates the exact old IDs and their equivalent
            # canonical render. Both contain the complete terminal chat marker.
            length = canonical_end
            reconstructed = True
        else:
            witness = _decode_witness(turn["identity"].tokenizer, previous)
            if witness is None:
                old_text = _retained_text(
                    tokenizer,
                    previous,
                    rendered_text,
                    backend,
                    turn["identity"].tokenizer,
                    preview=state.get("cache_reuse_preview", False),
                )
                raw_length = len(old_text)
                raw_prefix_matches = rendered_text.startswith(old_text)
            else:
                raw_length, raw_digest = witness
                raw_prefix_matches = (
                    len(rendered_text) >= raw_length
                    and hashlib.sha256(rendered_text[:raw_length].encode()).digest()
                    == raw_digest
                )
            reconstructed = not raw_prefix_matches
            length = canonical_end if reconstructed else raw_length
            if length is None or len(rendered_text) <= length:
                reason = (
                    "canonical_history_changed"
                    if reconstructed and previous.canonical_prefix_sha256 is not None
                    else "incremental_rendered_prefix_changed"
                )
                _report(state, reason)
                return None
        suffix_text = rendered_text[length:]
        started = time.monotonic_ns() if preview_timings is not None else 0
        suffix, tool_ranges, query_ranges = _encode_suffix(
            tokenizer,
            None
            if state.get("cache_reuse_preview") or state.get("compaction_prepare")
            else native,
            turn,
            conversation,
            previous,
            suffix_text,
            kwargs,
        )
        _preview_time(preview_timings, "suffix_tokenize", started)
        if _decode(tokenizer, suffix) != suffix_text:
            _report(state, "nonlossless_text_roundtrip")
            return None
        proposal = _append(turn, suffix, previous)
        if proposal.tokens is None:
            _report(state, proposal.reason)
            return None
        ids = list(proposal.tokens)
        if native is not None:
            # The authenticated native ByteLevel decoder concatenates bytes and
            # decodes UTF-8. UTF-8 cannot combine across the ASCII terminal '>'
            # byte, even if the suffix starts with invalid continuation bytes.
            # Check both the actual public decoder and its pinned native basis.
            at_boundary = [turn["boundary"], *suffix]
            expected = "<|im_end|>" + suffix_text
            matches = (
                native.decode(at_boundary, skip_special_tokens=False) == expected
                and _decode(tokenizer, at_boundary) == expected
            )
        else:
            joined = _decode(tokenizer, ids)
            # A raw witness still works when the canonical render rewrote XML.
            same_prefix = (
                joined.startswith(old_text)
                if old_text is not None
                else hashlib.sha256(joined[:raw_length].encode()).digest() == raw_digest
            )
            matches = (
                same_prefix
                and len(joined) == raw_length + len(suffix_text)
                and joined.endswith(suffix_text)
            )
        if not matches:
            _report(state, "incremental_decoded_text_changed")
            return None
        turn["incremental_prompt"] = proposal.tokens
        turn["incremental_previous"] = previous
        if tool_ranges:
            turn["tool_prefill_ranges"] = tool_ranges
            turn["tool_prefill_prefix"] = len(previous.tokens)
        if query_ranges:
            turn["query_prefill_ranges"] = query_ranges
        _report(
            state,
            "rendered_assistant_prefix_preserved"
            if reconstructed
            else "incremental_suffix_encoded",
            previous_tokens=len(previous.tokens),
            suffix_tokens=len(suffix),
            admitted_tokens=len(ids),
        )
        return ids
    except Exception:  # noqa: BLE001 - no IDs were returned; use the original tokenizer
        _report(state, "incremental_unavailable")
        return None


def rendered(state, serving, engine_inputs):
    turn = (state or {}).get("token_continuation")
    if turn is None:
        return engine_inputs
    try:
        if turn.get("tokenizer_check_pending"):
            _authenticate_render_tokenizer(turn, _backend_identity(turn["tokenizer"]))
        if turn.get("failed") or not turn["template_supported"]:
            raise ValueError("unsupported template")
        if len(engine_inputs) != 1 or not isinstance(engine_inputs[0], dict):
            raise ValueError("unsupported input")
        item = engine_inputs[0]
        # Masks/offsets/embeddings cannot be copied across a new segmentation.
        if item.get("type") != "token" or set(item) - {
            "type",
            "prompt_token_ids",
            "prompt",
            "cache_salt",
            "arrival_time",
        }:
            raise ValueError("unsupported input metadata")
        current = serving._extract_prompt_components(item).token_ids
        if (
            not isinstance(current, list)
            or not current
            or len(current) > turn["ledger"].max_tokens
        ):
            raise ValueError("unsupported input length")
        if (
            item.get("cache_salt", turn["identity"].cache_salt)
            != turn["identity"].cache_salt
        ):
            raise ValueError("cache identity mismatch")
        turn["prompt"] = array("i", current)
        incremental = turn.get("incremental_prompt")
        if incremental is not None:
            previous = turn["incremental_previous"]
            max_len = _get(
                _get(serving, "model_config"),
                "max_model_len",
                turn["ledger"].max_tokens,
            )
            if (
                not turn["ledger"].verify_rendered_basis(turn["lease"], previous)
                or not incremental.matches_array(turn["prompt"])
                or len(current) >= max_len
            ):
                raise ValueError("incremental admission changed")
            return engine_inputs
        observation = turn.pop("canonical_prefill_observation", None)
        if observation is not None and observation[0] == turn["prompt"]:
            _, queries, tools = observation
            if queries is not None:
                turn["query_prefill_ranges"] = queries
            if tools is not None:
                turn["tool_prefill_prefix"], turn["tool_prefill_ranges"] = tools
        previous = turn["ledger"].get_record(turn["identity"])
        if previous is None:
            _report(state, "no_previous_journal")
            return engine_inputs
        count = previous.message_count
        messages = turn["messages"]
        if (
            type(count) is not int
            or count >= len(messages)
            or _digest(messages[:count]) != previous.history_identity
        ):
            _report(state, "history_changed")
            return engine_inputs
        # The immediately following message must be the answer actually sent.
        if (
            _get(messages[count], "role") != "assistant"
            or _output_digest(messages[count], previous) != previous.output_identity
        ):
            _report(state, "output_changed")
            return engine_inputs
        old = previous.tokens
        if len(current) >= len(old) and all(a == b for a, b in zip(old, current)):
            _report(
                state,
                "already_exact",
                previous_tokens=len(old),
                current_tokens=len(current),
            )
            return engine_inputs
        tokenizer = turn["tokenizer"]
        raw_text = _decode(tokenizer, old)
        canonical = tokenizer.encode(raw_text, add_special_tokens=False)
        if _decode(tokenizer, canonical) != raw_text:
            _report(state, "nonlossless_text_roundtrip")
            return engine_inputs
        proposal = turn["ledger"].propose(
            turn["identity"],
            current,
            canonical_previous_ids=canonical,
            history_identity=previous.history_identity,
            output_identity=previous.output_identity,
            boundary_token_ids={turn["boundary"]},
            history_unchanged=True,
            output_unchanged=True,
            configuration_unchanged=True,
            lease=turn["lease"],
        )
        if proposal.tokens is None:
            _report(
                state,
                proposal.reason,
                previous_tokens=len(old),
                canonical_tokens=len(canonical),
                current_tokens=len(current),
            )
            return engine_inputs
        replacement = list(proposal.tokens)
        max_len = _get(
            _get(serving, "model_config"), "max_model_len", turn["ledger"].max_tokens
        )
        if len(replacement) >= max_len or _decode(tokenizer, replacement) != _decode(
            tokenizer, current
        ):
            _report(state, "changed_text_or_context_limit")
            return engine_inputs
        result = [{**item, "prompt_token_ids": replacement}]
        turn["prompt"] = array("i", replacement)
        prefix = turn.pop("tool_prefill_prefix", None)
        keep_tools = prefix is not None and prefix >= len(canonical)
        delta = len(old) - len(canonical)
        for key in ("query_prefill_ranges", "tool_prefill_ranges"):
            ranges = turn.pop(key, None)
            if (
                ranges
                and (key != "tool_prefill_ranges" or keep_tools)
                and all(
                    start == end == 0 or start >= len(canonical)
                    for _, start, end in ranges
                )
            ):
                turn[key] = [
                    (index, start + delta, end + delta)
                    if start
                    else (index, start, end)
                    for index, start, end in ranges
                ]
        if keep_tools and "tool_prefill_ranges" in turn:
            turn["tool_prefill_prefix"] = prefix + delta
        _report(
            state,
            "preserved_generated_tokens",
            previous_tokens=len(old),
            canonical_tokens=len(canonical),
            current_tokens=len(current),
            admitted_tokens=len(replacement),
        )
        return result
    except Exception:  # noqa: BLE001 - retain canonical input on unsupported journal data
        # All proposals were constructed privately. The original input has not
        # been touched, so fallback cannot submit a partly rewritten prompt.
        turn["failed"] = True
        _report(state, "render_unavailable")
        if turn.get("incremental_prompt") is not None:
            # The HF renderer already returned these IDs. Reject instead of
            # silently submitting a proposal whose lease or metadata changed.
            raise ValueError(
                "incremental prompt admission is no longer valid"
            ) from None
        return engine_inputs


def input_processor(state, ids):
    turn = (state or {}).get("token_continuation")
    if turn is not None:
        prompt = turn.get("prompt")
        try:
            turn["admitted"] = (
                prompt is not None
                and isinstance(ids, (list, tuple, array, range))
                and len(prompt) == len(ids)
                and prompt == array("i", ids)
            )
        except (ValueError, TypeError, OverflowError):
            turn["admitted"] = False
        if not turn["admitted"]:
            turn["failed"] = True
            _report(state, "input_processor_changed")
            if turn.get("incremental_prompt") is not None:
                raise ValueError("incremental prompt changed during input processing")


def output(state, result):
    turn = (state or {}).get("token_continuation")
    if turn is None or turn.get("failed"):
        return
    try:
        outputs = result.outputs
        if len(outputs) != 1 or outputs[0].index != 0 or turn["terminal"]:
            raise ValueError("unsupported output layout")
        row = outputs[0]
        ids = row.token_ids
        if any(type(value) is not int or not 0 <= value <= 2147483647 for value in ids):
            raise ValueError("unsupported output IDs")
        if (
            len(turn.get("prompt", ())) + len(turn["output"]) + len(ids)
            > turn["ledger"].max_tokens
        ):
            raise ValueError("output budget exceeded")
        turn["output"].extend(ids)
        if row.finish_reason is not None:
            turn["terminal"] = row.finish_reason in {"stop", "tool_calls"}
            if not turn["terminal"]:
                turn["failed"] = True
    except Exception:  # noqa: BLE001 - retain canonical input on unsupported journal data
        turn["failed"] = True


def delivered(state, delta):
    turn = (state or {}).get("token_continuation")
    if turn is None or turn.get("failed"):
        return
    try:
        for field in ("content", "reasoning"):
            value = _get(delta, field)
            if field == "reasoning" and value is None:
                value = _get(delta, "reasoning_content")
            if value is not None:
                if not isinstance(value, str):
                    raise TypeError("unsupported delta")
                turn[field].append(value)
                turn["bytes"] += len(value.encode())
        for item in _get(delta, "tool_calls") or ():
            index = _get(item, "index")
            if type(index) is not int or not 0 <= index < 64:
                raise TypeError("unsupported tool index")
            call = turn["tools"].setdefault(
                index,
                {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            for field in ("id", "type"):
                value = _get(item, field)
                if value is not None:
                    if not isinstance(value, str):
                        raise TypeError("unsupported tool field")
                    call[field] = value
                    turn["bytes"] += len(value.encode())
            for field in ("name", "arguments"):
                value = _get(_get(item, "function") or {}, field)
                if value is not None:
                    if not isinstance(value, str):
                        raise TypeError("unsupported tool function")
                    call["function"][field] += value
                    turn["bytes"] += len(value.encode())
        if turn["bytes"] > MAX_TEXT_BYTES:
            raise ValueError("output metadata budget exceeded")
    except Exception:  # noqa: BLE001 - retain canonical input on unsupported journal data
        turn["failed"] = True


def full_choices(state, choices):
    # Non-streamed output has a different ID accounting contract and is not
    # admitted by begin(). Keep the hook explicit for future support.
    return None


def _preview_render_binding(serving, tokenizer, effective_kwargs):
    # The versioned template and render defaults must still be the ones used by
    # the canonical renderer. Any unsupported renderer bypasses this cache.
    try:
        online = serving.online_renderer
        if (
            online.renderer is not serving.renderer
            or serving.renderer.tokenizer is not tokenizer
        ):
            return None
        template_text = online.chat_template
        if template_text is None:
            template_text = tokenizer.chat_template
        if (
            not isinstance(template_text, str)
            or hashlib.sha256(template_text.encode()).hexdigest() != TEMPLATE_SHA256
        ):
            return None
        return (
            id(serving),
            id(online),
            id(serving.renderer),
            id(tokenizer),
            serving.model_config.max_model_len,
            _digest(
                {
                    "template": template_text,
                    "tokenizer_template": tokenizer.chat_template,
                    "serving_template": serving.chat_template,
                    "content_format": online.chat_template_content_format,
                    "online_defaults": online.default_chat_template_kwargs,
                    "effective_kwargs": effective_kwargs,
                }
            ),
        )
    except (AttributeError, TypeError, ValueError):
        return None


async def prepare_cache_reuse(serving, request, *, cache_key=None, timings=None):
    """Render the real next streaming request without acquiring a turn lease."""
    try:
        import qwen_radiance_request_timeline as timeline
    except ModuleNotFoundError as error:
        if error.name != "qwen_radiance_request_timeline":
            raise
        from qwen_r9700_lab import radiance_request_timeline as timeline

    tokenizer = serving.renderer.tokenizer
    if tokenizer is None:
        raise ValueError("cache preview tokenizer unavailable")
    effective_kwargs = serving._effective_chat_template_kwargs(request)
    binding = (
        _preview_render_binding(serving, tokenizer, effective_kwargs)
        if cache_key is not None
        else None
    )
    cached = _prepared_previews.pop(cache_key, None) if binding is not None else None
    if cached is not None:
        deadline, previous_binding, previous_tokenizer, prepared, current = cached
        if time.monotonic() < deadline and binding == previous_binding:
            started = time.monotonic_ns()
            try:
                active_tokenizer, _ = await asyncio.to_thread(
                    _tokenizer_identity, tokenizer
                )
                valid = (
                    active_tokenizer == previous_tokenizer
                    and binding
                    == _preview_render_binding(
                        serving,
                        tokenizer,
                        serving._effective_chat_template_kwargs(request),
                    )
                    and current()
                )
            except (AttributeError, OSError, TypeError, ValueError):
                valid = False
            finally:
                _preview_time(timings, "prepared_token_validation", started)
            if valid:
                _prepared_previews[cache_key] = cached
                started = time.monotonic_ns()
                tokens = prepared.tolist()
                _preview_time(timings, "prepared_tokens_reused", started)
                return tokens, current
    state = {"cache_reuse_preview": True, "observed": set(), "preview_timings": timings}
    context_token = timeline._request.set(state)
    try:
        timeline.prefix_begin(request, tokenizer, effective_kwargs)
        turn = state.get("token_continuation")
        still_current = state.get("cache_preview_current")
        if turn is None or still_current is None:
            raise ValueError("cache preview continuation unavailable")

        started = time.monotonic_ns()
        try:
            result = await serving.render_chat_request(request)
        finally:
            _preview_time(timings, "render_and_tokenize", started)
        if not isinstance(result, tuple) or len(result) != 2:
            raise ValueError("cache preview rendering failed")
        started = time.monotonic_ns()
        items = timeline.prefix_rendered(serving, result[1])
        _preview_time(timings, "continuation_finalize", started)
        started = time.monotonic_ns()
        current = still_current()
        _preview_time(timings, "journal_revalidate", started)
        if (
            not isinstance(items, list)
            or len(items) != 1
            or items[0].get("type") != "token"
            or turn.get("failed")
            or not turn["template_supported"]
            or not current
        ):
            raise ValueError("cache preview admission changed")
        tokens = serving._extract_prompt_components(items[0]).token_ids
        if (
            not isinstance(tokens, list)
            or not tokens
            or len(tokens) >= serving.model_config.max_model_len
            or any(type(token) is not int or not 0 <= token < 2**31 for token in tokens)
        ):
            raise ValueError("cache preview tokens unavailable")
        if binding is not None and binding == _preview_render_binding(
            serving, tokenizer, effective_kwargs
        ):
            if len(_prepared_previews) >= _PREPARED_PREVIEW_LIMIT:
                del _prepared_previews[next(iter(_prepared_previews))]
            _prepared_previews[cache_key] = (
                time.monotonic() + _PREPARED_PREVIEW_SECONDS,
                binding,
                turn["identity"].tokenizer,
                array("I", tokens),
                still_current,
            )
        return tokens, still_current
    finally:
        timeline._request.reset(context_token)


async def prepare_compaction(serving, request, instruction, context_window):
    """Prepare a checkpoint using the same authenticated token history as chat.

    This is CPU-only preparation. It neither submits a model request nor commits
    or replaces the journal. In particular, cancellation of the preceding turn
    leaves its earlier completed journal available for an unchanged prefix.
    """
    try:
        import qwen_radiance_request_timeline as timeline
    except ModuleNotFoundError as error:
        if error.name != "qwen_radiance_request_timeline":
            raise
        from qwen_r9700_lab import radiance_request_timeline as timeline

    if (
        not isinstance(instruction, str)
        or not instruction
        or len(instruction.encode()) > 262_144
        or any(control in instruction for control in ("<|think", "<|im_"))
        or type(context_window) is not int
        or not 1 <= context_window <= journal.MAX_TOKENS
    ):
        raise ValueError("invalid compaction preparation parameters")
    tokenizer = serving.renderer.tokenizer
    if tokenizer is None:
        raise ValueError("compaction tokenizer is unavailable")
    capacity = min(context_window, serving.model_config.max_model_len)
    history_messages = request.messages
    if not isinstance(history_messages, list) or not history_messages:
        raise ValueError("compaction history is empty")
    continuation_request = request.model_copy(
        update={
            "messages": [*history_messages, {"role": "user", "content": instruction}],
            "stream": True,
            "add_generation_prompt": True,
            "add_special_tokens": False,
        }
    )
    history_request = continuation_request.model_copy(
        update={
            "messages": history_messages,
            "add_generation_prompt": False,
        }
    )
    chat = _get(_get(request, "kv_transfer_params") or {}, "qwen_chat") or {}
    identities = {
        name: value
        for name, value in (
            ("chat_id", _get(chat, "id")),
            ("generation", _get(chat, "generation")),
        )
        if isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    }
    state = {"identities": identities, "observed": set(), "compaction_prepare": True}
    context_token = timeline._request.set(state)
    turn = None
    try:
        timeline.prefix_begin(
            continuation_request,
            tokenizer,
            serving._effective_chat_template_kwargs(continuation_request),
        )
        turn = state.get("token_continuation")
        if turn is None:
            raise ValueError("compaction continuation contract is unavailable")
        previous = turn["ledger"].get_record(turn["identity"])

        async def render(render_request):
            # The two renderings share a lease and its immutable base version,
            # but each has its own verified suffix and admission checks.
            for name in (
                "incremental_prompt",
                "incremental_previous",
                "tool_prefill_ranges",
                "tool_prefill_prefix",
            ):
                turn.pop(name, None)
            result = await serving.render_chat_request(render_request)
            if not isinstance(result, tuple) or len(result) != 2:
                raise ValueError("compaction prompt rendering failed")
            if not turn.get("template_supported"):
                raise ValueError("compaction template is not authenticated")
            admitted = timeline.prefix_rendered(serving, result[1])
            if turn.get("failed"):
                raise ValueError("compaction token history is not authenticated")
            if not isinstance(admitted, list) or len(admitted) != 1:
                raise ValueError("compaction needs one text prompt")
            ids = serving._extract_prompt_components(admitted[0]).token_ids
            if (
                not isinstance(ids, list)
                or not ids
                or len(ids) > capacity
                or any(
                    type(value) is not int or not 0 <= value < 2**31 for value in ids
                )
            ):
                raise ValueError("invalid compaction prompt tokens")
            return ids

        history = await render(history_request)
        continuation = await render(continuation_request)
        if len(history) > len(continuation) or history != continuation[: len(history)]:
            raise ValueError("checkpoint instructions changed the historical prompt")

        open_header = tokenizer.encode(
            "<|im_start|>assistant\n<think>\n", add_special_tokens=False
        )
        closed_header = tokenizer.encode(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            add_special_tokens=False,
        )
        if not open_header or not closed_header:
            raise ValueError("compaction generation boundary is unavailable")
        if continuation[-len(closed_header) :] == closed_header:
            prompt = continuation
        elif continuation[-len(open_header) :] == open_header:
            prompt = continuation[: -len(open_header)] + closed_header
        else:
            raise ValueError("unrecognized compaction generation boundary")
        if len(prompt) > capacity:
            raise ValueError("compaction prompt exceeds the model context")
        reason = state.get("token_continuation_reason", "canonical_fallback")
        preserved = 0
        if (
            previous is not None
            and reason
            in {
                "incremental_suffix_encoded",
                "rendered_assistant_prefix_preserved",
                "already_exact",
                "preserved_generated_tokens",
            }
            and list(previous.tokens) == prompt[: len(previous.tokens)]
        ):
            preserved = len(previous.tokens)
            reason = "generated_prefix_preserved"
        _report(
            state,
            "compaction_prefix_prepared",
            previous_tokens=preserved,
            historical_tokens=len(history),
            admitted_tokens=len(prompt),
            preparation_reason=reason,
        )
        return {
            "contract": "radiance-compaction-prefix-v1",
            "prompt": prompt,
            "historical_tokens": len(history),
            "continuation": {
                "reason": reason,
                "preserved_tokens": preserved,
                # Computing this counter must not re-encode retained history.
                "canonical_tokens": None if preserved else len(history),
            },
        }
    finally:
        if turn is not None:
            turn["ledger"].abort(turn["lease"])
        timeline._request.reset(context_token)


def finish(state, complete):
    turn = (state or {}).pop("token_continuation", None)
    if turn is None:
        return
    ledger, lease = turn["ledger"], turn["lease"]
    try:
        ids = turn["output"]
        if not (
            complete
            and turn["terminal"]
            and turn["admitted"]
            and not turn.get("failed")
            and ids
            and ids[-1] == turn["boundary"]
        ):
            ledger.abort(lease)
            return _report(state, "incomplete_answer")
        fields = {
            "content": "".join(turn["content"]),
            "reasoning": "".join(turn["reasoning"]),
            "tool_calls": [turn["tools"][i] for i in sorted(turn["tools"])],
        }
        try:
            canonical = _completed_canonical_prefix(turn, fields)
            if canonical is None and turn.get("render_context") is not None:
                _report(state, "raw_assistant_correspondence_unverified")
        except Exception:  # noqa: BLE001 - a witness is optional, never infer it.
            canonical = None
            _report(state, "canonical_render_unavailable")
        saved = ledger.record_completed(
            lease,
            turn["prompt"],
            ids,
            history_identity=turn["history"],
            output_identity=_output_digest(fields),
            message_count=turn["message_count"],
            processed_tokens=None,
            canonical_prefix_sha256=hashlib.sha256(canonical.encode()).hexdigest()
            if canonical is not None
            else None,
            canonical_prefix_characters=len(canonical)
            if canonical is not None
            else None,
            output_identity_format="json_semantics_v1",
        )
        _report(state, "journal_saved" if saved else "journal_unavailable")
    except Exception:  # noqa: BLE001 - retain canonical input on unsupported journal data
        ledger.abort(lease)
        _report(state, "journal_unavailable")
