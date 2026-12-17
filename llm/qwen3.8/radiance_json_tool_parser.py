"""Parse Qwen tool-call wrappers around JSON without splitting quoted values."""

from __future__ import annotations

import json

import regex
from vllm.entrypoints.chat_utils import make_tool_call_id
from vllm.entrypoints.openai.engine.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser
from vllm.tool_parsers.utils import partial_tag_overlap

_OPEN = "<tool_call>"
_CLOSE = "</tool_call>"
_TERMINALS = ("<|im_end|>", "<|endoftext|>")
_WHITESPACE = " \t\r\n"
_CALL_PREFIX = regex.compile(
    r'\{\s*"name"\s*:\s*("(?:[^"\\]|\\.)*")\s*,\s*"arguments"\s*:\s*(?=\{)',
    regex.ASCII,
)


def _decode_call(body):
    def unique_fields(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON field")
        return result

    def invalid_constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    try:
        call = json.loads(
            body, object_pairs_hook=unique_fields, parse_constant=invalid_constant
        )
    except (ValueError, RecursionError):
        return None
    if not isinstance(call, dict) or set(call) != {"name", "arguments"}:
        return None
    name, arguments = call.get("name"), call.get("arguments")
    if not isinstance(name, str) or not name or not isinstance(arguments, dict):
        return None
    try:
        encoded = json.dumps(
            arguments, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        )
        name.encode("utf-8")
        encoded.encode("utf-8")
    except ValueError:
        return None
    return FunctionCall(name=name, arguments=encoded)


class _ObjectBoundary:
    def __init__(self):
        self.depth = 0
        self.quoted = False
        self.escaped = False

    def consume(self, text):
        """Return the ending index when the object closes, including its brace."""
        for index, char in enumerate(text):
            if self.quoted:
                if self.escaped:
                    self.escaped = False
                elif char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.quoted = False
            elif char == '"':
                self.quoted = True
            elif char in "{[":
                self.depth += 1
            elif char in "}]":
                self.depth -= 1
                if self.depth == 0:
                    return index + 1
        return None


class _Call:
    def __init__(self, index, streaming):
        self.index = index
        self.body = []
        self.boundary = _ObjectBoundary()
        self.body_closed = False
        self.prefix = "" if streaming else None
        self.arguments = None
        self.name = None

    def _delta(self, *, name=None, arguments=None):
        function = DeltaFunctionCall(name=name, arguments=arguments).model_dump(
            exclude_none=True
        )
        if name is None:
            return DeltaToolCall(index=self.index, function=function)
        return DeltaToolCall(
            index=self.index, id=make_tool_call_id(), type="function", function=function
        )

    def consume_body(self, text, deltas):
        end = self.boundary.consume(text)
        piece = text[:end] if end is not None else text
        self.body.append(piece)
        if self.prefix is not None:
            self.prefix += piece
            match = _CALL_PREFIX.match(self.prefix, partial=True)
            if match is None:
                self.prefix = None
            elif not match.partial:
                try:
                    name = json.loads(match[1])
                except ValueError:
                    name = ""
                piece = self.prefix[match.end() :]
                self.prefix = None
                if name:
                    self.name = name
                    self.arguments = _ObjectBoundary()
                    deltas.append(self._delta(name=name))
            else:
                piece = ""
        if self.arguments is not None and piece:
            arguments_end = self.arguments.consume(piece)
            if arguments_end is not None:
                # Pi validates the complete argument JSON. Hold its final brace
                # until the envelope is checked and the wrapper really closes.
                piece = piece[: arguments_end - 1]
                self.arguments = None
            if piece:
                deltas.append(self._delta(arguments=piece))
        self.body_closed = end is not None
        return text[end:] if self.body_closed else ""

    def finalize(self, deltas):
        body = "".join(self.body)
        call = _decode_call(body)
        if call is not None and deltas is not None:
            if self.name is None:
                # JSON permits either key order. Buffer noncanonical envelopes
                # so provisional deltas cannot use a nested name or arguments.
                deltas.append(self._delta(name=call.name, arguments=call.arguments))
            else:
                deltas.append(self._delta(arguments="}"))
        return call, _OPEN in body or _CLOSE in body


class _Stream:
    def __init__(self):
        self.carry = ""
        self.pending_open = False
        self.open_space = ""
        self.active = None
        self.next_index = 0
        self.invalid = False

    def _finish_call(self, deltas, calls, usage, *, explicit):
        result, marker_in_json = self.active.finalize(deltas)
        if result is None:
            self.invalid = True
            if usage is not None:
                usage.invalidate_json_tool_boundaries()
            return False
        if usage is not None:
            if marker_in_json or not explicit:
                usage.invalidate_json_tool_boundaries()
            else:
                usage.observe_json_tool_end(self.active.index)
        if deltas is None:
            calls.append(ToolCall(type="function", function=result))
        self.active = None
        return True

    def _start_call(self, deltas, usage):
        self.active = _Call(self.next_index, deltas is not None)
        if usage is not None:
            usage.observe_json_tool_start(self.next_index)
        self.next_index += 1

    def consume(self, text, *, deltas=None, usage=None):
        text = self.carry + text
        self.carry = ""
        visible = ""
        calls = []
        while text and not self.invalid:
            if self.pending_open:
                opening = text.lstrip(_WHITESPACE)
                if self.active is None and not self.next_index:
                    self.open_space += text[: len(text) - len(opening)]
                if not opening:
                    break
                self.pending_open = False
                if opening.startswith("{"):
                    if self.active is not None and not self._finish_call(
                        deltas, calls, usage, explicit=False
                    ):
                        break
                    self._start_call(deltas, usage)
                elif self.active is not None:
                    self.invalid = True
                    break
                else:
                    # A literal wrapper in prose must not consume the index
                    # or prevent a later real tool call from being parsed.
                    if not self.next_index:
                        visible += _OPEN + self.open_space
                    if usage is not None:
                        usage.invalidate_json_tool_boundaries()
                self.open_space = ""
                text = opening
            elif self.active is None:
                start = text.find(_OPEN)
                if start < 0:
                    overlap = partial_tag_overlap(text, _OPEN)
                    self.carry = text[-overlap:] if overlap else ""
                    if not self.next_index:
                        visible += text[: len(text) - overlap]
                    break
                if not self.next_index:
                    visible += text[:start]
                text = text[start + len(_OPEN) :]
                self.pending_open = True
            elif not self.active.body_closed:
                text = self.active.consume_body(text, deltas)
                if not self.active.body_closed:
                    break
            else:
                text = text.lstrip(_WHITESPACE)
                if text.startswith(_CLOSE):
                    if not self._finish_call(deltas, calls, usage, explicit=True):
                        break
                    text = text[len(_CLOSE) :]
                elif text.startswith(_OPEN):
                    # Require an object after the next opener before accepting
                    # it as proof of the boundary of the preceding object.
                    text = text[len(_OPEN) :]
                    self.pending_open = True
                elif _CLOSE.startswith(text) or _OPEN.startswith(text):
                    self.carry = text
                    break
                else:
                    self.invalid = True
        if self.invalid and usage is not None:
            usage.invalidate_json_tool_boundaries()
        return visible, calls

    def finish(self, deltas=None, usage=None, *, trusted_end=False):
        if (
            trusted_end
            and self.active is not None
            and self.active.body_closed
            and not self.pending_open
            and not self.carry
            and not self.invalid
        ):
            self._finish_call(deltas, [], usage, explicit=False)
        if self.next_index:
            return ""
        if self.pending_open:
            return _OPEN + self.open_space
        return self.carry


class RadianceJsonToolParser(Hermes2ProToolParser):
    engine_based_streaming = True
    _qwen_monitors_json_tool_calls = True

    def __init__(self, tokenizer, tools=None):
        super().__init__(tokenizer, tools)
        self._json_stream = _Stream()
        self._terminal_ids = {
            token_id: token
            for token in _TERMINALS
            if (token_id := tokenizer.convert_tokens_to_ids(token)) is not None
            and tokenizer.convert_ids_to_tokens(token_id) == token
        }
        self._sampled_terminal = False

    def extract_tool_calls(self, model_output, request):
        if request.tool_choice == "none":
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output or None
            )
        stream = _Stream()
        content, calls = stream.consume(model_output)
        content += stream.finish()
        return ExtractedToolCallInformation(
            tools_called=bool(calls),
            tool_calls=calls,
            content=content or None,
        )

    def extract_tool_calls_streaming(
        self,
        previous_text,
        current_text,
        delta_text,
        previous_token_ids,
        current_token_ids,
        delta_token_ids,
        request,
    ):
        if request.tool_choice == "none":
            return DeltaMessage(content=delta_text) if delta_text else None
        if delta_token_ids:
            terminal = self._terminal_ids.get(delta_token_ids[-1])
            self._sampled_terminal = terminal is not None
            if terminal is not None:
                delta_text = delta_text.removesuffix(terminal)
        deltas = []
        content, _ = self._json_stream.consume(
            delta_text,
            deltas=deltas,
            usage=getattr(self, "_qwen_generated_blocks", None),
        )
        if content or deltas:
            return DeltaMessage(content=content or None, tool_calls=deltas)
        return None

    def finish_streaming(self):
        deltas = []
        content = self._json_stream.finish(
            deltas,
            getattr(self, "_qwen_generated_blocks", None),
            trusted_end=self._sampled_terminal,
        )
        if content or deltas:
            return DeltaMessage(content=content or None, tool_calls=deltas)
        return None


ToolParserManager.register_module("radiance_json", module=RadianceJsonToolParser)
