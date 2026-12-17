import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(scope="module")
def parser_class():
    pytest.importorskip("vllm", reason="requires the Radiance vLLM runtime")
    path = (
        Path(__file__).resolve().parents[1]
        / "runtime/radiance/radiance_json_tool_parser.py"
    )
    spec = importlib.util.spec_from_file_location("radiance_json_tool_parser", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RadianceJsonToolParser


@pytest.fixture(scope="module")
def compact_parser_class():
    pytest.importorskip("vllm", reason="requires the Radiance vLLM runtime")
    runtime = Path(__file__).resolve().parents[1] / "runtime/radiance"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.syspath_prepend(str(runtime))
        module = importlib.import_module("radiance_compact_json_tool_parser")
    return module.RadianceCompactJsonToolParser


def _parser(parser_class):
    terminals = {"<|im_end|>": 248046}
    return parser_class(
        SimpleNamespace(
            convert_tokens_to_ids=terminals.get,
            convert_ids_to_tokens={value: key for key, value in terminals.items()}.get,
        )
    )


def _raw_call(name, arguments):
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def _stream(parser, text, width, *, choice="auto", eos=False):
    request = SimpleNamespace(tool_choice=choice)
    visible = []
    calls = {}

    def collect(delta):
        if delta is not None:
            visible.append(delta.content or "")
            for tool in delta.tool_calls or []:
                fragments = calls.setdefault(tool.index, {"name": "", "arguments": []})
                fragments["name"] += tool.function.name or ""
                if tool.function.arguments:
                    fragments["arguments"].append(tool.function.arguments)

    for offset in range(0, len(text), width):
        terminal = [248046] if eos and offset + width >= len(text) else []
        collect(
            parser.extract_tool_calls_streaming(
                "", "", text[offset : offset + width], [], [], terminal, request
            )
        )
    collect(parser.finish_streaming())
    return "".join(visible), list(calls.values())


@pytest.mark.parametrize("width", [1, 7, 4096])
def test_quoted_markers_and_nested_arguments_stream_as_two_calls(parser_class, width):
    expected = [
        (
            "run_shell_command",
            {"command": "printf '%s\\n' '<tool_call>' '</tool_call>'"},
        ),
        ("manage_task_plan", {"steps": [{"title": 'Unicode café with quotes: "x"'}]}),
    ]
    raw = "I’ll check.\n" + "\n".join(_raw_call(*call) for call in expected)
    visible, streamed = _stream(_parser(parser_class), raw, width)
    assert visible == "I’ll check.\n"
    assert [
        (call["name"], json.loads("".join(call["arguments"]))) for call in streamed
    ] == expected
    if width == 1:
        assert all(len(call["arguments"]) > 2 for call in streamed)

    full = _parser(parser_class).extract_tool_calls(
        raw, SimpleNamespace(tool_choice="auto")
    )
    assert full.content == visible
    assert [
        (call.function.name, json.loads(call.function.arguments))
        for call in full.tool_calls
    ] == expected


@pytest.mark.parametrize(
    "raw",
    [
        '<tool_call>{"name":"check","arguments":{}}',
        '<tool_call>{"name":"check","arguments":{},"extra":null}</tool_call>',
        '<tool_call>{"name":"check","arguments":{},"name":"other"}</tool_call>',
        '<tool_call>{"name":"check","arguments":{"x":1e400}}</tool_call>',
        r'<tool_call>{"name":"check","arguments":{"text":"\ud800"}}</tool_call>',
    ],
)
def test_invalid_envelope_never_completes_argument_stream(parser_class, raw):
    _, streamed = _stream(_parser(parser_class), raw, 1)
    assert len(streamed) == 1
    with pytest.raises(json.JSONDecodeError):
        json.loads("".join(streamed[0]["arguments"]))
    full = _parser(parser_class).extract_tool_calls(
        raw, SimpleNamespace(tool_choice="auto")
    )
    assert not full.tool_calls


@pytest.mark.parametrize("choice", ["auto", "none"])
def test_partial_wrapper_in_answer_is_preserved_on_finish(parser_class, choice):
    text = "The literal starts with <tool_"
    assert _stream(_parser(parser_class), text, 1, choice=choice) == (text, [])


@pytest.mark.parametrize("width", [1, 7, 4096])
def test_literal_openers_do_not_poison_later_calls(parser_class, width):
    prefix = "Use <tool_call> blocks or <tool_call> tags.\n"
    raw = prefix + _raw_call("archive_search", {"query": "sample"})
    visible, streamed = _stream(_parser(parser_class), raw, width)
    assert visible == prefix
    assert len(streamed) == 1
    assert json.loads("".join(streamed[0]["arguments"])) == {"query": "sample"}


@pytest.mark.parametrize("width", [1, 7, 4096])
def test_complete_object_followed_by_call_or_terminal_needs_no_closer(
    parser_class, width
):
    first = _raw_call("archive_search", {"query": "first"}).removesuffix("</tool_call>")
    second = _raw_call("archive_search", {"query": "second"}).removesuffix(
        "</tool_call>"
    )
    _, streamed = _stream(_parser(parser_class), first + second, width, eos=True)
    assert [json.loads("".join(call["arguments"])) for call in streamed] == [
        {"query": "first"},
        {"query": "second"},
    ]


@pytest.mark.parametrize("suffix", ["</tool_", "<tool_call> text", "other text"])
def test_terminal_does_not_accept_unknown_suffix_after_object(parser_class, suffix):
    raw = _raw_call("archive_search", {"query": "sample"}).removesuffix("</tool_call>")
    _, streamed = _stream(_parser(parser_class), raw + suffix, 1, eos=True)
    assert len(streamed) == 1
    with pytest.raises(json.JSONDecodeError):
        json.loads("".join(streamed[0]["arguments"]))


def test_terminal_does_not_accept_incomplete_json_envelope(parser_class):
    raw = '<tool_call>{"name":"archive_search","arguments":{"query":"sample"}'
    _, streamed = _stream(_parser(parser_class), raw, 1, eos=True)
    assert len(streamed) == 1
    with pytest.raises(json.JSONDecodeError):
        json.loads("".join(streamed[0]["arguments"]))


def _tool(name, parameters=None, **kwargs):
    return {
        "type": "function",
        "function": {"name": name, "parameters": parameters, **kwargs},
    }


def _request(tools, tool_choice="auto", **kwargs):
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    return ChatCompletionRequest(
        model="radiance",
        messages=[{"role": "user", "content": "Synthetic tool request"}],
        tools=tools,
        tool_choice=tool_choice,
        **kwargs,
    )


def _compact_call(name, arguments):
    payload = json.dumps(
        {"name": name, "arguments": arguments},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return f"<tool_call>\n{payload}\n</tool_call>"


def _compile_tag(tag):
    from xgrammar import Grammar, GrammarCompiler, TokenizerInfo

    vocab = [bytes([index]) for index in range(1, 128)] + [b"<eos>"]
    tokenizer = TokenizerInfo(vocab, vocab_size=len(vocab), stop_token_ids=[127])
    return GrammarCompiler(tokenizer).compile_grammar(Grammar.from_structural_tag(tag))


def _accept(compiled, text, *, finish=True):
    from xgrammar import GrammarMatcher

    matcher = GrammarMatcher(compiled)
    return matcher.accept_string(text) and (not finish or matcher.accept_token(127))


def test_automatic_tools_allow_prose_and_constrain_complete_compact_calls(
    compact_parser_class,
):
    parser = _parser(compact_parser_class)
    tools = [_tool("archive_search"), _tool("run_shell_command", strict=False)]
    compiled = _compile_tag(parser.get_structural_tag(_request(tools)))
    archive = _compact_call(
        "archive_search",
        {"query": "example", "filters": [{"either": ["x", "y"], "case": False}]},
    )
    shell = _compact_call(
        "run_shell_command",
        {"command": 'printf "%s" "<tool_call>\n</tool_call>"\nprintf \\t'},
    )
    assert _accept(compiled, "Plain answer.")
    assert _accept(compiled, "Use <tool_call> blocks or <tool_call></tool_call> tags.")
    assert _accept(compiled, "Tool calls follow.\n" + archive + "\n" + shell)
    assert _accept(compiled, archive.removesuffix("</tool_call>"), finish=False)
    assert not _accept(compiled, archive.removesuffix("</tool_call>"))
    assert not _accept(compiled, archive.replace('"query":', '"query": '))
    assert not _accept(compiled, archive.replace('["x","y"]', '["x", "y"]'))
    assert not _accept(compiled, archive.replace("<tool_call>\n", "<tool_call> "))
    assert not _accept(compiled, _compact_call("unknown", {}))


def test_literal_prose_before_another_automatic_tool_call(compact_parser_class):
    parser = _parser(compact_parser_class)
    compiled = _compile_tag(parser.get_structural_tag(_request([_tool("check")])))
    call = _compact_call("check", {"value": 1})
    malformed = (
        _compact_call("unknown", {}),
        call.replace('"value":1', '"value": 1'),
        call.replace("<tool_call>\n{", "<tool_call> {"),
        call.removesuffix("</tool_call>"),
    )
    for prefix in (
        "<tool_call>x",
        "<tool_call>\r\n\t use a < b and <em>markup</em>",
        r"<tool_call> escaped \<tool_call\> and malformed <tool_cal>",
        "<tool_call></tool_call>",
        "<tool_call> literal followed by a backslash \\",
    ):
        assert _accept(compiled, prefix), prefix
        assert _accept(compiled, prefix + call), prefix
        for suffix in malformed:
            assert not _accept(compiled, prefix + suffix), repr(prefix + suffix)


def test_non_strict_json_strings_in_nested_keys_and_values(compact_parser_class):
    parser = _parser(compact_parser_class)
    request = _request([_tool("check", strict=False)], "required")
    compiled = _compile_tag(parser.get_structural_tag(request))
    templates = (
        _compact_call("check", {"rows": [{"STRING": None}]}),
        _compact_call("check", {"rows": [{"value": "STRING"}]}),
    )
    # Substitute the wire spelling so json.dumps cannot repair malformed escapes.
    escapes = r'\"\\\/\b\f\n\r\t\u00Af\ud83d\ude03'
    valid = (
        "",
        " café 東京 😀 \x7f",
        escapes * 8,
        rf"{escapes}text{escapes}",
        rf"before{escapes}after",
    )
    invalid = ["\\", r"\v", r"\x20", r"\u123", r"\u12G4"]
    invalid.extend(chr(code) for code in range(0x20))
    for template in templates:
        for spelling in valid:
            wire = template.replace("STRING", spelling)
            assert _accept(compiled, wire), repr(wire)
        for spelling in invalid:
            wire = template.replace("STRING", spelling)
            assert not _accept(compiled, wire), repr(wire)


def test_required_named_and_disabled_tool_choices(compact_parser_class):
    parser = _parser(compact_parser_class)
    tools = [_tool("first"), _tool("second")]
    first = _compact_call("first", {"optional": "value"})
    second = _compact_call("second", {})
    required = _compile_tag(parser.get_structural_tag(_request(tools, "required")))
    assert _accept(required, first + "\n" + second)
    assert not _accept(required, "Plain answer.")
    named = _request(tools, {"type": "function", "function": {"name": "first"}})
    forced = _compile_tag(parser.get_structural_tag(named))
    assert _accept(forced, first)
    assert not _accept(forced, second)
    assert not _accept(forced, first + "\n" + first)
    assert parser.get_structural_tag(_request(tools, "none")) is None
    assert (
        parser.get_structural_tag(
            _request(tools, response_format={"type": "json_object"})
        )
        is None
    )
    assert (
        parser.get_structural_tag(
            _request(tools, structured_outputs={"json": {"type": "object"}})
        )
        is None
    )


def test_explicit_strict_schema_keeps_optional_fields_and_compact_nested_values(
    compact_parser_class,
):
    parser = _parser(compact_parser_class)
    tools = [
        _tool(
            "strict_tool",
            {
                "type": "object",
                "required": ["query"],
                "additionalProperties": False,
                "properties": {
                    "query": {"type": "string", "const": ", "},
                    "options": {"type": "object", "additionalProperties": True},
                },
            },
            strict=True,
        )
    ]
    compiled = _compile_tag(parser.get_structural_tag(_request(tools)))
    assert _accept(compiled, _compact_call("strict_tool", {"query": ", "}))
    nested = _compact_call("strict_tool", {"query": ", ", "options": {"ys": [1, 2]}})
    assert _accept(compiled, nested)
    assert not _accept(compiled, nested.replace("[1,2]", "[1, 2]"))
    assert not _accept(compiled, _compact_call("strict_tool", {"query": ","}))
    assert not _accept(compiled, _compact_call("strict_tool", {}))
