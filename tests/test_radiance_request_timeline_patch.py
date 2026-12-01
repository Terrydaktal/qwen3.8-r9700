from __future__ import annotations

import ast
import asyncio
import collections.abc
import gzip
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from qwen_r9700_lab.radiance_request_timeline import (
    GeneratedBlockUsage,
    ToolArgumentPreviews,
    tool_argument_preview_usage,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def patcher():
    spec = importlib.util.spec_from_file_location(
        "timeline_patch", ROOT / "experiments/radiance-public/patch_chat_snapshot.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "name,function",
    [
        ("serving", "stream_buffered_tool_usage"),
        ("async_llm", "request_timeline_async"),
        ("gpu_worker", "memory_report_worker"),
    ],
)
def test_installed_pinned_source_is_patched_idempotently_and_unknown_rejected(
    patcher, name, function
):
    original = gzip.decompress(
        (ROOT / f"tests/fixtures/vllm_028_request_timeline_{name}.py.gz").read_bytes()
    ).decode()
    transform = getattr(patcher, function)
    updated = transform(original)
    compile(updated, name, "exec")
    assert transform(updated) == updated
    with pytest.raises(ValueError, match="source differs"):
        transform(updated + "\n# unreviewed source change\n")


def test_async_input_retains_request_id_assignment_and_submit_await(patcher):
    original = gzip.decompress(
        (ROOT / "tests/fixtures/vllm_028_request_timeline_async_llm.py.gz").read_bytes()
    ).decode()
    updated = patcher.request_timeline_async(original)
    assert updated.count(
        "self.input_processor.assign_request_id(request)"
    ) == original.count("self.input_processor.assign_request_id(request)")
    assert updated.index(
        "self.input_processor.assign_request_id(request)"
    ) < updated.index("request_timeline.internal_id_bridge(request)")
    assert updated.count(
        "await self.engine_core.add_request_async(request)"
    ) == original.count("await self.engine_core.add_request_async(request)")
    tree = ast.parse(updated)
    scopes = [node for node in ast.walk(tree) if isinstance(node, ast.With)]
    input_scope = next(
        node for node in scopes if "async_input_process" in ast.unparse(node.items[0])
    )
    assert "self.input_processor.assign_request_id(request)" in ast.unparse(input_scope)
    assert "self._run_output_handler()" not in ast.unparse(input_scope)


def test_api_marker_is_for_delta_not_initial_role_chunk(patcher):
    original = gzip.decompress(
        (ROOT / "tests/fixtures/vllm_028_request_timeline_serving.py.gz").read_bytes()
    ).decode()
    updated = patcher.stream_buffered_tool_usage(original)
    assert updated.count("request_timeline.first_api_content(choice_data.delta)") == 1
    assert updated.index("request_timeline.bind_external(request_id)") > updated.index(
        "with request_timeline.api_render():"
    )
    marker = updated.index("request_timeline.first_api_content(choice_data.delta)")
    assert updated.rfind("data = chunk.model_dump_json", 0, marker) > updated.index(
        "if first_iteration:"
    )
    assert updated[marker:].index("yield") < updated[marker:].index(
        "# once the final token"
    )


def test_tool_prefill_is_sent_with_the_initial_role_and_preserved_in_final_usage(patcher):
    original = gzip.decompress(
        (ROOT / "tests/fixtures/vllm_028_request_timeline_serving.py.gz").read_bytes()
    ).decode()
    updated = patcher.stream_buffered_tool_usage(original)
    early = updated.index("chunk.usage.qwen_tool_prefill = prefill_breakdown")
    first_role = updated.index("num_cached_tokens = res.num_cached_tokens")
    output = updated.index("for output in res.outputs:")
    assert first_role < updated.index("tool_prefill_breakdown(") < early < output
    assert updated.index("chunk.usage.prompt_tokens_details =", first_role) < early
    assert updated.index("yield", early) < output
    assert updated.count("tool_prefill_breakdown(") == 1
    assert updated.count("tool_prefill_usage(final_usage, num_cached_tokens)") == 1
    assert (
        output
        < updated.index("final_usage.qwen_tool_prefill = prefill_breakdown")
        < updated.index("final_usage_data = final_usage_chunk.model_dump_json")
    )

    previous = updated
    for old, new in reversed(patcher.EARLY_TOOL_PREFILL_SERVING):
        previous = previous.replace(new, old, 1)
    assert patcher.stream_buffered_tool_usage(previous) == updated


def test_serving_upgrade_disables_reasoning_accounting_without_disabling_parser(patcher):
    original = gzip.decompress(
        (ROOT / "tests/fixtures/vllm_028_request_timeline_serving.py.gz").read_bytes()
    ).decode()
    updated = patcher.stream_buffered_tool_usage(original)
    previous = updated
    for old, new in reversed(patcher.V028_REASONING_USAGE_SERVING):
        assert previous.count(new) == 1
        previous = previous.replace(new, old, 1)
    assert "self._include_reasoning_tokens_details = bool(reasoning_parser)" in previous
    assert "chunk.usage.qwen_tool_prefill = prefill_breakdown" in previous
    assert patcher.stream_buffered_tool_usage(previous) == updated

    assert "self._include_reasoning_tokens_details = False" in updated
    assert "reasoning_parser_name=reasoning_parser" in updated
    assert updated.count("parser.parse_delta(") == original.count("parser.parse_delta(")
    assert updated.count("parser.parse(") == original.count("parser.parse(")

    measurement_guards = [
        ast.unparse(node.test)
        for node in ast.walk(ast.parse(updated))
        if isinstance(node, ast.If)
        and any(
            isinstance(statement, ast.Call)
            and isinstance(statement.func, ast.Attribute)
            and statement.func.attr == "count_reasoning_tokens"
            for line in node.body
            if not isinstance(line, ast.If)
            for statement in ast.walk(line)
        )
    ]
    assert sorted(measurement_guards) == [
        "self._include_reasoning_tokens_details",
        "self._include_reasoning_tokens_details and parser is not None",
    ]


def test_generated_block_hook_upgrades_pinned_serving_and_parser_sources(patcher):
    original = gzip.decompress(
        (ROOT / "tests/fixtures/vllm_028_request_timeline_serving.py.gz").read_bytes()
    ).decode()
    serving = patcher.stream_buffered_tool_usage(original)
    previous = serving
    for old, new in reversed(patcher.V028_TOOL_ARGUMENT_PREVIEW_SERVING):
        assert previous.count(new) == 1
        previous = previous.replace(new, old, 1)
    assert patcher.stream_buffered_tool_usage(previous) == serving
    for old, new in reversed(patcher.V028_GENERATED_BLOCK_STOPPED):
        previous = previous.replace(new, old, 1)
    assert patcher.stream_buffered_tool_usage(previous) == serving
    for old, new in reversed(patcher.V028_GENERATED_BLOCK_SERVING):
        assert previous.count(new) == 1
        previous = previous.replace(new, old, 1)
    assert patcher.stream_buffered_tool_usage(previous) == serving
    assert serving.index("choice_data = maybe_filter_parallel_tool_calls(") < serving.index(
        "chunk.usage.qwen_generated_blocks"
    ) < serving.index("request_timeline.first_api_content(choice_data.delta)")
    assert "final_usage.qwen_generated_blocks = generated_blocks.published" in serving

    parser = json.loads(gzip.decompress(
        (ROOT / "tests/fixtures/radiance_1_0_16_upstream_sources.json.gz").read_bytes()
    ))["vllm/parser/engine/streaming_parser_engine.py"]
    updated = patcher.observe_generated_block_parser(parser)
    compile(updated, "pinned_streaming_parser", "exec")
    assert patcher.observe_generated_block_parser(updated) == updated
    with pytest.raises(ValueError, match="parser source differs"):
        patcher.observe_generated_block_parser(parser + "\n# drift\n")


def test_provisional_tool_preview_hooks_authenticate_the_parser_and_leave_arguments_untouched(patcher):
    serving = gzip.decompress(
        (ROOT / "tests/fixtures/vllm_028_request_timeline_serving.py.gz").read_bytes()
    ).decode()
    patched_serving = patcher.stream_buffered_tool_usage(serving)
    compile(patched_serving, "pinned_serving", "exec")
    assert patched_serving.index("choice_data = maybe_filter_parallel_tool_calls(") < (
        patched_serving.index("chunk.usage.qwen_tool_argument_previews")
    )
    assert "if include_continuous_usage and num_choices == 1" in patched_serving
    assert patched_serving.count("chunk.usage.qwen_tool_argument_previews") == 1

    parser = json.loads(gzip.decompress(
        (ROOT / "tests/fixtures/radiance_1_0_16_upstream_sources.json.gz").read_bytes()
    ))["vllm/parser/engine/parser_engine.py"]
    updated = patcher.observe_tool_argument_preview_parser(parser)
    compile(updated, "pinned_tool_parser", "exec")
    assert patcher.observe_tool_argument_preview_parser(updated) == updated
    with pytest.raises(ValueError, match="preview parser source differs"):
        patcher.observe_tool_argument_preview_parser(parser + "\n# drift\n")
    old = {node.name: ast.unparse(node) for node in ast.walk(ast.parse(parser))
           if isinstance(node, ast.FunctionDef)}
    new = {node.name: ast.unparse(node) for node in ast.walk(ast.parse(updated))
           if isinstance(node, ast.FunctionDef)}
    for function in ("_compute_arg_delta", "_flush_arg_converter", "_safe_arg_prefix", "_fix_arg_types"):
        assert new[function] == old[function]


def test_tool_argument_preview_tracks_a_nested_parameter_without_waiting_for_its_closure():
    name = "manage_task_plan"
    engine = SimpleNamespace(parser_engine_config=SimpleNamespace(name="qwen3"))
    parser = SimpleNamespace(tool_parser=SimpleNamespace(_parser_engine=engine))
    request = SimpleNamespace(tools=[SimpleNamespace(function=SimpleNamespace(
        name=name,
        parameters={"properties": {"action": {"type": "string"}, "steps": {"type": "array"}}},
    ))])
    previews = tool_argument_preview_usage(parser, request)
    assert previews is engine._qwen_tool_argument_previews
    prefix = '{"action": "revise", "steps": '
    for xml_chunk in ("<parameter=", "st", "eps", ">"):
        previews.observe(0, name, xml_chunk, prefix)
        assert previews.publish() is None
    previews.observe(0, name, '\n[{"title": "first"}', prefix)
    assert previews.publish() == [
        {"index": 0, "name": name, "text": prefix + '[{"title": "first"}'}
    ]
    previews.observe(0, name, ', {"title": "second"}', prefix)
    assert previews.publish() == [
        {"index": 0, "name": name, "text": prefix + '[{"title": "first"}, {"title": "second"}'}
    ]
    previews.observe(0, name, "</parameter>", prefix)
    assert previews.publish() is None
    previews.close(0)
    assert previews.publish() == [{"index": 0, "name": name, "text": ""}]
    assert previews.publish() is None


def test_tool_argument_preview_is_bounded_and_does_not_intercept_scalar_or_unrecognised_fields():
    previews = ToolArgumentPreviews({"fixture": {"matrix": "[", "details": "{"}})
    for index, parameter, opener in ((0, "matrix", "["), (1, "details", "{"), (2, "command", "[")):
        previews.observe(index, "fixture", "<parameter=", "")
        previews.observe(index, "fixture", parameter + ">" + opener + "é" * 10_000, "x" * 10_000)
    rows = previews.publish()
    assert [row["index"] for row in rows] == [0, 1]
    assert all(len(row["text"]) == 512 for row in rows)
    assert rows[0]["text"].startswith('{"matrix": [')
    assert rows[1]["text"].startswith('{"details": {')
    previews.observe(0, "fixture", "more", "")
    assert previews.publish() is None
    previews.observe(0, "fixture", "<parameter=", "")
    assert previews.publish() == [{"index": 0, "name": "fixture", "text": ""}]


def _event(name, count=0):
    return SimpleNamespace(type=SimpleNamespace(name=name), token_count=count, value="x")


def _delta(reasoning=None, content=None):
    return SimpleNamespace(reasoning=reasoning, content=content)


def test_generated_block_counts_split_a_speculative_chunk_and_exclude_control_ids():
    usage = GeneratedBlockUsage({91: "THINK_END", 92: "TOOL_START", 93: "__DROP__"})
    usage.observe_events("reasoning", [_event("REASONING_CHUNK", 1)])
    assert usage.publish(_delta(reasoning="First"), [1], "First", finished=False) is None

    usage.observe_events("reasoning", [_event("REASONING_CHUNK", 2), _event("REASONING_END")])
    usage.observe_events("text", [_event("TEXT_CHUNK", 2)])
    assert usage.publish(
        _delta(" tail", "Answer start"), [2, 3, 91, 4, 5], " tail</think>Answer start", finished=False
    ) == [
        {"kind": "reasoning", "tokens": 3},
    ]
    usage.observe_events("text", [_event("TEXT_CHUNK", 1)])
    assert usage.publish(_delta(content=" here"), [6], " here", finished=False) is None
    assert usage.publish(_delta(), [93], "", finished=True) == [
        {"kind": "reasoning", "tokens": 3},
        {"kind": "text", "tokens": 3},
    ]
    assert usage.published[-1]["tokens"] == 3


def test_generated_block_counts_preserve_reasoning_when_a_tool_boundary_is_ambiguous():
    usage = GeneratedBlockUsage({91: "THINK_END"})
    usage.observe_events("reasoning", [_event("REASONING_CHUNK", 2), _event("REASONING_END")])
    usage.observe_events("text", [_event("TEXT_CHUNK", 1), _event("TOOL_CALL_START")])
    assert usage.publish(
        _delta("Think", "Text"), [1, 2, 91, 3, 4, 5], "Think</think>Text<function=", finished=False
    ) == [
        {"kind": "reasoning", "tokens": 2},
        {"kind": "text", "tokens": None},
    ]
    assert usage.publish(_delta(), [6, 7], "probe>", finished=True) is None


def test_generated_block_counts_invalidate_a_receipt_if_text_resumes_after_tools():
    usage = GeneratedBlockUsage({92: "TOOL_START", 93: "TOOL_END"})
    usage.observe_events("text", [_event("TEXT_CHUNK", 1), _event("TOOL_CALL_START")])
    assert usage.publish(_delta(content="Before"), [1, 92, 3], "Before<tool_call>tool", finished=False) == [
        {"kind": "text", "tokens": 1},
    ]
    usage.observe_events("text", [_event("TEXT_CHUNK", 1)])
    assert usage.publish(_delta(content="After"), [93, 4], "</tool_call>After", finished=True) == [
        {"kind": "text", "tokens": None},
    ]


def test_generated_block_counts_preserve_ids_from_incomplete_unicode():
    usage = GeneratedBlockUsage({})
    usage.observe_events("text", [])
    assert usage.publish(_delta(), [1], "", finished=False) is None
    usage.observe_events("text", [_event("TEXT_CHUNK", 1)])
    assert usage.publish(_delta(content="🧪"), [2], "🧪", finished=True) == [
        {"kind": "text", "tokens": 2},
    ]


@pytest.mark.parametrize("reasoning", [False, True])
def test_generated_block_counts_recover_text_with_a_hidden_final_stop_id(reasoning):
    usage = GeneratedBlockUsage({91: "THINK_END", 93: "__DROP__"})
    if reasoning:
        usage.observe_events("reasoning", [_event("REASONING_CHUNK", 1)])
        assert usage.publish(_delta(reasoning="First"), [1], "First", finished=False) is None
        usage.observe_events("reasoning", [
            _event("REASONING_CHUNK", 1), _event("REASONING_END"), _event("TEXT_CHUNK"),
        ])
        delta, ids, raw = _delta("\n", "\n\n42"), [2, 91, 5, 6, 7, 93], "\n</think>\n\n42"
        expected = [{"kind": "reasoning", "tokens": 2}, {"kind": "text", "tokens": 3}]
    else:
        usage.observe_events("text", [_event("TEXT_CHUNK", 1)])
        assert usage.publish(_delta(content="Answer"), [5], "Answer", finished=False) is None
        delta, ids, raw = _delta(content=" 42"), [6, 7, 93], " 42"
        expected = [{"kind": "text", "tokens": 3}]
    usage.observe_events("text", [_event("TEXT_CHUNK")])
    assert usage.publish(delta, ids, raw, finished=True, stopped=True) == expected


def test_generated_block_counts_preserve_estimate_when_visible_stop_text_differs():
    usage = GeneratedBlockUsage({93: "__DROP__"})
    usage.observe_events("text", [_event("TEXT_CHUNK")])
    assert usage.publish(
        _delta(content="different"), [1, 93], "raw text", finished=True, stopped=True
    ) == [{"kind": "text", "tokens": None}]


def test_actual_pinned_async_methods_keep_submission_and_output_identity(
    patcher, monkeypatch
):
    """Execute the patched production methods with CPU-only engine stubs."""
    module_spec = importlib.util.spec_from_file_location(
        "timeline_execution", ROOT / "src/qwen_r9700_lab/radiance_request_timeline.py"
    )
    timeline = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(timeline)
    events = []
    monkeypatch.setattr(
        timeline.telemetry,
        "emit_at",
        lambda stage, a, b, **values: events.append(
            {"stage": stage, "start_ns": a, "end_ns": b, **values}
        ),
    )
    original = gzip.decompress(
        (ROOT / "tests/fixtures/vllm_028_request_timeline_async_llm.py.gz").read_bytes()
    ).decode()
    tree = ast.parse(patcher.request_timeline_async(original))
    target = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "AsyncLLM"
    )
    methods = [
        node
        for node in target.body
        if isinstance(node, ast.AsyncFunctionDef)
        and node.name in {"add_request", "_add_request", "generate"}
    ]

    class EngineCoreRequest:
        pass

    class RequestOutput:
        finished = True
        outputs = (SimpleNamespace(token_ids=(123,)),)

    output = RequestOutput()
    queues = []

    class Collector:
        def __init__(self, _kind, request_id):
            self.request_id = request_id
            queues.append(self)

        def get_nowait(self):
            return output

        def close(self):
            return None

    namespace = {
        "request_timeline": timeline,
        "AsyncGenerator": collections.abc.AsyncGenerator,
        "EngineCoreRequest": EngineCoreRequest,
        "PoolingParams": type("PoolingParams", (), {}),
        "RequestOutputCollector": Collector,
        "extract_prompt_components": lambda _model, _prompt: (None, None, None),
        "RequestOutput": RequestOutput,
        "STREAM_FINISHED": object(),
    }
    isolated = ast.ClassDef(
        name="Probe", bases=[], keywords=[], body=methods, decorator_list=[]
    )
    exec("from __future__ import annotations\n" + ast.unparse(isolated), namespace)  # noqa: S102 - execute pinned code with CPU stubs
    probe = namespace["Probe"]()
    params = SimpleNamespace(n=1, output_kind="delta")
    request = EngineCoreRequest()
    request.request_id = "external"
    request.external_req_id = None
    request.params = params
    submitted = []
    local_outputs = []

    def assign(value):
        value.external_req_id = value.request_id
        value.request_id = value.external_req_id + "-8randoms"

    async def submit(value):
        submitted.append(value)
        await asyncio.sleep(0)

    async def tasks():
        return ("generate",)

    probe.errored = probe.log_requests = False
    probe.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False)
    )
    probe.input_processor = SimpleNamespace(
        process_inputs=lambda *_args, **_kw: request, assign_request_id=assign
    )
    probe.model_config = object()
    probe._run_output_handler = lambda: None
    probe.get_supported_tasks = tasks
    probe.output_processor = SimpleNamespace(
        add_request=lambda value, *_args: local_outputs.append(value)
    )
    probe.engine_core = SimpleNamespace(add_request_async=submit)
    context_token = timeline._request.set(
        {"identities": {"http_request_id": "a" * 64}, "observed": set()}
    )

    async def run():
        return [
            value
            async for value in probe.generate({"type": "tokens"}, params, "external")
        ]

    try:
        assert asyncio.run(run()) == [output]
    finally:
        timeline._request.reset(context_token)
    assert submitted == local_outputs == [request]
    assert queues[0].request_id == "external-8randoms"
    assert request.external_req_id == "external"
    assert [row["stage"] for row in events] == [
        "async_input_process",
        "internal_id_bridge",
        "engine_submit",
        "first_engine_output",
    ]
    assert events[-1]["request_id"] == timeline._hash("external-8randoms")
    assert events[-1]["external_request_id"] == timeline._hash("external")
    assert all(row.get("success", True) for row in events)
