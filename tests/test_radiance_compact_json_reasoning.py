import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_compact_reasoning_ends_at_think_close_and_retains_literal_opener():
    pytest.importorskip("vllm", reason="requires the Radiance vLLM runtime")
    path = (
        Path(__file__).resolve().parents[1]
        / "runtime/radiance/radiance_compact_json_reasoning.py"
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    vocab = {"<think>": 1, "</think>": 2, "<tool_call>": 3, "</tool_call>": 4}
    tokenizer = SimpleNamespace(get_vocab=lambda: vocab)
    parser = module.CompactJsonReasoningAdapter(tokenizer)

    assert not parser.is_reasoning_end([1, 3])
    assert parser.is_reasoning_end([1, 3, 2])
    assert parser.is_reasoning_end([1, 2, 3])
    assert not parser.is_reasoning_end([1, 2, 3, 4, 1, 3])
    reasoning, content = parser.extract_reasoning(
        "literal <tool_call> marker</think>plain answer", SimpleNamespace()
    )
    assert reasoning == "literal <tool_call> marker"
    assert content == "plain answer"
