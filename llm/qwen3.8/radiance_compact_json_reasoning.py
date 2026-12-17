"""Use an explicit Qwen reasoning boundary before applying the tool grammar."""

from dataclasses import replace

from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import ParserState
from vllm.parser.qwen3 import Qwen3Parser, qwen3_config
from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
from vllm.reasoning.qwen3_engine_reasoning_parser import Qwen3ParserReasoningAdapter


def _explicit_boundary(config):
    transitions = dict(config.transitions)
    # The engine drops the last reasoning token before advancing xgrammar.
    # A real tool opener must reach xgrammar, and a literal one inside
    # reasoning must not end reasoning.
    del transitions[ParserState.REASONING, "TOOL_START"]
    return replace(config, transitions=transitions)


_CONFIGS = {
    thinking: _explicit_boundary(qwen3_config(thinking)) for thinking in (False, True)
}


class CompactJsonQwen3Parser(Qwen3Parser):
    def __init__(self, tokenizer, **kwargs):
        template_kwargs = kwargs.get("chat_template_kwargs") or {}
        thinking = bool(template_kwargs.get("enable_thinking", True))
        super().__init__(tokenizer, parser_engine_config=_CONFIGS[thinking], **kwargs)

    def is_reasoning_end(self, input_ids: list[int]) -> bool:
        return ParserEngine.is_reasoning_end(self, input_ids)


class CompactJsonReasoningAdapter(Qwen3ParserReasoningAdapter):
    _parser_engine_cls = CompactJsonQwen3Parser
    _qwen_explicit_tool_boundary = True


ReasoningParserManager.register_module(
    "radiance_compact_json", module=CompactJsonReasoningAdapter
)
