"""Opt-in compact JSON tool decoding for Radiance."""

import json
from functools import lru_cache

import regex
from radiance_json_tool_parser import RadianceJsonToolParser
from vllm import envs
from vllm.tool_parsers.abstract_tool_parser import ToolParserManager
from vllm.tool_parsers.structural_tag_registry import (
    _dump_tool_choice_for_xgrammar,
    _dump_tool_for_xgrammar,
)
from xgrammar import Grammar, StructuralTag, normalize_tool_choice
from xgrammar.structural_tag import (
    GrammarFormat,
    TagFormat,
    TagsWithSeparatorFormat,
    TriggeredTagsFormat,
)

_OPEN = "<tool_call>"
_CLOSE = "</tool_call>"


# XGrammar's generated JSON Schema rules use the requested separators for
# explicit properties, but its generic nested objects and arrays use ", ".
# Keep the syntax-only grammar compact at every level. Each string branch
# consumes its own ordinary characters so long runs of escapes stay cheap
# to match. A key ends before a colon and a value before a comma, ']' or '}'.
_COMPACT_JSON_OBJECT = r"""
root ::= "{" (member ("," member)*)? "}"
member ::= string ":" value
value ::= string | number | object | array | "true" | "false" | "null"
object ::= "{" (member ("," member)*)? "}"
array ::= "[" (value ("," value)*)? "]"
string ::= "\"" string_body
string_body ::= (
    [^\x00-\x1f"\\]* "\""
    | [^\x00-\x1f"\\]* "\\" ["\\/bfnrt] string_body
    | [^\x00-\x1f"\\]* "\\u" [0-9a-fA-F]{4} string_body
) (= [,:\x5d\x7d])
number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+\-]? [0-9]+)?
"""

# A literal mention can consume ordinary prose up to the next '<'. Keeping
# that run in one rule lets XGrammar precompute the masks after an opener.
_LITERAL_AFTER_OPEN = r"""
root ::= [ \t\r\n]* (prose | "</")
prose ::= [^ \t\r\n<{] [^<]*
"""


@lru_cache(maxsize=128)
def _strict_arguments_grammar(schema):
    grammar = str(
        Grammar.from_json_schema(schema, any_whitespace=False, separators=(",", ":"))
    )
    # Normalize only the converter's generic collection rules. A strict
    # schema can still contain literal strings with meaningful spaces.
    return regex.sub(
        r'^(basic_(?:array|object)_\d+ ::= .*?)", "',
        r'\1","',
        grammar,
        flags=regex.M,
    )


def _tool_tag(function):
    grammar = _COMPACT_JSON_OBJECT
    if function.strict is True and function.parameters is not None:
        grammar = _strict_arguments_grammar(
            json.dumps(function.parameters, ensure_ascii=False)
        )
    name = json.dumps(function.name, ensure_ascii=False)
    return TagFormat(
        begin=f'{_OPEN}\n{{"name":{name},"arguments":',
        content=GrammarFormat(grammar=grammar),
        end="}\n" + _CLOSE,
    )


class RadianceCompactJsonToolParser(RadianceJsonToolParser):
    def get_structural_tag(self, request, *, reasoning=False):
        if (
            not envs.VLLM_ENFORCE_STRICT_TOOL_CALLING
            or not request.tools
            or request.tool_choice == "none"
        ):
            return None
        tools, _, choice = normalize_tool_choice(
            [_dump_tool_for_xgrammar(tool) for tool in request.tools],
            _dump_tool_choice_for_xgrammar(request.tool_choice),
        )
        if not tools:
            return None
        if choice == "auto" and any(
            getattr(request, field, None) is not None
            for field in ("structured_outputs", "response_format", "text")
        ):
            # An API caller's explicit constraint has precedence over
            # optional tool calls.
            return None
        tags = [_tool_tag(tool.function) for tool in tools]
        if choice == "auto":
            # A marker followed by prose is visible text. The literal branch
            # cannot consume the opening brace or hide a subsequent marker.
            tags.append(
                TagFormat(
                    begin=_OPEN,
                    content=GrammarFormat(grammar=_LITERAL_AFTER_OPEN),
                    end="",
                )
            )
            rule = TriggeredTagsFormat(triggers=[_OPEN], tags=tags)
        else:
            rule = TagsWithSeparatorFormat(
                tags=tags,
                separator="\n",
                at_least_one=True,
                stop_after_first=choice == "forced"
                or not getattr(request, "parallel_tool_calls", True),
            )
        return StructuralTag(format=rule)


ToolParserManager.register_module(
    "radiance_compact_json", module=RadianceCompactJsonToolParser
)
