"""Public long-context workloads and measurement for serving attention A/Bs."""

import hashlib
import json
import re
import time
from itertools import pairwise
from urllib.request import Request, urlopen

from benchmark_runtime_flags import MODEL, http, parse_metrics


# Preserve the exact public coding fixtures used in the paired measurements.
CODING_PROMPTS = {
    60_000: (
        "Write Python for a small inventory module. Reserving units creates a named "
        "reservation or leaves inventory alone when there are too few units. Repeating an "
        "identical request is idempotent, using the same name for different input raises "
        "an error, and canceling releases only the units held by that reservation. "
        "Include types and runnable tests for insufficient stock, repeated cancellation, "
        "and multiple reservations of the same item."
    ),
    200_000: (
        "Implement a TypeScript generator that accepts an async iterable of records "
        "plus positive page size and overlap. It should yield sliding pages of exactly "
        "page size except for one optional final page, advance by page size minus overlap, "
        "and avoid yielding a final page consisting entirely of records already emitted. "
        "Reject overlap greater than or equal to page size. Include tests for an empty "
        "source, an exact fit and enough records for an incomplete overlapping page."
    ),
}
TARGET_TEMPERATURE = 1.0
REPLAY_TEXT = """\
def merge_ranges(ranges):
    ordered = sorted(ranges)
    merged = []
    for left, right in ordered:
        if left > right:
            raise ValueError('invalid range')
        if not merged or merged[-1][1] < left:
            merged.append((left, right))
        else:
            previous_left, previous_right = merged[-1]
            merged[-1] = (previous_left, max(previous_right, right))
    return merged
"""
ACCEPTED_POSITION = re.compile(
    r"^vllm:spec_decode_num_accepted_tokens_per_pos_total\{([^}]*)\}\s+(\S+)$"
)
POSITION_LABEL = re.compile(r'(?:^|,)\s*position="([0-9]+)"(?:\s*,|$)')


def rpc(endpoint, method, *args):
    result = json.loads(
        http(endpoint, "/collective_rpc", {"method": method, "args": args}, 60)
    )
    if len(result.get("results", [])) != 1:
        raise RuntimeError(f"expected one worker response to {method}")
    return result["results"][0]


def synthetic_prefix(endpoint, token_count):
    if not token_count:
        return []
    public_text = "".join(
        f"Section {index}: Record an independent test result and preserve the original identifier.\n"
        for index in range((token_count // 10) + 1)
    )
    result = json.loads(
        http(endpoint, "/tokenize", {"model": MODEL, "prompt": public_text}, 60)
    )
    if len(result["tokens"]) < token_count:
        raise RuntimeError("synthetic text was too short")
    return result["tokens"][:token_count]


def coding_prompt(endpoint, depth):
    prefix = synthetic_prefix(endpoint, depth)
    user_start = "<|im_start|>user\n"
    suffix = (
        f"\n\n{CODING_PROMPTS[depth]}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )

    def encode(text):
        return json.loads(
            http(
                endpoint,
                "/tokenize",
                {"model": MODEL, "prompt": text, "add_special_tokens": False},
                60,
            )
        )["tokens"]

    return encode(user_start) + prefix + encode(suffix)


def identity(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def complete(endpoint, body):
    return json.loads(http(endpoint, "/v1/completions", {
        "model": MODEL,
        "add_special_tokens": False,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": False,
        **body,
    }, 600))


def scoped_request(depth, prompt, cache_abi, scope_id):
    # Keep the measured public fixture's original benchmark cache namespace.
    def digest(label):
        text = f"synthetic-selector:{scope_id}:prefix-{depth}:0:{label}"
        return hashlib.sha256(text.encode()).hexdigest()

    chat = {"id": digest("chat"), "generation": digest("generation")}
    return {
        "prompt": prompt,
        "cache_salt": f"qwen-chat-cache-v1:{chat['id']}:{chat['generation']}",
        "kv_transfer_params": {
            "qwen_chat": chat,
            "qwen_snapshot_abi": cache_abi,
        },
        "temperature": TARGET_TEMPERATURE,
        "top_p": 0.95,
        "top_k": 40,
        "seed": 71,
    }


def position_counts(body):
    counts = {}
    for line in body.splitlines():
        match = ACCEPTED_POSITION.fullmatch(line)
        if not match:
            continue
        position = POSITION_LABEL.search(match[1])
        value = float(match[2])
        if position is None or not value.is_integer() or value < 0:
            raise ValueError("invalid speculative position counter")
        index = int(position[1])
        counts[index] = counts.get(index, 0) + int(value)
    return counts


def accepted_by_position(before, after, steps, rounds, accepted):
    start, end = position_counts(before), position_counts(after)
    if set(end) != set(range(steps)) or start.keys() - end.keys():
        raise RuntimeError("speculative position counters do not match draft width")
    counts = [end[index] - start.get(index, 0) for index in range(steps)]
    if (
        not 0 <= counts[-1] <= counts[0] <= rounds
        or any(right > left for left, right in pairwise(counts))
        or sum(counts) != accepted
    ):
        raise RuntimeError("inconsistent speculative position counter deltas")
    return counts


def measure(
    endpoint,
    prompt,
    seed,
    output_limit,
    *,
    target_temperature=1.0,
    cache_scope=None,
    draft_steps=None,
):
    metrics_before = http(endpoint, "/metrics").decode()
    before = parse_metrics(metrics_before)
    body = {
        "model": MODEL,
        "prompt": prompt,
        "max_tokens": output_limit,
        "ignore_eos": False,
        "temperature": target_temperature,
        "top_p": 0.95,
        "top_k": 40,
        "seed": seed,
        "return_token_ids": True,
        "skip_special_tokens": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if cache_scope is not None:
        chat = cache_scope["qwen_chat"]
        body["cache_salt"] = f"qwen-chat-cache-v1:{chat['id']}:{chat['generation']}"
        body["kv_transfer_params"] = cache_scope
    request = Request(
        endpoint + "/v1/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    started = time.monotonic()
    first = last = None
    first_tokens = 0
    usage = None
    tokens = []
    closed_thinking = False
    text_tail = ""
    finish_reason = None
    with urlopen(request, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                break
            message = json.loads(line[6:])
            for choice in message.get("choices", ()):
                finish_reason = choice.get("finish_reason") or finish_reason
                text_tail += choice.get("text") or ""
                closed_thinking |= "</think>" in text_tail
                text_tail = text_tail[-8:]
                delta = choice.get("token_ids") or []
                if delta:
                    last = time.monotonic()
                    if first is None:
                        first, first_tokens = last, len(delta)
                    tokens.extend(delta)
            usage = message.get("usage") or usage
    metrics_after = http(endpoint, "/metrics").decode()
    after = parse_metrics(metrics_after)
    if (
        first is None
        or last <= first
        or not usage
        or len(tokens) != usage["completion_tokens"]
    ):
        raise RuntimeError("incomplete streamed token evidence")
    counters = {k: after[k] - before[k] for k in before.keys() & after.keys()}
    rounds = counters.get("vllm:spec_decode_num_drafts_total", 0)
    proposals = counters.get("vllm:spec_decode_num_draft_tokens_total", 0)
    accepted = counters.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    if not rounds or not proposals:
        raise RuntimeError("speculative decode counters did not advance")
    result = {
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": len(tokens),
        "output_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
        "first_token_s": first - started,
        "post_first_s": last - first,
        "post_first_tokens_per_s": (len(tokens) - first_tokens) / (last - first),
        "rounds": int(rounds),
        "tokens_per_round": len(tokens) / rounds,
        "accepted": int(accepted),
        "proposed": int(proposals),
        "closed_thinking": closed_thinking,
        "finish_reason": finish_reason,
        "cached_prompt_tokens": (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
    }
    if draft_steps is not None:
        result["accepted_by_position"] = accepted_by_position(
            metrics_before, metrics_after, draft_steps, rounds, accepted
        )
    return result
