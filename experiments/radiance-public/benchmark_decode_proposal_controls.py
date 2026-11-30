"""Measure proposal-verification controls on an isolated retained worker."""

import argparse
import hashlib
import json
import re
import time
from itertools import pairwise
from urllib.request import Request, urlopen

from benchmark_runtime_flags import MODEL, http, parse_metrics

WORKLOADS = (
    (
        "Implement and test an in-memory task queue in Python with cancellation, "
        "priorities and an injectable clock. Include tests. Reason through edge cases."
    ),
    (
        "Compare time-based and size-based eviction in a layered cache. Explain "
        "failure modes with examples, then design tests for each one."
    ),
    (
        "Produce a JSON array of edge-case test scenarios for a CLI CSV parser. "
        "Each record needs a description, input, expected output and justification."
    ),
)
ACCEPTED_POSITION = re.compile(
    r"^vllm:spec_decode_num_accepted_tokens_per_pos_total\{([^}]*)\}\s+(\S+)$"
)
POSITION_LABEL = re.compile(r'(?:^|,)\s*position="([0-9]+)"(?:\s*,|$)')


def control(endpoint, temperatures, block):
    payload = {"method": "qwen_decode_experiment", "args": [temperatures, block]}
    observed = json.loads(http(endpoint, "/collective_rpc", payload, 30))
    expected = {"temperatures": temperatures, "block": block}
    if observed.get("results") != [expected]:
        raise RuntimeError(
            f"worker did not confirm the requested experiment: {observed}"
        )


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8081")
    parser.add_argument("--block", action="store_true")
    parser.add_argument("--output-limit", type=int, default=384)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 43])
    args = parser.parse_args()
    arms = [("control", 0.55, False), ("constant", [0.55] * 7, False)]
    if args.block:
        arms.append(("block", 0.55, True))
    arms.extend(
        (
            ("cool_late", [0.60, 0.60, 0.55, 0.55, 0.50, 0.45, 0.40], False),
            ("warm_late", [0.45, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70], False),
        )
    )
    control(args.endpoint, 0.55, False)
    try:
        for _, temperatures, block in arms:
            control(args.endpoint, temperatures, block)
            measure(
                args.endpoint, "Write a short example of Python binary search.", 101, 96
            )
        for seed_index, seed in enumerate(args.seeds):
            for index, workload in enumerate(WORKLOADS):
                prompt = (
                    "<|im_start|>user\n"
                    + workload
                    + "<|im_end|>\n<|im_start|>assistant\n<think>\n"
                )
                order = arms if (seed_index + index) % 2 == 0 else reversed(arms)
                for arm, temperatures, block in order:
                    control(args.endpoint, temperatures, block)
                    result = measure(args.endpoint, prompt, seed, args.output_limit)
                    print(
                        json.dumps(
                            {"arm": arm, "workload": index, "seed": seed, **result}
                        ),
                        flush=True,
                    )
    finally:
        control(args.endpoint, 0.55, False)


if __name__ == "__main__":
    main()
