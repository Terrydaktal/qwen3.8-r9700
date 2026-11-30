"""Compare separately timed target and draft phases on synthetic long contexts."""

import argparse
import hashlib
import json
import secrets
from pathlib import Path
from statistics import median

from benchmark_dflash_acceptance import rpc, synthetic_prefix
from benchmark_dflash_selector import prompt_for, scope_for
from benchmark_runtime_flags import MODEL, http
from dflash_selector_fixtures import LONG_CONTEXT_FIXTURES

DEPTHS = (60_000, 200_000)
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


def fixture_and_prompt(endpoint, depth):
    fixture = next(
        item for item in LONG_CONTEXT_FIXTURES
        if item.prefix_tokens == depth and item.workload == "code"
    )
    return fixture, prompt_for(endpoint, fixture, synthetic_prefix(endpoint, depth))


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


def scoped_request(fixture, prompt, cache_abi, scope_id):
    scope = scope_for(
        fixture, 0, cache_abi, scope_id or secrets.token_hex(10),
        shared_prefix=scope_id is not None,
    )
    chat = scope["qwen_chat"]
    return {
        "prompt": prompt,
        "cache_salt": f"qwen-chat-cache-v1:{chat['id']}:{chat['generation']}",
        "kv_transfer_params": scope,
        "temperature": fixture.target_temperature,
        "top_p": 0.95,
        "top_k": 40,
        "seed": 71,
    }


def run_timing(args):
    binding = rpc(args.endpoint, "qwen_dspine_configuration")
    if binding["steps"] != args.width - 1 or args.width not in (8, 16):
        raise RuntimeError("worker target width differs from requested experiment")
    rows = []
    for depth in args.depths:
        fixture, prompt = fixture_and_prompt(args.endpoint, depth)
        request = scoped_request(fixture, prompt, args.cache_abi, args.scope_id)
        complete(args.endpoint, {**request, "max_tokens": 24})
        receipt = rpc(args.endpoint, "qwen_dspine_timing_begin", args.rounds, args.warmup)
        if receipt != {"width": args.width, "rounds": args.rounds}:
            raise RuntimeError("worker did not acknowledge the timing scope")
        try:
            response = complete(args.endpoint, {
                **request,
                "max_tokens": args.width * (args.rounds + args.warmup + 2),
            })
        finally:
            timing = rpc(args.endpoint, "qwen_dspine_timing_finish")
        usage = response["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        if usage["prompt_tokens"] != len(prompt) or cached < 0.95 * depth:
            raise RuntimeError("expected synthetic long context and a cache hit")
        devices = timing["gpu_ms"]
        stages = tuple(devices[0])
        rows.append({
            "prefix_tokens": depth,
            "prompt_tokens": len(prompt),
            "prompt_sha256": identity(prompt),
            "cached_prompt_tokens": cached,
            "output_tokens": usage["completion_tokens"],
            "median_ms": {
                **{stage: median(row[stage] for row in devices) for stage in stages},
                "target_verification": median(
                    row["target_body"] + row["target_head_and_rejection"] for row in devices
                ),
            },
            **timing,
        })
    with args.output.open("x") as stream:
        json.dump({"worker": binding, "width": args.width, "rows": rows}, stream, indent=2)
        stream.write("\n")


def run_replay(args):
    from qwen_r9700_lab.diagnostic_contract import seal, write_private

    tokens = json.loads(http(args.endpoint, "/tokenize", {
        "model": MODEL, "prompt": REPLAY_TEXT, "add_special_tokens": False,
    }, 60))["tokens"][:args.positions + 1]
    if len(tokens) != args.positions + 1:
        raise RuntimeError("frozen continuation is too short")
    measured = []
    for depth in args.depths:
        fixture, prompt = fixture_and_prompt(args.endpoint, depth)
        request = scoped_request(fixture, prompt, args.cache_abi, args.scope_id)
        receipt = rpc(args.endpoint, "qwen_dspine_replay_begin", prompt, tokens)
        if receipt != {"width": args.width, "positions": args.positions}:
            raise RuntimeError("worker did not acknowledge the replay width and length")
        try:
            response = complete(args.endpoint, {**request, "max_tokens": len(tokens), "top_k": 129})
        finally:
            replay = rpc(args.endpoint, "qwen_dspine_replay_finish")
        if response["choices"][0]["token_ids"] != tokens:
            raise RuntimeError("emitted output differs from the frozen continuation")
        measured.append({
            "prefix_tokens": depth,
            "prompt_sha256": identity(prompt),
            "continuation_sha256": identity(tokens),
            **replay,
        })
    write_private(args.output, seal({"width": args.width, "rows": measured}))


def compare_replays(paths):
    from qwen_r9700_lab.conformance_topk import aggregate, compare_rows
    from qwen_r9700_lab.diagnostic_contract import authenticate, private_json

    reports = [private_json(path) for path in paths]
    for report in reports:
        authenticate(report)
    reports.sort(key=lambda report: report["width"])
    widths = [report["width"] for report in reports]
    if widths not in ([8, 16], [1, 8, 16], [1, 16]):
        raise ValueError("expected M16 with a distinct M1 or M8 control")
    reference = reports[0]
    results = []
    for report in reports[1:]:
        for ref, candidate in zip(reference["rows"], report["rows"], strict=True):
            if any(ref[key] != candidate[key] for key in (
                "prefix_tokens", "prompt_sha256", "continuation_sha256",
            )):
                raise ValueError("replay arms consumed different token histories")
            results.append({
                "reference_width": ref["width"],
                "candidate_width": candidate["width"],
                "prefix_tokens": candidate["prefix_tokens"],
                "prefill": compare_rows(ref["prefill"], candidate["prefill"]),
                "decode": aggregate([
                    compare_rows(left, right)
                    for left, right in zip(ref["rows"], candidate["rows"], strict=True)
                ]),
            })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    timing = commands.add_parser("timing")
    timing.add_argument("--endpoint", required=True)
    timing.add_argument("--cache-abi", required=True)
    timing.add_argument("--width", type=int, choices=(8, 16), required=True)
    timing.add_argument("--scope-id", help="Reuse the named arm's synthetic prefix cache")
    timing.add_argument("--depths", type=int, nargs="+", choices=DEPTHS, default=DEPTHS)
    timing.add_argument("--rounds", type=int, default=24)
    timing.add_argument("--warmup", type=int, default=8)
    timing.add_argument("--output", type=Path, required=True)
    replay = commands.add_parser("replay")
    replay.add_argument("--endpoint", required=True)
    replay.add_argument("--cache-abi", required=True)
    replay.add_argument("--width", type=int, choices=(1, 8, 16), required=True)
    replay.add_argument("--scope-id", help="Reuse the named arm's synthetic prefix cache")
    replay.add_argument("--depths", type=int, nargs="+", choices=DEPTHS, default=DEPTHS)
    replay.add_argument("--positions", type=int, choices=(16, 32, 64), default=64)
    replay.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("compare-replays")
    compare.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "timing":
        run_timing(args)
    elif args.command == "replay":
        run_replay(args)
    else:
        print(json.dumps(compare_replays(args.reports), indent=2))


if __name__ == "__main__":
    main()
