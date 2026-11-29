"""Qualify an attention variant on a disposable clone of the serving backend."""

import argparse
import json
import statistics
from pathlib import Path
from urllib.parse import urlsplit

from attention_prefetch_benchmark_support import (
    REPLAY_TEXT,
    TARGET_TEMPERATURE,
    coding_prompt,
    complete,
    identity,
    measure,
    rpc,
    scoped_request,
)
from benchmark_runtime_flags import MODEL, http

from qwen_r9700_lab.conformance_topk import aggregate, compare_rows, require
from qwen_r9700_lab.diagnostic_contract import (
    authenticate,
    private_json,
    seal,
    write_private,
)

CONTEXTS = (60_000, 200_000)
POSITIONS = {60_000: 320, 200_000: 64}
ARMS = ("m1", "control", "candidate")
SEEDS = (71, 97, 113)


def replay(endpoint, width, request, output):
    prefix = request["prompt"]
    positions = len(output) - 1
    receipt = rpc(endpoint, "qwen_prefetch_replay_begin", prefix, output)
    require(
        receipt == {"width": width, "positions": positions}, "unexpected replay arm"
    )
    try:
        answer = complete(
            endpoint, {**request, "max_tokens": len(output), "top_k": 129}
        )
    finally:
        replayed = rpc(endpoint, "qwen_prefetch_replay_finish")
    require(answer["choices"][0]["token_ids"] == output, "forced output differs")
    require(len(replayed["rows"]) == positions, "incomplete forced replay")
    return {
        "prompt_sha256": identity(prefix),
        "continuation_sha256": identity(output),
        **replayed,
    }


def run(args):
    endpoint = args.endpoint
    address = urlsplit(endpoint)
    require(
        address.scheme == "http"
        and address.hostname == "127.0.0.1"
        and address.port not in (None, 8080)
        and not address.path
        and not any(
            (address.query, address.fragment, address.username, address.password)
        ),
        "qualification requires a dedicated, non-production loopback port",
    )
    worker = rpc(endpoint, "qwen_prefetch_receipt")
    width = 1 if args.arm == "m1" else 8
    require(
        worker["width"] == width and not worker["async_scheduling"],
        "wrong width or scheduler",
    )
    require(
        worker["worker_sha256"] == args.worker_sha256, "serving worker source differs"
    )
    attention = worker["target_attention"]
    if args.arm == "candidate":
        require(
            attention is not None
            and attention["binary_sha256"] == args.candidate_sha256,
            "candidate attention binary was not loaded",
        )
    else:
        require(attention is None, "alternate attention in the reference arm")
    if width == 8:
        require(
            worker["graph_mode"].endswith("FULL_AND_PIECEWISE"), "M8 graph mode differs"
        )
    depths = args.depths or ((60_000,) if width == 1 else CONTEXTS)
    fixture = None
    if args.fixture:
        fixture = private_json(args.fixture)
        authenticate(fixture)
        require(
            len(fixture["prefix"]) == 60_000 and len(fixture["output"]) == 321,
            "invalid archived 60K numerical fixture",
        )
    frozen = json.loads(
        http(
            endpoint,
            "/tokenize",
            {
                "model": MODEL,
                "prompt": REPLAY_TEXT * 8,
                "add_special_tokens": False,
            },
            60,
        )
    )["tokens"]
    require(
        len(frozen) > max(POSITIONS[depth] for depth in depths),
        "incomplete public continuation",
    )
    results = []
    for depth in depths:
        prompt = coding_prompt(endpoint, depth)
        request = scoped_request(
            depth, prompt, args.abi, "attention-prefetch-" + args.arm
        )
        if fixture and depth == 60_000:
            replay_request = {"prompt": fixture["prefix"], "temperature": 1, "seed": 71}
            output = fixture["output"]
        else:
            replay_request = request
            output = frozen[: POSITIONS[depth] + 1]
        checked = replay(endpoint, width, replay_request, output)
        print(
            f"{args.arm} {depth}: verified {len(checked['rows'])} forced positions",
            flush=True,
        )
        timing = []
        if width == 8:
            complete(endpoint, {**request, "max_tokens": 24})
            for seed in args.seeds:
                measured = measure(
                    endpoint,
                    prompt,
                    seed,
                    args.output_tokens,
                    target_temperature=TARGET_TEMPERATURE,
                    cache_scope=request["kv_transfer_params"],
                    draft_steps=7,
                )
                require(
                    measured["prompt_tokens"] == len(prompt)
                    and (measured["cached_prompt_tokens"] or 0) >= 0.95 * depth,
                    "benchmark did not reuse its synthetic prefill",
                )
                timing.append({"seed": seed, **measured})
        results.append(
            {
                "prefix_tokens": depth,
                "performance_prompt_sha256": identity(prompt),
                "replay": checked,
                "timing": timing,
            }
        )
    write_private(
        args.output, seal({"arm": args.arm, "worker": worker, "results": results})
    )


def comparison(left, right):
    a, b = left["replay"], right["replay"]
    for name in ("prompt_sha256", "continuation_sha256"):
        require(a[name] == b[name], "the replay input differs across arms")
    pairs = list(zip(a["rows"], b["rows"], strict=True))
    require(len(pairs) == POSITIONS[left["prefix_tokens"]], "unexpected replay length")
    return {
        "prefill": compare_rows(a["prefill"], b["prefill"]),
        "decode": aggregate([compare_rows(*pair) for pair in pairs]),
    }


def compare(args):
    rows = {}
    workers = {}
    for name in ARMS:
        report = private_json(getattr(args, name))
        authenticate(report)
        require(report["arm"] == name, "wrong input arm")
        rows[name] = {case["prefix_tokens"]: case for case in report["results"]}
        workers[name] = report["worker"]
    baseline, candidate = rows["control"], rows["candidate"]
    require(baseline.keys() == candidate.keys(), "missing A/B contexts")
    require(
        {
            **workers["control"],
            "target_attention": workers["candidate"]["target_attention"],
        }
        == workers["candidate"],
        "the serving arms differ outside the selected attention candidate",
    )
    require(
        rows["m1"].keys() <= baseline.keys() and 60_000 in rows["m1"],
        "missing 60K M1 reference",
    )
    results = []
    for depth in sorted(baseline):
        left, right = baseline[depth], candidate[depth]
        parity = comparison(left, right)
        require(
            parity["prefill"]["full_logits_exact"]
            and parity["decode"]["full_logits_exact"] == POSITIONS[depth],
            "the candidate changes serving logits",
        )
        report = {"prefix_tokens": depth, "control_m8_vs_candidate_m8": parity}
        if depth in rows["m1"]:
            m1 = rows["m1"][depth]
            before, after = comparison(m1, left), comparison(m1, right)
            require(before == after, "candidate changed agreement with M1")
            report["m1_vs_candidate_m8"] = after
        require(
            left["performance_prompt_sha256"] == right["performance_prompt_sha256"],
            "speed prompts differ",
        )
        timing = []
        for a, b in zip(left["timing"], right["timing"], strict=True):
            require(a["seed"] == b["seed"], "speed samples are not paired")
            timing.append(
                {
                    "seed": a["seed"],
                    "control_tps": a["post_first_tokens_per_s"],
                    "candidate_tps": b["post_first_tokens_per_s"],
                    "same_output": a["output_sha256"] == b["output_sha256"],
                }
            )
        require(timing, "missing paired speed samples")
        report["speed"] = {
            "samples": timing,
            "median_paired_change_pct": 100
            * statistics.median(
                sample["candidate_tps"] / sample["control_tps"] - 1 for sample in timing
            ),
        }
        results.append(report)
    stop = private_json(args.stop_report)
    require(
        stop["mode"] == "stop" and stop["status"] == "PASS_FOR_DECLARED_SCOPE",
        "stop replay did not pass",
    )
    require(
        stop["cases"] and all(case["same_tokens"] for case in stop["cases"]),
        "missing stop replay checks",
    )
    write_private(
        args.output,
        seal(
            {
                "status": "PASS_FOR_DECLARED_SCOPE",
                "workers": workers,
                "results": results,
                "stop_replay_cases": len(stop["cases"]),
            }
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    measure_command = subcommands.add_parser("run")
    measure_command.add_argument("--arm", choices=ARMS, required=True)
    measure_command.add_argument("--endpoint", required=True)
    measure_command.add_argument("--abi", required=True)
    measure_command.add_argument("--worker-sha256", required=True)
    measure_command.add_argument("--candidate-sha256")
    measure_command.add_argument("--fixture", type=Path)
    measure_command.add_argument("--depths", type=int, choices=CONTEXTS, nargs="+")
    measure_command.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    measure_command.add_argument("--output-tokens", type=int, default=512)
    measure_command.add_argument("--output", type=Path, required=True)
    report_command = subcommands.add_parser("compare")
    for name in ARMS + ("stop-report", "output"):
        report_command.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    (run if args.command == "run" else compare)(args)


if __name__ == "__main__":
    main()
