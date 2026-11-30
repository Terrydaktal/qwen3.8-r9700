"""Compare DFlash2 and DSpine on public prompts with matched target settings."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

from benchmark_decode_proposal_controls import measure
from benchmark_dflash_acceptance import rpc, synthetic_prefix
from benchmark_dflash_selector import prompt_for, scope_for, write_record
from dflash_selector_fixtures import HELDOUT_FIXTURES, LONG_CONTEXT_FIXTURES


def run_arm(args):
    binding = rpc(args.endpoint, "qwen_dspine_configuration")
    expected = "DSpineSpeculator" if args.arm == "dspine" else "DFlash2Speculator"
    if binding["speculator"] != expected or binding["steps"] != args.steps:
        raise RuntimeError(f"unexpected benchmark worker: {binding}")
    fixtures = [
        fixture
        for fixture in (*HELDOUT_FIXTURES, *LONG_CONTEXT_FIXTURES)
        if fixture.prefix_tokens in args.depths
    ]
    if args.arm == "dspine":
        fixtures.reverse()
    prefixes = {0: []}
    with args.output.open("x") as stream:
        write_record(stream, {"kind": "binding", "arm": args.arm, "worker": binding})
        if 0 in args.depths:
            for fixture in (HELDOUT_FIXTURES[0], HELDOUT_FIXTURES[-1]):
                result = measure(
                    args.endpoint,
                    prompt_for(args.endpoint, fixture),
                    101,
                    96,
                    target_temperature=0.0,
                    draft_steps=args.steps,
                )
                write_record(
                    stream,
                    {
                        "kind": "greedy",
                        "arm": args.arm,
                        "fixture": fixture.id,
                        **result,
                    },
                )
        for fixture in fixtures:
            depth = fixture.prefix_tokens
            if depth not in prefixes:
                prefixes[depth] = synthetic_prefix(args.endpoint, depth)
            prompt = prompt_for(args.endpoint, fixture, prefixes[depth])
            cache = (
                scope_for(fixture, 0, args.cache_abi, args.arm, shared_prefix=True)
                if depth
                else None
            )
            if cache:
                measure(
                    args.endpoint,
                    prompt,
                    101,
                    max(16, 2 * args.steps + 2),
                    target_temperature=fixture.target_temperature,
                    cache_scope=cache,
                )
            for seed in args.seeds:
                result = measure(
                    args.endpoint,
                    prompt,
                    seed,
                    args.output_tokens,
                    target_temperature=fixture.target_temperature,
                    cache_scope=cache,
                    draft_steps=args.steps,
                )
                if depth and (result["cached_prompt_tokens"] or 0) < 0.95 * depth:
                    raise RuntimeError(f"long benchmark cache miss for {fixture.id}")
                write_record(
                    stream,
                    {
                        "kind": "sampled",
                        "arm": args.arm,
                        "fixture": fixture.id,
                        "workload": fixture.workload,
                        "prefix_tokens": depth,
                        "seed": seed,
                        **result,
                    },
                )


def records(path, arm):
    data = [json.loads(line) for line in path.read_text().splitlines()]
    if (
        not data
        or data[0]["kind"] != "binding"
        or any(row["arm"] != arm for row in data)
    ):
        raise ValueError(f"{path} lacks a consistent {arm} run")
    return data


def summarize(control, candidate):
    groups = defaultdict(list)
    by_arm = []
    for data in (control, candidate):
        greeds = [row for row in data if row["kind"] == "greedy"]
        samples = [row for row in data if row["kind"] == "sampled"]
        greedy = {row["fixture"]: row["output_sha256"] for row in greeds}
        sampled = {(row["fixture"], row["seed"]): row for row in samples}
        if len(greedy) != len(greeds) or len(sampled) != len(samples):
            raise ValueError("benchmark returned duplicate fixture measurements")
        by_arm.append((greedy, sampled))
    (control_greedy, control_sampled), (candidate_greedy, candidate_sampled) = by_arm
    if control_greedy.keys() != candidate_greedy.keys():
        raise ValueError("greedy cases differ between arms")
    if not control_sampled or control_sampled.keys() != candidate_sampled.keys():
        raise ValueError("sampled cases differ between arms")
    for key, baseline in control_sampled.items():
        comparison = candidate_sampled[key]
        if baseline["prompt_tokens"] != comparison["prompt_tokens"]:
            raise ValueError(f"prompt lengths differ for {key}")
        depth = baseline["prefix_tokens"]
        groups[(depth, "all")].append((baseline, comparison))
        groups[(depth, baseline["workload"])].append((baseline, comparison))
    results = []
    for (depth, workload), pairs in sorted(groups.items()):
        summary = {"prefix_tokens": depth, "workload": workload, "pairs": len(pairs)}
        for index, arm in enumerate(("dflash2", "dspine")):
            rows = [pair[index] for pair in pairs]
            rounds = sum(row["rounds"] for row in rows)
            summary[arm] = {
                "accepted_per_round": sum(row["accepted"] for row in rows) / rounds,
                "emitted_per_round": sum(row["output_tokens"] for row in rows) / rounds,
                "proposed_per_round": sum(row["proposed"] for row in rows) / rounds,
                "median_decode_tokens_per_second": median(
                    row["post_first_tokens_per_s"] for row in rows
                ),
            }
            position_counts = [
                row["accepted_by_position"]
                for row in rows
                if "accepted_by_position" in row
            ]
            if position_counts:
                if len(position_counts) != len(rows):
                    raise ValueError("missing position counters within a benchmark arm")
                steps = (control, candidate)[index][0]["worker"]["steps"]
                if any(len(counts) != steps for counts in position_counts):
                    raise ValueError(
                        "position counter length differs from worker draft width"
                    )
                position_totals = list(map(sum, zip(*position_counts)))
                summary[arm]["accepted_prefix_rates"] = [
                    count / rounds for count in position_totals
                ]
                summary[arm]["extra_accepted_per_round_after_seven"] = (
                    sum(position_totals[7:]) / rounds
                )
        changes = [
            other["post_first_tokens_per_s"] / baseline["post_first_tokens_per_s"] - 1
            for baseline, other in pairs
        ]
        summary["median_paired_decode_change_pct"] = 100 * median(changes)
        summary["dspine_speed_wins"] = sum(value > 0 for value in changes)
        results.append(summary)
    return {
        "workers": [control[0]["worker"], candidate[0]["worker"]],
        "greedy_matches": {
            fixture: output == candidate_greedy[fixture]
            for fixture, output in control_greedy.items()
        },
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run = subcommands.add_parser("run")
    run.add_argument("--endpoint", required=True)
    run.add_argument("--arm", choices=("dflash2", "dspine"), required=True)
    run.add_argument("--steps", type=int, choices=(7, 15), default=7)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--cache-abi")
    run.add_argument(
        "--depths", type=int, nargs="+", choices=(0, 60000, 200000), default=(0,)
    )
    run.add_argument("--seeds", type=int, nargs="+", default=(71, 97))
    run.add_argument("--output-tokens", type=int, default=256)
    summary = subcommands.add_parser("summary")
    summary.add_argument("dflash2", type=Path)
    summary.add_argument("dspine", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        if args.steps == 15 and args.arm != "dspine":
            parser.error("the DFlash2 control uses seven proposals")
        if any(args.depths) and not args.cache_abi:
            parser.error("--cache-abi is required for long-context runs")
        run_arm(args)
    else:
        result = summarize(
            records(args.dflash2, "dflash2"), records(args.dspine, "dspine")
        )
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
