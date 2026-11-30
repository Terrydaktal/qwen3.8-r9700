"""Collect draft acceptance and matched timing on public synthetic requests."""

import argparse
import json
import secrets
from pathlib import Path

from benchmark_decode_proposal_controls import measure
from benchmark_runtime_flags import MODEL, http

WORKLOADS = {
    "code": (
        "Write a Python task queue with priorities and cancellation. Include tests.",
        "Write a TypeScript INI parser and tests for escaped delimiters and duplicates.",
        "Implement a Python interval index with merging and add tests for edge cases.",
    ),
    "edit": (
        (
            "Rewrite this function with one change: reverse the last sorting key. Preserve the surrounding functions.\n"
            "def rows(data):\n    grouped = {}\n    for row in data:\n        grouped.setdefault(row.group, []).append(row)\n"
            "    return sorted(grouped.values(), key=lambda group: (len(group), group[0].name))\n"
            "def select(rows, label):\n    return [row for row in rows if row.label == label]\n"
        ),
        (
            "Return the revised source with one change: use a stable sort for equal priorities.\n"
            "def enqueue(queue, task):\n    queue.append(task)\n    queue.sort(key=lambda item: (item.priority, item.id))\n"
            "    return queue\ndef cancel(queue, task_id):\n    return [task for task in queue if task.id != task_id]\n"
        ),
        (
            "Return the supplied Go source with only the timeout changed to two seconds.\n"
            'package worker\n\nimport "time"\n\nfunc wait(done <-chan bool) bool {\n'
            "    select {\n    case result := <-done:\n        return result\n"
            "    case <-time.After(time.Second):\n        return false\n    }\n}\n"
        ),
    ),
    "reasoning": (
        (
            "Find a proof or a counterexample: in any connected graph with every vertex of even degree, "
            "removing the edges of an arbitrary simple cycle leaves at most one nontrivial component."
        ),
        (
            "Determine the exact number of length-16 binary strings that contain exactly five ones and no adjacent ones. "
            "Then derive a recurrence for circular strings with the same constraints."
        ),
        (
            "Reason through whether deterministic priority aging can guarantee bounded latency when external arrivals "
            "can be bursty. State the weakest conditions you need and construct counterexamples."
        ),
    ),
    "prose": (
        "Explain how fungi move nutrients through a forest without assuming that all transfers benefit both trees.",
        "Explain what a small library can do to restore a damaged local oral-history collection.",
        "Describe the tradeoffs in redesigning a neighborhood bus route around hospital shift changes.",
        "Explain how tide tables are made and why water levels may differ from the prediction at a harbor.",
        "Describe three ways a community theater can make a performance accessible and explain the tradeoffs.",
    ),
    "tool": (
        (
            "Tools available: read_file(path, offset, limit), search_file_contents(path, pattern, literal). "
            "Locate all exact references to QueueExpired in packages/jobs/src. Output a single tool call with JSON arguments."
        ),
        (
            "Tools available: read_file(path, offset, limit), run_shell_command(command, timeout). "
            "Inspect the 80 lines starting at line 300 in service/parser.py. Output a single tool call with JSON arguments."
        ),
        (
            "Tools available: find_files(path, pattern), search_file_contents(path, pattern, literal). "
            "Find files ending in .test.ts beneath tests/integration. Output a single tool call with JSON arguments."
        ),
    ),
    "checkpoint": (
        (
            "Write a continuation checkpoint with Goal, Decisions, Completed, Pending and Evidence headings. "
            "We are fixing a CSV parser. The empty-field and quoted-newline tests passed. Recovering from a bad quote is next. "
            "Preserve the decision to keep error offsets in bytes, and name the fixture csv-escaped-newline."
        ),
        (
            "Write a continuation checkpoint with Goal, Decisions, Completed, Pending and Evidence headings. "
            "The build pipeline runs unit tests and packaging in parallel, then signs the artifact. We replaced a shared temp "
            "directory with one per stage and still need the clean-shutdown test. Keep run ID release-157."
        ),
        (
            "Write a continuation checkpoint with Goal, Decisions, Completed, Pending and Evidence headings. "
            "We moved cache reads to a bounded pool of four workers. SHA-256 validation and cancellation passed. "
            "The restart benchmark is pending. Keep the rule that every block is verified before publishing the checkpoint."
        ),
    ),
}


def rpc(endpoint, method, *args):
    result = json.loads(
        http(endpoint, "/collective_rpc", {"method": method, "args": args}, 60)
    )
    if len(result.get("results", [])) != 1:
        raise RuntimeError(f"expected one worker response to {method}")
    return result["results"][0]


def prompt_for(workload, index, padding):
    task = WORKLOADS[workload][index]
    role = "<|im_start|>assistant\n<think>\n"
    if workload != "reasoning":
        role += "\n</think>\n\n"
    return f"<|im_start|>user\n{padding}{task}<|im_end|>\n{role}"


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


def token_prompt(endpoint, workload, index, prefix):
    prompt = prompt_for(workload, index, "")
    if not prefix:
        return prompt
    # Keep the shared synthetic context in the user message. Only its token IDs
    # are reused. This fixture never reads the contents of an existing chat.
    start, end = prompt.split("user\n", 1)
    encoded = []
    for text in (start + "user\n", "\n\n" + end):
        result = json.loads(
            http(
                endpoint,
                "/tokenize",
                {"model": MODEL, "prompt": text, "add_special_tokens": False},
            )
        )
        encoded.append(result["tokens"])
    return encoded[0] + prefix + encoded[1]


def run(args):
    prefix = synthetic_prefix(args.endpoint, args.prefix_tokens)
    calibration = json.loads(args.calibration.read_text()) if args.calibration else {}
    cases = [
        (workload, index, seed)
        for workload in args.workloads
        for index in args.fixtures
        for seed in args.seeds
    ]
    head = rpc(args.endpoint, "qwen_acceptance_configure", 0.55)
    if head["mode"] != args.head:
        raise RuntimeError(f"unexpected installed head {head['mode']}")
    warmup = token_prompt(args.endpoint, "code", 0, prefix)
    measure(args.endpoint, warmup, 101, 64)
    with args.output.open("x") as output:
        for case_number, (workload, index, seed) in enumerate(cases):
            split = "heldout" if index >= 2 else "fit"
            temperature = 0.3 if workload == "checkpoint" else 1.0
            prompt = token_prompt(args.endpoint, workload, index, prefix)
            arms = [("control", 0.55)]
            tuned = calibration.get(workload, 0.55)
            if tuned != 0.55:
                arms.append(("calibrated", tuned))
            if case_number % 2:
                arms.reverse()
            cache_scope = None
            if args.cache_repeat:
                arms = [("cold", 0.55), ("warm", 0.55)]
                cache_scope = {
                    "qwen_chat": {
                        "id": secrets.token_hex(32),
                        "generation": secrets.token_hex(32),
                        "title": "Synthetic draft acceptance cache repeat",
                    },
                    "qwen_snapshot_abi": args.cache_abi,
                }
            for arm, draft_temperature in arms:
                rpc(
                    args.endpoint,
                    "qwen_acceptance_configure",
                    draft_temperature,
                    args.diagnostic_samples,
                )
                receipt = measure(
                    args.endpoint,
                    prompt,
                    seed,
                    args.output_limit,
                    target_temperature=temperature,
                    cache_scope=cache_scope,
                )
                record = {
                    "arm": arm,
                    "head": head,
                    "workload": workload,
                    "fixture": f"{workload}-{index}-prefix{args.prefix_tokens}",
                    "split": split,
                    "seed": seed,
                    "target_temperature": temperature,
                    "draft_temperature": draft_temperature,
                    **receipt,
                }
                if args.diagnostic_samples is not None:
                    record["diagnostics"] = rpc(
                        args.endpoint, "qwen_acceptance_snapshot"
                    )
                output.write(json.dumps(record, allow_nan=False) + "\n")
                output.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18095")
    parser.add_argument(
        "--head", choices=("r80", "r128", "r256", "bf16"), required=True
    )
    parser.add_argument(
        "--workloads", choices=WORKLOADS, nargs="+", default=list(WORKLOADS)
    )
    parser.add_argument("--fixtures", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 43])
    parser.add_argument("--prefix-tokens", type=int, default=0)
    parser.add_argument("--output-limit", type=int, default=192)
    parser.add_argument("--diagnostic-samples", type=int)
    parser.add_argument("--cache-repeat", action="store_true")
    parser.add_argument("--cache-abi", help="snapshot ABI of the isolated worker")
    parser.add_argument(
        "--calibration",
        type=Path,
        help="JSON map of workload to fitted draft temperature",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.prefix_tokens < 0 or args.output_limit < 16:
        parser.error("prefix size must be nonnegative and output limit at least 16")
    if any(
        not 0 <= index < len(WORKLOADS[workload])
        for workload in args.workloads
        for index in args.fixtures
    ):
        parser.error("each fixture index must exist for every selected workload")
    if args.cache_repeat and (
        args.calibration or not args.prefix_tokens or not args.cache_abi
    ):
        parser.error(
            "cache repeat needs a prefix, a snapshot ABI and the control temperature"
        )
    run(args)


if __name__ == "__main__":
    main()
