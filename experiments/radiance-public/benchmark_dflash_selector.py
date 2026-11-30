"""Collect public training shards and run sampled A/Bs on native selector weights."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmark_decode_proposal_controls import measure
from benchmark_dflash_acceptance import rpc, synthetic_prefix
from benchmark_runtime_flags import MODEL, http
from dflash_selector_fixtures import (
    HELDOUT_FIXTURES,
    LONG_CONTEXT_FIXTURES,
    LONG_TRAIN_FIXTURES,
    LONG_VALIDATION_FIXTURES,
    TRAIN_FIXTURES,
    VALIDATION_FIXTURES,
    prompt_parts,
    render_prompt,
)


def write_record(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + "\n")
    stream.flush()


def prompt_for(endpoint, fixture, prefix=()):
    if not prefix:
        return render_prompt(fixture)
    user_start, task_end = prompt_parts(fixture)

    def encode(text):
        return json.loads(
            http(
                endpoint,
                "/tokenize",
                {"model": MODEL, "prompt": text, "add_special_tokens": False},
                60,
            )
        )["tokens"]

    return encode(user_start) + prefix + encode("\n\n" + task_end)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scope_for(fixture, seed, cache_abi, scope_id, *, shared_prefix=False):
    identity = f"prefix-{fixture.prefix_tokens}" if shared_prefix else fixture.id

    def digest(label):
        text = f"synthetic-selector:{scope_id}:{identity}:{seed}:{label}"
        return hashlib.sha256(text.encode()).hexdigest()

    return {
        "qwen_chat": {"id": digest("chat"), "generation": digest("generation")},
        "qwen_snapshot_abi": cache_abi,
    }


def run_capture(args):
    endpoint = args.endpoint
    rpc(endpoint, "qwen_selector_arm", "control")
    fixtures = tuple(("train", f) for f in TRAIN_FIXTURES) + tuple(
        ("validation", f) for f in VALIDATION_FIXTURES
    )
    if args.smoke:
        fixtures = fixtures[:1]
    if args.include_long:
        fixtures += tuple(("train", f) for f in LONG_TRAIN_FIXTURES) + tuple(
            ("validation", f) for f in LONG_VALIDATION_FIXTURES
        )
        fixtures = tuple(sorted(fixtures, key=lambda item: item[1].prefix_tokens))
    prefixes = {0: []}
    shards = []
    for split, fixture in fixtures:
        depth = fixture.prefix_tokens
        if depth not in prefixes:
            prefixes[depth] = synthetic_prefix(endpoint, depth)
        prompt = prompt_for(endpoint, fixture, prefixes[depth])
        cache = (
            scope_for(
                fixture, 0, args.cache_abi, args.output.parent.name, shared_prefix=True
            )
            if depth
            else None
        )
        for seed in args.seeds:
            prefix = "smoke-" if args.smoke else ""
            filename = f"{prefix}{fixture.id}-{seed}.safetensors"
            rpc(endpoint, "qwen_selector_capture_start", args.round_limit)
            metrics = measure(
                endpoint,
                prompt,
                seed,
                args.output_tokens,
                target_temperature=fixture.target_temperature,
                cache_scope=cache,
            )
            receipt = rpc(endpoint, "qwen_selector_capture_finish", filename)
            path = args.output.parent / filename
            if not path.is_file() or (
                receipt.get("sha256") and file_sha(path) != receipt["sha256"]
            ):
                raise RuntimeError("capture receipt differs from the written shard")
            shards.append(
                {
                    "path": str(path.resolve()),
                    "fixture": fixture.id,
                    "workload": fixture.workload,
                    "prefix_tokens": depth,
                    "split": split,
                    "seed": seed,
                    "receipt": receipt,
                    "metrics": metrics,
                }
            )
            print(
                json.dumps(
                    {
                        "captured": fixture.id,
                        "seed": seed,
                        "output_tokens": metrics["output_tokens"],
                    }
                ),
                flush=True,
            )
    with args.output.open("x") as stream:
        json.dump({"shards": shards}, stream, indent=2)


def arm(endpoint, name, candidate_sha):
    arguments = (name, candidate_sha) if name == "candidate" else (name,)
    result = rpc(endpoint, "qwen_selector_arm", *arguments)
    if result["arm"] != name:
        raise RuntimeError("worker returned the wrong selector arm")
    return result.get("selector_sha256", result["weight_sha256"])


def prove_switch(endpoint, candidate_sha, *, backbone=False):
    probe = next(item for item in VALIDATION_FIXTURES if item.workload == "reasoning")
    prompt = prompt_for(endpoint, probe)
    results = []
    try:
        for name in ("control", "candidate", "control"):
            weight_sha = arm(endpoint, name, candidate_sha)
            rpc(endpoint, "qwen_acceptance_configure", 0.55, 4)
            if backbone:
                rpc(endpoint, "qwen_backbone_proof", True)
            metrics = measure(endpoint, prompt, 31, 64, target_temperature=1.0)
            snapshot = rpc(endpoint, "qwen_acceptance_snapshot")
            first = snapshot["rounds"][0]["positions"][0]
            target = (
                rpc(endpoint, "qwen_backbone_proof", False)
                if backbone
                else first["target_probability"]
            )
            if target is None:
                raise RuntimeError(
                    "worker did not capture the first target verifier row"
                )
            results.append(
                (
                    weight_sha,
                    metrics["output_sha256"],
                    first["logits"],
                    target,
                )
            )
    finally:
        arm(endpoint, "control", candidate_sha)
    if results[0] != results[2]:
        raise RuntimeError(
            "control output or scores failed to recover after restoring weights"
        )
    if results[0][0] == results[1][0] or results[0][2] == results[1][2]:
        raise RuntimeError("candidate failed to change native proposal scores")
    if results[0][3] != results[1][3]:
        raise RuntimeError(
            "target probabilities changed at the first proposal position"
        )
    prefix = "backbone" if backbone else "selector"
    return {
        f"control_{prefix}_sha256": results[0][0],
        f"candidate_{prefix}_sha256": results[1][0],
        "baseline_scores_and_output_recovered": True,
        "first_proposal_target_probabilities_exact": True,
    }


def check_cache(endpoint, candidate_sha, cache_abi, scope_id, stream):
    fixture = next(item for item in VALIDATION_FIXTURES if item.workload == "reasoning")
    prompt = prompt_for(endpoint, fixture, synthetic_prefix(endpoint, 8192))
    for name in ("control", "candidate"):
        weight_sha = arm(endpoint, name, candidate_sha)
        cache = scope_for(fixture, 109, cache_abi, scope_id + "-cache-" + name)
        cold, warm = (
            measure(
                endpoint, prompt, 109, 96, target_temperature=1.0, cache_scope=cache
            )
            for _ in range(2)
        )
        write_record(
            stream,
            {
                "event": "cache_repeat",
                "arm": name,
                "weight_sha256": weight_sha,
                "cold": cold,
                "warm": warm,
                "reuse_observed": (warm["cached_prompt_tokens"] or 0)
                > (cold["cached_prompt_tokens"] or 0),
                "output_matches": cold["output_sha256"] == warm["output_sha256"],
                "acceptance_matches": cold["accepted"] == warm["accepted"]
                and cold["proposed"] == warm["proposed"],
            },
        )


def run_evaluation(args):
    endpoint, candidate_sha = args.endpoint, file_sha(args.artifact)
    proof = prove_switch(endpoint, candidate_sha, backbone=args.backbone)
    scope_id = args.output.parent.name
    fixtures = LONG_CONTEXT_FIXTURES if args.long else HELDOUT_FIXTURES
    prefixes = {0: []}
    with args.output.open("x") as stream:
        write_record(stream, {"event": "weight_switch_qualified", **proof})
        try:
            if args.long and args.cache_seed is None:
                check_cache(endpoint, candidate_sha, args.cache_abi, scope_id, stream)
            for index, fixture in enumerate(fixtures):
                depth = fixture.prefix_tokens
                if depth not in prefixes:
                    prefixes[depth] = synthetic_prefix(endpoint, depth)
                prefix = prefixes[depth]
                prompt = prompt_for(endpoint, fixture, prefix)
                for seed_index, seed in enumerate(args.seeds):
                    cache_seed = (
                        args.cache_seed
                        if args.cache_seed is not None
                        else (0 if args.shared_long_prefix else seed)
                    )
                    cache = (
                        scope_for(
                            fixture,
                            cache_seed,
                            args.cache_abi,
                            scope_id,
                            shared_prefix=args.shared_long_prefix,
                        )
                        if prefix
                        else None
                    )
                    if cache:
                        arm(endpoint, "control", candidate_sha)
                        measure(
                            endpoint,
                            prompt,
                            seed,
                            16,
                            target_temperature=fixture.target_temperature,
                            cache_scope=cache,
                        )
                    names = (
                        ("control", "candidate")
                        if (index + seed_index) % 2 == 0
                        else ("candidate", "control")
                    )
                    for name in names:
                        weight_sha = arm(endpoint, name, candidate_sha)
                        result = measure(
                            endpoint,
                            prompt,
                            seed,
                            args.output_tokens,
                            target_temperature=fixture.target_temperature,
                            cache_scope=cache,
                        )
                        write_record(
                            stream,
                            {
                                "fixture": fixture.id,
                                "workload": fixture.workload,
                                "prefix_tokens": fixture.prefix_tokens,
                                "arm": name,
                                "weight_sha256": weight_sha,
                                "seed": seed,
                                **result,
                            },
                        )
        finally:
            arm(endpoint, "control", candidate_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:18096")
    parser.add_argument(
        "--backbone", action="store_true", help="verify the backbone weight switch"
    )
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("capture", "evaluate"):
        mode = sub.add_parser(name)
        mode.add_argument("--seeds", type=int, nargs="+", default=[17, 43])
        mode.add_argument("--output-tokens", type=int, default=256)
        mode.add_argument("--output", type=Path, required=True)
        mode.add_argument("--cache-abi")
        if name == "capture":
            mode.add_argument("--round-limit", type=int, default=128)
            mode.add_argument("--smoke", action="store_true")
            mode.add_argument("--include-long", action="store_true")
        else:
            mode.add_argument("--artifact", type=Path, required=True)
            mode.add_argument(
                "--cache-seed",
                type=int,
                help="reuse a synthetic long-prefix cache from this seed",
            )
            mode.add_argument("--long", action="store_true")
            mode.add_argument("--shared-long-prefix", action="store_true")
    args = parser.parse_args()
    if args.output_tokens < 16 or any(seed < 0 for seed in args.seeds):
        parser.error("use a positive output budget and nonnegative seeds")
    if args.mode == "capture":
        if args.include_long and (not args.cache_abi or args.smoke):
            parser.error("long captures need a snapshot ABI and a full capture request")
        run_capture(args)
    else:
        if args.long and not args.cache_abi:
            parser.error("long-context comparisons need the isolated snapshot ABI")
        if args.cache_seed is not None and (not args.long or args.cache_seed < 0):
            parser.error(
                "cache seed reuse requires a long-context comparison and a nonnegative seed"
            )
        run_evaluation(args)


if __name__ == "__main__":
    main()
