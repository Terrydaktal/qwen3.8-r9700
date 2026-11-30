"""Screen wider DFlash2 blocks in an isolated, offline vLLM process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

WIDTHS = (1, 8, 12, 16)
MAX_CONTEXT = 4096
TASKS = (
    (
        "Fill in the body of `def stable_merge(a, b):` to merge two sorted lists. "
        "Return only Python code and include representative tests."
    ),
    (
        "Write a Python parser for a tiny INI format. Include a dataclass for "
        "sections, validation, and tests. Return only Python code."
    ),
    (
        "Complete a Rust iterator that yields adjacent pairs without copying the "
        "items. Include the type definition, implementation, and tests. Code only."
    ),
    (
        "Implement a bounded least-recently-used cache in TypeScript with get, "
        "set and delete, followed by unit tests. Return only TypeScript code."
    ),
)
PREFIX = "vllm:spec_decode_num_"
COUNTERS = ("drafts", "draft_tokens", "accepted_tokens")


def sha256(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def engine_config(args):
    if args.width not in WIDTHS:
        raise ValueError(f"unsupported verification width {args.width}")
    if not 32 <= args.max_tokens <= 1024:
        raise ValueError("the isolated workload requires a 32–1024 token output cap")
    config = {
        "model": str(args.target),
        "kv_cache_dtype": "fp8",
        "max_model_len": MAX_CONTEXT,
        "max_num_seqs": 1,
        "max_num_batched_tokens": 512,
        "gpu_memory_utilization": 0.92,
        "kv_cache_memory_bytes": 3 * 1024**3,
        "tensor_parallel_size": 1,
        "enable_prefix_caching": False,
        "async_scheduling": False,
        "language_model_only": True,
        "skip_mm_profiling": True,
        "attention_backend": "R4D",
        "disable_log_stats": False,
        "enforce_eager": args.eager,
        "compilation_config": {
            "cudagraph_mode": "NONE" if args.eager else "FULL_AND_PIECEWISE",
        },
    }
    if not args.eager:
        config["compilation_config"]["cudagraph_capture_sizes"] = [
            value for value in (1, 2, 4) if value < args.width
        ] + [args.width]
    if args.width != 1:
        config["speculative_config"] = {
            "method": "dflash",
            "model": str(args.draft),
            "num_speculative_tokens": args.width - 1,
            "attention_backend": "TRITON_ATTN",
            "disable_padded_drafter_batch": True,
            "draft_sample_method": "probabilistic",
        }
    return config


def bind_models(args):
    def identity(directory):
        config = (directory / "config.json").read_bytes()
        weights = sorted(directory.glob("*.safetensors"))
        if not weights:
            raise ValueError(f"no model weights in {directory}")
        metadata = [
            (file.name, file.stat().st_size, file.stat().st_mtime_ns)
            for file in weights
        ]
        index = directory / "model.safetensors.index.json"
        index_hash = (
            hashlib.sha256(index.read_bytes()).hexdigest() if index.is_file() else None
        )
        return json.loads(config), {
            "config_sha256": hashlib.sha256(config).hexdigest(),
            "weight_index_sha256": index_hash,
            "weight_file_metadata_sha256": sha256(metadata),
        }

    target, target_identity = identity(args.target)
    if target.get("quantization_config", {}).get("quant_method") != "quark":
        raise ValueError("expected the Quark MXFP4 target")
    if args.width == 1:
        return {"target": target_identity, "draft": None}
    draft, draft_identity = identity(args.draft)
    if (
        draft.get("architectures") != ["DFlash2DraftModel"]
        or draft.get("dflash_config", {}).get("block_size") != 8
        or draft.get("quantization_config", {}).get("quant_method") != "fp8"
    ):
        raise ValueError("expected the block-eight FP8 DFlash2 checkpoint")
    return {"target": target_identity, "draft": draft_identity}


def counters(metrics):
    return {
        name: sum(metric.value for metric in metrics if metric.name == PREFIX + name)
        for name in COUNTERS
    }


def verify_observed_width(width, counts):
    rounds = counts["drafts"]
    proposed = counts["draft_tokens"]
    accepted = counts["accepted_tokens"]
    if width == 1:
        if any(counts.values()):
            raise ValueError("M1 emitted speculative counters")
        return
    if not 0 <= accepted <= proposed <= rounds * (width - 1):
        raise ValueError("inconsistent speculative accounting")
    if proposed <= rounds * (max(n for n in WIDTHS if n < width) - 1):
        raise ValueError("the observed proposals do not establish the requested width")


def request(engine, request_id, prompt, sampling):
    start = time.perf_counter()
    engine.add_request(request_id, {"prompt_token_ids": prompt}, sampling)
    first = None
    first_count = 0
    output = None
    while engine.has_unfinished_requests():
        for update in engine.step():
            if update.request_id != request_id:
                raise ValueError("unexpected request in single-request experiment")
            if update.outputs and update.outputs[0].token_ids and first is None:
                first = time.perf_counter()
                first_count = len(update.outputs[0].token_ids)
            if update.finished:
                output = update.outputs[0]
    finish = time.perf_counter()
    if output is None or first is None or len(output.token_ids) <= first_count:
        raise ValueError("request failed to generate a measurable continuation")
    return {
        "prompt_tokens": len(prompt),
        "prompt_sha256": sha256(prompt),
        "output_tokens": len(output.token_ids),
        "output_sha256": sha256(list(output.token_ids)),
        "first_output_tokens": first_count,
        "ttft_s": first - start,
        "decode_s": finish - first,
        "wall_s": finish - start,
    }


def run(args):
    if not args.allow_gpu:
        raise ValueError(
            "run only on an isolated, exclusively leased GPU with --allow-gpu"
        )
    if os.environ.get("VLLM_USE_V2_MODEL_RUNNER") != "1":
        raise ValueError("VLLM_USE_V2_MODEL_RUNNER=1 is required")
    if (
        os.environ.get("QWEN_RADIANCE_CACHE_ABI")
        or os.environ.get("QWEN_QUALIFIED_SPEED") == "1"
    ):
        raise ValueError("do not run inside the production cache or qualified worker")
    config = engine_config(args)
    model = bind_models(args)

    from vllm import LLM, SamplingParams

    llm = LLM(**config)
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(
        temperature=0,
        ignore_eos=True,
        max_tokens=args.max_tokens,
        detokenize=False,
    )
    prompts = [tokenizer.encode(task, add_special_tokens=False) for task in TASKS]
    if any(len(prompt) + args.max_tokens >= MAX_CONTEXT for prompt in prompts):
        raise ValueError("the workload must stay within the short context cap")
    request(llm.llm_engine, "warmup", prompts[0], params)
    before = counters(llm.get_metrics())
    rows = [
        request(llm.llm_engine, f"measure-{i}", prompt, params)
        for i, prompt in enumerate(prompts)
    ]
    after = counters(llm.get_metrics())
    counts = {name: after[name] - before[name] for name in COUNTERS}
    verify_observed_width(args.width, counts)
    if any(row["output_tokens"] != args.max_tokens for row in rows):
        raise ValueError("a screen request failed to reach the fixed output count")

    receipt = {
        "width": args.width,
        "eager": args.eager,
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "model": model,
        "engine_config": config,
        "rows": rows,
        "speculative": counts,
        "decode_tps": sum(r["output_tokens"] - r["first_output_tokens"] for r in rows)
        / sum(r["decode_s"] for r in rows),
        "total_tps": sum(r["output_tokens"] for r in rows)
        / sum(r["wall_s"] for r in rows),
        "scope": "short public coding prompts, greedy, no cache reuse",
    }
    with args.output.open("x") as file:
        json.dump(receipt, file, indent=2)
        file.write("\n")


def compare(paths):
    reports = [json.loads(path.read_text()) for path in paths]
    widths = [report["width"] for report in reports]
    if len(widths) != len(set(widths)) or 1 not in widths or 8 not in widths:
        raise ValueError(
            "comparison requires distinct widths and both M1 and M8 controls"
        )
    control = next(report for report in reports if report["width"] == 1)
    d7 = next(report for report in reports if report["width"] == 8)
    result = []
    for report in reports:
        if (
            report["model"]["target"] != control["model"]["target"]
            or (
                report["width"] != 1
                and report["model"]["draft"] != d7["model"]["draft"]
            )
            or report["benchmark_sha256"] != control["benchmark_sha256"]
            or report["eager"] != control["eager"]
            or len(report["rows"]) != len(control["rows"])
        ):
            raise ValueError(
                "target model, drafter, execution mode, or workload differs"
            )
        verify_observed_width(report["width"], report["speculative"])
        pairs = list(zip(control["rows"], report["rows"], strict=True))
        if any(
            a["prompt_sha256"] != b["prompt_sha256"]
            or a["output_tokens"] != b["output_tokens"]
            for a, b in pairs
        ):
            raise ValueError("prompt identities or generated lengths differ")
        result.append(
            {
                "width": report["width"],
                "exact_greedy_outputs_vs_m1": sum(
                    a["output_sha256"] == b["output_sha256"] for a, b in pairs
                ),
                "requests": len(pairs),
                "decode_tps": report["decode_tps"],
                "total_tps": report["total_tps"],
                "speculative": report["speculative"],
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    worker = commands.add_parser("worker")
    worker.add_argument("--width", type=int, choices=WIDTHS, required=True)
    worker.add_argument("--max-tokens", type=int, default=256)
    worker.add_argument(
        "--target", type=Path, default=Path("/models/Qwen3.8-27B-Uncensored-MXFP4-awq")
    )
    worker.add_argument(
        "--draft", type=Path, default=Path("/models/Qwen3.8-27B-DFlash2-FP8")
    )
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--eager", action="store_true")
    worker.add_argument("--allow-gpu", action="store_true")
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("reports", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "compare":
        print(json.dumps(compare(args.reports), indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
