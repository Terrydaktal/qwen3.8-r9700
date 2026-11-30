"""Time cold prefill or extensions of a GPU-resident synthetic history.

Run inside the isolated diagnostic server container. Normal compilation,
arithmetic, offloading and scheduling remain active; no stage profiler runs.
One generated token measures first-data latency, not decode throughput.
"""

import argparse
import asyncio
import hashlib
import json
import math
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import httpx
from qualify_speed_lifecycle import Suite

from qwen_r9700_lab.diagnostic_contract import seal, write_private


def repeat_tokens(seed, count):
    return (seed * ((count + len(seed) - 1) // len(seed)))[:count]


def cached_suffix_phase(path, chat, count):
    try:
        phases = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return next(
        (
            row for row in reversed(phases.get("recent", []))
            if row.get("chat_id") == chat["id"]
            and row.get("generation") == chat["generation"]
            and row.get("input_tokens") == count
        ),
        None,
    )


async def run_cached_suffixes(suite, args, report, seed, widths):
    status_prefix = suite.args.status_prefix
    phases = status_prefix.with_name(status_prefix.name + "-phases.json")
    if not phases.is_file():
        raise ValueError("cached suffix timing requires isolated worker phase telemetry")
    bank = "cached-suffix"
    for context in args.contexts:
        for repeat in range(args.repeats):
            # Rotate the widths so a particular case does not always run with
            # the smallest prefix or after the same preceding prefill.
            shift = repeat % len(widths)
            order = widths[shift:] + widths[:shift]
            chat = suite.chat(bank, f"{context}/{repeat}")
            prompt = repeat_tokens(seed, context)
            job = suite.stream("seed-cache", prompt, 1, chat)
            await asyncio.wait_for(asyncio.shield(job.task), 1200)
            initial = await job.result()
            await suite.absent(chat)
            initial_details = initial["usage"].get("prompt_tokens_details") or {}
            if initial_details.get("cached_tokens") != 0:
                raise AssertionError("new synthetic bank must start without a cached prefix")
            for width in order:
                previous_length = len(prompt)
                prompt = prompt + job.ids + repeat_tokens(seed, width)
                job = suite.stream(f"append-{width}", prompt, 1, chat)
                result = await job.result()
                await suite.absent(chat)
                usage = result["usage"]
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                if (
                    usage.get("prompt_tokens") != len(prompt)
                    or type(cached) is not int
                    or cached <= 0
                    or not previous_length - 8 <= cached <= previous_length + 1
                ):
                    raise AssertionError("extension did not reuse its previous GPU prefix")
                phase = await suite.wait(
                    partial(cached_suffix_phase, phases, chat, len(prompt)),
                    "cached suffix scheduler receipt missing",
                    timeout=5,
                )
                times = phase.get("timings_ms", {})
                prefill_ms = times.get("prefill")
                if (
                    phase.get("cached_tokens") != cached
                    or any(times.get(name, 0) > 0 for name in ("cache_restore", "gpu_queue", "handover"))
                    or type(prefill_ms) not in (float, int)
                    or not math.isfinite(prefill_ms)
                    or prefill_ms <= 0
                ):
                    raise AssertionError("scheduler did not observe an uninterrupted warm prefill")
                row = {
                    "base_context": context,
                    "repeat": repeat,
                    "appended_suffix_tokens": width,
                    "prompt_tokens": len(prompt),
                    "cached_tokens": cached,
                    "uncached_tokens": len(prompt) - cached,
                    "backend_prefill_ms": prefill_ms,
                    "first_data_seconds": job.first - job.started,
                    "first_output_sha256": result["sha256"],
                }
                report["cases"].append(row)
                checkpoint = args.output.with_name(
                    args.output.stem + f".step-{len(report['cases']):03d}.json"
                )
                write_private(checkpoint, seal(report))
                print(json.dumps(row), flush=True)


async def run(args):
    as_installed = getattr(args, "installed", False)
    cached_suffixes = getattr(args, "cached_suffixes", None)
    if cached_suffixes is not None and (
        not as_installed
        or not cached_suffixes
        or not args.contexts
        or any(width <= 0 for width in cached_suffixes)
        or len(set(cached_suffixes)) != len(cached_suffixes)
        or args.repeats <= 0
        or any(context <= 0 for context in args.contexts)
        or len(set(args.contexts)) != len(args.contexts)
    ):
        raise ValueError("cached suffix timing requires --installed and distinct positive context and suffix sizes")
    if as_installed:
        if args.legacy or getattr(args, "baseline_speed", False):
            raise ValueError("installed timing only measures the active worker")
        args.candidate_only = True
    if args.output.exists():
        raise ValueError("refusing to replace an existing result")
    original = json.loads(args.fixture.read_text())
    if original.get("synthetic") is not True:
        raise ValueError("an explicitly synthetic fixture is required")
    seed = original.get("prefix", original.get("prompt"))
    if not seed:
        raise ValueError("empty synthetic prefix")
    cfg = SimpleNamespace(
        base_url=args.base_url,
        abi=args.abi,
        run_id=f"prefill-speed-{time.time_ns()}",
        output=args.output,
        status_prefix=getattr(args, "status_prefix", Path("/dev/shm/qwen-prefill-diagnosis")),
        observe=False,
        case_group="prefill-speed",
    )
    report = {
        "schema": "urn:coherence:paired-prefill-speed:v1",
        "status": "RUNNING",
        "scope": "Unprofiled cold synthetic prefill plus one first token; same process, fresh chat generations",
        "cases": [],
        "candidate_only": args.candidate_only,
        "as_installed": as_installed,
        "baseline_speed": getattr(args, "baseline_speed", False),
        "fixture_sha256": hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    async with httpx.AsyncClient(base_url=args.base_url, timeout=1200) as client:
        suite = Suite(cfg, client)
        suite.sampling = {"temperature": 0, "top_k": 129, "seed": 0, "logprobs": 1}
        if cached_suffixes is not None:
            report.update(
                schema="urn:coherence:cached-suffix-prefill-speed:v1",
                scope="Unprofiled synthetic GPU-resident prefix plus appended suffix and one first token",
                suffix_tokens=cached_suffixes,
                sources=await suite.rpc("qwen_prefill_runtime_info"),
            )
            await run_cached_suffixes(suite, args, report, seed, cached_suffixes)
            report["status"] = "MEASURED"
            write_private(args.output, seal(report))
            return
        if as_installed:
            # Snapshot the installed dispatch once; reloading/reinstalling a
            # prefill probe can replace the very kernels being measured.
            report["sources"] = await suite.rpc("qwen_prefill_runtime_info")
        else:
            await suite.rpc("qwen_prefill_probe_reload")
            report["sources"] = await suite.rpc(
                "qwen_prefill_load_candidate_sources", [str(args.sources)]
            )
        variants = {
            "baseline": (args.baseline_attention, args.baseline_projection),
            "candidate": (args.attention, args.projection),
        }
        warm = suite.stream(
            "claim-bank", seed[:256], 1, suite.chat("paired-prefill", "warmup")
        )
        await warm.result()
        await suite.absent(warm.chat)
        for context in args.contexts:
            prompt = repeat_tokens(seed, context)
            # Counterbalance clock/temperature/order effects. Each new generation
            # supersedes the last bank, avoiding unrelated-chat RAM handovers.
            for repeat in range(args.repeats):
                order = (
                    ["candidate"] if args.candidate_only else ["baseline", "candidate"]
                )
                if args.legacy:
                    order.insert(0, "legacy")
                for name in order if repeat % 2 == 0 else reversed(order):
                    if as_installed:
                        installed = report["sources"]
                    elif name == "legacy":
                        installed = await suite.rpc("qwen_prefill_legacy_timing")
                    else:
                        # The frozen server may itself contain the speed hooks.
                        # Remove those too: otherwise a "baseline" can retain
                        # the candidate scan/convolution below its new wrapper.
                        await suite.rpc("qwen_prefill_legacy_timing")
                        attention, projection = variants[name]
                        installed = await suite.rpc(
                            "qwen_prefill_install_runtime",
                            [
                                str(attention),
                                str(projection),
                                (name == "candidate" and args.speed)
                                or (
                                    name == "baseline"
                                    and getattr(args, "baseline_speed", False)
                                ),
                            ],
                        )
                    chat = suite.chat("paired-prefill", f"{context}/{repeat}/{name}")
                    job = suite.stream(f"{context}-{repeat}-{name}", prompt, 1, chat)
                    await asyncio.wait_for(asyncio.shield(job.task), 1200)
                    result = await job.result()
                    await suite.absent(chat)
                    cached = (result["usage"].get("prompt_tokens_details") or {}).get(
                        "cached_tokens", 0
                    )
                    if cached != 0:
                        raise AssertionError("cold benchmark reused prompt tokens")
                    row = {
                        "context": context,
                        "repeat": repeat,
                        "variant": name,
                        "prompt_sha256": hashlib.sha256(
                            json.dumps(prompt, separators=(",", ":")).encode()
                        ).hexdigest(),
                        "first_data_seconds": job.first - job.started,
                        "tokens_per_second": context / (job.first - job.started),
                        "installed": installed,
                        **result,
                    }
                    phase_path = cfg.status_prefix.with_name(
                        cfg.status_prefix.name + "-phases.json"
                    )
                    if phase_path.exists():
                        phases = json.loads(phase_path.read_text())
                        phase = next(
                            (
                                p
                                for p in reversed(phases.get("recent", []))
                                if p.get("chat_id") == chat["id"]
                                and p.get("generation") == chat["generation"]
                            ),
                            None,
                        )
                        if phase is not None:
                            row["backend_timings_ms"] = phase.get("timings_ms", {})
                    report["cases"].append(row)
                    checkpoint = args.output.with_name(
                        args.output.stem + f".step-{len(report['cases']):03d}.json"
                    )
                    write_private(checkpoint, seal(report))
                    print(json.dumps(row), flush=True)
            outcomes = {
                r["sha256"]
                for r in report["cases"]
                if r["context"] == context and r["variant"] != "legacy"
            }
            if len(outcomes) != 1:
                raise AssertionError(
                    "first prediction differs; full-vector qualification also required"
                )
    report["status"] = "MEASURED"
    write_private(args.output, seal(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8081")
    parser.add_argument("--abi", required=True)
    for name in (
        "fixture",
        "sources",
        "baseline-attention",
        "baseline-projection",
        "attention",
        "projection",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=name in {"fixture", "output"})
    parser.add_argument("--contexts", type=int, nargs="+", default=[60000, 200000])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--cached-suffixes", type=int, nargs="+", metavar="TOKENS",
        help="With --installed, time suffixes appended to a GPU-resident prefix (for example 32 128 512 2048)",
    )
    parser.add_argument("--status-prefix", type=Path, default=Path("/dev/shm/qwen-prefill-diagnosis"))
    parser.add_argument(
        "--installed", action="store_true",
        help="Time the current worker with its existing dispatch in --candidate-only mode",
    )
    parser.add_argument(
        "--candidate-only",
        action="store_true",
        help="Measure only the candidate, for an isolated scheduler-capacity experiment",
    )
    parser.add_argument(
        "--speed",
        action="store_true",
        help="Also test prepared GDN and expanded input tiling",
    )
    parser.add_argument(
        "--baseline-speed",
        action="store_true",
        help="Retain prepared GDN, input tiling and dynamic convolution in the baseline too",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Include uncorrected pre-alignment attention/projection as an isolated timing control",
    )
    args = parser.parse_args()
    if not args.installed and not all((args.sources, args.baseline_attention, args.baseline_projection, args.attention, args.projection)):
        parser.error("explicit comparison requires both attention/projection builds and --sources")
    asyncio.run(run(args))
