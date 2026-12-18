#!/usr/bin/env python3
"""Summarize a bounded worker KFD hitch receipt and correlate its observed evictions."""

import argparse
import json
from collections import Counter
from pathlib import Path

SCHEMA = "urn:coherence:kfd-round-capture:v1"


def _queue_intervals(events):
    """Pair by driver order and worker/node. A restore retry leaves the queue evicted."""
    active = {}
    intervals = []
    unmatched_restores = 0
    for event in sorted(events, key=lambda r: r["driver_ns"]):
        key = (event["event_pid"], event["gpu_node"])
        if event["event_id"] == 9:
            interval = active.setdefault(
                key,
                {
                    "event_pid": key[0],
                    "gpu_node": key[1],
                    "start_driver_ns": event["driver_ns"],
                    "reasons": Counter(),
                    "restore_retries": 0,
                    "depth": 0,
                },
            )
            interval["depth"] += 1
            interval["reasons"][event["reason"]] += 1
        elif event["event_id"] == 10:
            if key not in active:
                unmatched_restores += 1
                continue
            interval = active[key]
            if event["retry"]:
                interval["restore_retries"] += 1
                continue
            interval["depth"] -= 1
            if interval["depth"] == 0:
                del interval["depth"]
                interval["end_driver_ns"] = event["driver_ns"]
                interval["duration_ms"] = (
                    event["driver_ns"] - interval["start_driver_ns"]
                ) / 1e6
                intervals.append(active.pop(key))
    return intervals, list(active.values()), unmatched_restores


def _covered_ns(start, end, intervals):
    # Merge intersections: simultaneous queues cannot double-count wall time.
    covered, used_until = 0, start
    for a, b in sorted(intervals):
        left, right = max(a, used_until), min(b, end)
        if right > left:
            covered += right - left
            used_until = right
    return covered


def analyze(report):
    if report.get("schema") != SCHEMA:
        raise ValueError("unsupported KFD capture schema")
    before, after, trigger = report["pre"], report["post"], report["trigger"]
    if len(before) > 1024 or len(after) > 1024:
        raise ValueError("receipt exceeds runtime window size")
    rows = [*before, *([trigger] if trigger else []), *after]
    events = [row for row in rows if row["kind"] == "kfd"]
    intervals, open_intervals, unmatched = _queue_intervals(events)
    offsets = [
        clock["monotonic_ns"] - clock["boottime_ns"]
        for clock in (report["start_clock"], report["end_clock"])
    ]
    lo, hi = min(offsets), max(offsets)
    # Clock pairs bracket the observed offsets only. Across suspend the mapping
    # changes inside the window, so keep driver durations and reject the joins.
    stable = hi - lo <= 1_000_000
    inner = [(v["start_driver_ns"] + hi, v["end_driver_ns"] + lo) for v in intervals]
    outer = [(v["start_driver_ns"] + lo, v["end_driver_ns"] + hi) for v in intervals]
    joined = []
    for row in rows:
        if row["kind"] != "decode_round":
            continue
        start, seen = row["host_submit_start_ns"], row["observed_monotonic_ns"]
        duration = round(row["gpu_elapsed_ms"] * 1_000_000)
        if duration < 0 or seen < start:
            raise ValueError("invalid round timing")
        is_hitch = row["gpu_elapsed_ms"] >= report["min_round_ms"]
        if stable and seen - start >= duration:
            certain = _covered_ns(start, seen, inner)
            possible = _covered_ns(start, seen, outer)
            # The marker span lies somewhere inside the host submit-to-observed
            # envelope. At most the envelope's uncovered time can escape overlap.
            minimum = max(0, duration - ((seen - start) - certain)) / 1e6
            maximum = min(duration, possible) / 1e6
        else:
            minimum = maximum = None
        if is_hitch or maximum:
            joined.append(
                {
                    "request_id": row["request_id"],
                    "round": row["round"],
                    "gpu_elapsed_ms": row["gpu_elapsed_ms"],
                    "hitch": is_hitch,
                    "host_envelope_ms": (seen - start) / 1e6,
                    "overlap_min_ms": minimum,
                    "overlap_max_ms": maximum,
                }
            )
    return {
        "worker_trace_id": report["worker_trace_id"],
        "status": report["status"],
        "trigger_cause": trigger["cause"] if trigger else None,
        "driver_events": len(events),
        "completed_eviction_intervals": intervals,
        "open_eviction_intervals": open_intervals,
        "unmatched_restore_records": unmatched,
        "clock_offset_change_ns": hi - lo,
        "clock_join": "available" if stable else "offset changed by more than 1 ms",
        "rounds_observed": sum(row["kind"] == "decode_round" for row in rows),
        "hitches_and_possible_overlaps": joined,
        "loss": {
            key: report.get(key)
            for key in (
                "capacity_drops_pre_since_arm",
                "capacity_drops_post",
                "parse_errors",
                "residual_bytes",
                "kernel_fifo_loss_count",
            )
        },
        "interpretation": "Bounds apply only to reconstructed complete eviction intervals, assuming complete event pairs and a stable clock mapping. GPU marker timestamps on the host clock are unavailable. Unreported FIFO loss or a truncated interval can change the reconstruction.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    try:
        if args.receipt.stat().st_size > 2 * 1024 * 1024:
            raise ValueError("receipt exceeds runtime size")
        report = analyze(json.loads(args.receipt.read_bytes()))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
