"""Offline overlap estimates keep driver and GPU clock limitations explicit."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools" / "analyze_kfd_round_capture.py"
spec = importlib.util.spec_from_file_location("kfd_round_analysis", TOOL)
analyzer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyzer)


def driver(kind, ms, *, retry=False, reason="svm", node=14):
    return {
        "kind": "kfd",
        "event_pid": 92,
        "gpu_node": node,
        "event_id": kind,
        "driver_ns": ms * 1_000_000,
        "retry": retry,
        "reason": reason,
    }


def sample(start_ms=10, seen_ms=1010, duration_ms=883):
    return {
        "kind": "decode_round",
        "cause": "gpu_round_hitch",
        "round": 304,
        "request_id": "f" * 64,
        "gpu_elapsed_ms": duration_ms,
        "host_submit_start_ns": start_ms * 1_000_000,
        "observed_monotonic_ns": seen_ms * 1_000_000,
    }


def report(events, *, drift_ns=0, trigger=None):
    return {
        "schema": analyzer.SCHEMA,
        "worker_trace_id": "a" * 32,
        "status": "captured",
        "start_clock": {"monotonic_ns": 5, "boottime_ns": 5},
        "end_clock": {
            "monotonic_ns": 2_000_000_000 + drift_ns,
            "boottime_ns": 2_000_000_000,
        },
        "pre": events,
        "post": [],
        "trigger": trigger or sample(),
        "min_round_ms": 200,
        "kernel_fifo_loss_count": None,
        "capacity_drops_post": 0,
    }


def test_bounds_nested_driver_intervals_and_excludes_restore_retries():
    result = analyzer.analyze(
        report(
            [
                driver(9, 100),
                driver(9, 110, reason="userptr"),
                driver(10, 310, retry=True),
                driver(10, 410),
                driver(10, 910),
            ]
        )
    )
    (interval,) = result["completed_eviction_intervals"]
    assert interval["duration_ms"] == 810
    assert (
        interval["reasons"] == {"svm": 1, "userptr": 1}
        and interval["restore_retries"] == 1
    )
    (row,) = result["hitches_and_possible_overlaps"]
    assert row["overlap_min_ms"] == 693 and row["overlap_max_ms"] == 810
    assert row["round"] == 304


def test_separate_nodes_and_truncated_evictions():
    result = analyzer.analyze(
        report(
            [
                driver(10, 70),
                driver(9, 90),
                driver(10, 250),
                driver(9, 120, node=42),
                driver(10, 400, node=42),
                driver(9, 450),
            ]
        )
    )
    # Union [90,400] rather than adding both nodes' overlapping intervals.
    (row,) = result["hitches_and_possible_overlaps"]
    assert row["overlap_max_ms"] == 310
    assert result["unmatched_restore_records"] == 1
    assert result["open_eviction_intervals"][0]["start_driver_ns"] == 450_000_000


def test_rejects_shifted_clock_and_impossible_gpu_envelope():
    events = [driver(9, 90), driver(10, 510)]
    for item in [
        report(events, drift_ns=20_000_000),
        report(events, trigger=sample(10, 30, 883)),
    ]:
        result = analyzer.analyze(item)
        assert result["completed_eviction_intervals"][0]["duration_ms"] == 420
        (row,) = result["hitches_and_possible_overlaps"]
        assert row["overlap_min_ms"] is None and row["overlap_max_ms"] is None


def test_empty_active_window_cli_and_rejects_wrong_input(tmp_path):
    empty = report([])
    empty.update(status="expired", trigger=None)
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(empty))
    result = subprocess.run(
        [sys.executable, TOOL, path], capture_output=True, text=True, check=True
    )
    summary = json.loads(result.stdout)
    assert summary["trigger_cause"] is None and summary["rounds_observed"] == 0
    assert summary["loss"]["kernel_fifo_loss_count"] is None
    with pytest.raises(ValueError, match="unsupported"):
        analyzer.analyze({})
