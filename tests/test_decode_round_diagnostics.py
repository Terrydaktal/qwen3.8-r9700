import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "cache_timing",
    Path(__file__).resolve().parents[1] / "tools/analyze_cache_job_telemetry.py",
)
analyzer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analyzer)
BOOT, TRACE, REQUEST, BDF = "b" * 64, "c" * 32, "e" * 64, "0000:0d:00.0"


def round_record(number=2):
    return {
        "schema": analyzer.ROUND_SCHEMA,
        "pid": 17,
        "request_id": REQUEST,
        "cache_trace_id": TRACE,
        "monotonic_ns": 1_000_000_000 + (number - 2) * 58_000_000,
        "observed_at_ms": 2000 + (number - 2) * 58,
        "round": number,
        "round_ms": 58.0,
        "scheduled_shape": {"mode": "decode", "draft_widths": [7]},
    }


def event(stage, seq, **extra):
    return {
        "schema": analyzer.SCHEMA,
        "pid": 17,
        "request_id": REQUEST,
        "trace_id": TRACE,
        "clock_id": BOOT,
        "sequence": seq,
        "round": 2,
        "start_ns": 942_000_000,
        "end_ns": 1_000_000_000,
        "stage": stage,
        "thread_id": 45,
        **extra,
    }


def hardware(offset=0, **extra):
    return {
        "schema": analyzer.GPU_SCHEMA,
        "pci_bdf": BDF,
        "clock_id": BOOT,
        "monotonic_ns": 1_000_000_000 + offset * 1_000_000,
        "observed_at_ms": 2000 + offset,
        "gfx_clock_mhz": 2400,
        "indep_throttle_status": 1 << 57,
        "kfd_clients": [{"pid": 123, "queues": 7}],
        **extra,
    }


def test_decode_summary_separates_shape_and_verified_gpu_samples():
    rounds = [round_record(n) for n in (2, 3, 4)]
    rounds[2]["scheduled_shape"]["draft_widths"] = [1]
    events = [
        event(
            "gpu_round",
            n,
            round=n,
            gpu_elapsed_ms=57,
            thread_cpu_ms=4,
            success=True,
            stream_match=n != 3,
        )
        for n in (2, 3)
    ]
    summary = analyzer.analyze_decode(rounds, events, REQUEST)["decode_timing_summary"]
    assert [(s["rounds"], s["gpu_samples"]) for s in summary] == [(2, 1), (1, 0)]
    assert summary[0]["median_gpu_ms"] == 57 and summary[0]["median_submit_cpu_ms"] == 4
    assert summary[1]["median_gpu_ms"] is None


@pytest.mark.parametrize(
    "client_after,delta,expected", [(8, 842, True), (9, 842, False), (8, -1, False)]
)
def test_kfd_eviction_overlapping_round_needs_continuous_client(
    client_after, delta, expected
):
    rounds = [round_record(2), round_record(3)]
    rounds[1].update(monotonic_ns=2_000_000_000, observed_at_ms=3000, round_ms=880)
    events = [
        event("main_thread_round", 1),
        event(
            "main_thread_round",
            2,
            round=3,
            start_ns=1_120_000_000,
            end_ns=2_000_000_000,
        ),
    ]
    samples = [
        hardware(
            offset,
            kfd_clients=[
                {"pid": 22, "evicted_ms": count, "drm": [{"client_id": client}]}
            ],
        )
        for offset, count, client in ((0, 20, 8), (1000, 20 + delta, client_after))
    ]
    windows = analyzer.analyze_decode(rounds, events, REQUEST, samples, gpu_device=BDF)[
        "kfd_eviction_windows"
    ]
    assert bool(windows) == expected
    if expected:
        assert windows[0]["delta_evicted_ms"] == 842
        assert (
            windows[0]["longest_round"] == 3
            and windows[0]["longest_round_wall_ms"] == 880
        )


def test_request_joins_below_threshold_and_content_free(tmp_path):
    waits = event(
        "decode_sync_wait",
        4,
        active={"request_id": REQUEST, "round": 2},
        reason="after_cache_prepare",
    )
    del waits["round"], waits["request_id"]
    events = [
        event("main_thread_round", 1, off_cpu_ms=0.4),
        event("gpu_round", 2, gpu_elapsed_ms=57.99, thread_cpu_ms=4.5),
        event(
            "gpu_complete", 3, direction="store", logical_ranges=[[49, 1]], bytes=4096
        ),
        waits,
        event("gpu_round", 5, pid=18, gpu_elapsed_ms=100),
        event("gpu_round", 6, request_id="a" * 64),
        event(
            "round_execution_path",
            7,
            graph_mode="full",
            scheduler_mamba_blocks=[[1, 19]],
            worker_mamba_status="device_only",
            private="sensitive payload",
        ),
    ]
    sample = hardware(-100, unknown="sensitive payload")
    logs = {
        "round": [round_record(), round_record(3)],
        "cache": events,
        "gpu": [sample],
    }
    for name, rows in logs.items():
        (tmp_path / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    output = tmp_path / "report"
    analyzer.main(
        [
            "--decode-request-id",
            REQUEST,
            "--round-log",
            str(tmp_path / "round"),
            "--cache-log",
            str(tmp_path / "cache"),
            "--cache-log",
            str(tmp_path / "cache"),
            "--gpu-log",
            str(tmp_path / "gpu"),
            "--gpu-device",
            BDF,
            "--output",
            str(output),
        ]
    )
    report = json.loads(output.read_text())
    r, next_round = report["rounds"]
    assert r["round_ms"] == 58 and r["gpu_round"]["thread_cpu_ms"] == 4.5
    assert (
        r["main_thread_round"]["off_cpu_ms"] == 0.4
        and r["gpu_round"]["gpu_elapsed_ms"] == 57.99
    )
    assert r["sync_waits"][0]["join"] == "active_round_context"
    assert r["transfers"][0]["logical_ranges"] == [[49, 1]]
    assert r["round_execution_path"]["scheduler_mamba_blocks"] == [[1, 19]]
    assert r["gaps"] == [] and "missing_gpu_round" in next_round["gaps"]
    assert "no_path_sample_on_this_round" in next_round["gaps"]
    assert r["hardware"] == {
        "sample_index": 0,
        "skew_ms": -100.0,
        "wall_disagreement_ms": 0.0,
        "status": "matched",
    }
    assert report["gpu_samples"][0]["indep_throttle_status"] == 1 << 57
    assert next_round["hardware"]["sample_index"] == 0
    assert "sensitive payload" not in output.read_text()


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        ([hardware(751)], "no_sample_in_window"),
        ([hardware(observed_at_ms=2100)], "wall_clock_mismatch"),
        (
            [hardware(clock_id="f" * 64), hardware(pci_bdf="0000:08:00.0")],
            "no_sample_for_clock_and_device",
        ),
        ([hardware(-100), hardware(100)], "ambiguous_nearest_sample"),
        ([hardware(), hardware(gfx_clock_mhz=500)], "ambiguous_nearest_sample"),
        ([hardware(), hardware()], "matched"),
        ([hardware(-750)], "matched"),
    ],
)
def test_hardware_window_and_ties(samples, expected):
    report = analyzer.analyze_decode(
        [round_record()], [event("gpu_round", 1)], REQUEST, samples, gpu_device=BDF
    )
    assert report["rounds"][0]["hardware"]["status"] == expected
    assert bool(report["gpu_samples"]) == (expected == "matched")


def test_conflicting_evidence_and_nested_wait():
    legacy_wait = event("decode_sync_wait", 2, start_ns=960_000_000, end_ns=961_000_000)
    del legacy_wait["round"], legacy_wait["request_id"]
    events = [
        event("main_thread_round", 1),
        legacy_wait,
        event("gpu_round", 3),
        event("gpu_round", 4),
    ]
    report = analyzer.analyze_decode(
        [round_record(), round_record(), round_record(4)], events, REQUEST
    )
    r = report["rounds"][0]
    assert "ambiguous_gpu_round" in r["gaps"] and r["gpu_round"] is None
    assert r["sync_waits"][0]["join"] == "within_main_thread_interval"
    assert report["coverage"]["missing_intermediate_ordinals"] == 1
    assert len(report["rounds"]) == 2
    report = analyzer.analyze_decode(
        [round_record(), round_record() | {"round_ms": 99}], events, REQUEST
    )
    assert "conflicting_round_records" in report["rounds"][0]["gaps"]


def test_conflicting_boot_ids_prevent_hardware_join():
    events = [event("main_thread_round", 1), event("gpu_round", 2, clock_id="d" * 64)]
    report = analyzer.analyze_decode(
        [round_record()], events, REQUEST, [hardware()], gpu_device=BDF
    )
    r = report["rounds"][0]
    assert r["hardware"]["status"] == "clock_or_timestamp_unavailable"
    assert "conflicting_lifecycle_clocks" in r["gaps"] and r["gpu_round"] is None


def test_transition_windows_at_event_time_and_stationary_counterexample():
    rounds, events = [], []
    for ordinal in range(1, 65):
        r = round_record(ordinal)
        end = ordinal * 60_000_000
        r.update(round_ms=58 if ordinal <= 15 else 40, monotonic_ns=end)
        r["scheduled_shape"].update(request_count=1, scheduled_tokens=8)
        rounds.append(r)
        events.extend(
            [
                event(
                    "main_thread_round",
                    ordinal * 2,
                    round=ordinal,
                    start_ns=end - 60_000_000,
                    end_ns=end,
                ),
                event(
                    "gpu_round",
                    ordinal * 2 + 1,
                    round=ordinal,
                    start_ns=end - 8_000_000,
                    end_ns=end,
                    gpu_elapsed_ms=r["round_ms"] - 0.1,
                ),
            ]
        )
    for seq, ordinal in [(200, 15), (201, 44)]:
        end = ordinal * 60_000_000
        events.append(
            event(
                "gpu_submit",
                seq,
                round=ordinal,
                start_ns=end + 2_000_000,
                end_ns=end + 3_000_000,
                direction="store",
                job_id=seq,
            )
        )
    events.append(
        event(
            "decode_sync_wait",
            202,
            round=40,
            start_ns=40 * 60_000_000 - 2_000_000,
            end_ns=40 * 60_000_000 - 1_000_000,
            reason="long_response_recovery",
        )
    )
    first, fence, control = analyzer.analyze_decode(rounds, events, REQUEST)[
        "transitions"
    ]
    assert first["excluded_overlapping_rounds"] == [16]
    assert (
        first["before"]["round_range"] == [4, 15]
        and first["before"]["median_gpu_ms"] == 57.9
    )
    assert (
        first["after"]["round_range"] == [17, 28]
        and first["after"]["median_round_ms"] == 40
    )
    assert (
        control["before"]["median_round_ms"]
        == control["after"]["median_round_ms"]
        == 40
    )
    assert fence["excluded_overlapping_rounds"] == [40] and fence["before"][
        "round_range"
    ] == [28, 39]
    sparse = analyzer.analyze_decode(
        [r for r in rounds if r["round"] != 12], events, REQUEST
    )["transitions"][0]
    assert (
        sparse["before"]["median_gpu_ms"] is None
        and sparse["before"]["rounds_observed"] == 3
    )
    assert sparse["before"]["gap"] == "missing_round"


def test_cli_reports_hardware_recording_started_after_request(tmp_path):
    for filename, rows in {
        "r": [round_record()],
        "c": [event("gpu_round", 1)],
        "g": [hardware(86_400_000)],
    }.items():
        (tmp_path / filename).write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
    analyzer.main(
        [
            "--decode-request-id",
            REQUEST,
            "--round-log",
            str(tmp_path / "r"),
            "--cache-log",
            str(tmp_path / "c"),
            "--gpu-log",
            str(tmp_path / "g"),
            "--gpu-device",
            BDF,
            "--output",
            str(tmp_path / "report"),
        ]
    )
    coverage = json.loads((tmp_path / "report").read_text())["coverage"]
    assert coverage["hardware_status"] == {"no_sample_in_window": 1}
