"""KFD capture never exceeds its scope, byte budget or lifecycle bounds."""

import json
import os
import struct
import time

import pytest

from qwen_r9700_lab import radiance_kfd_trace as trace


@pytest.mark.parametrize(
    "seconds,size", [(0, 65536), (301, 65536), (1, 65535), (1, trace.MAX_BYTES + 1)]
)
def test_rejects_unapproved_bounds(tmp_path, seconds, size):
    with pytest.raises(ValueError):
        trace.Capture(tmp_path / "events", "id", seconds=seconds, max_bytes=size)


def test_no_trace_without_explicit_path(monkeypatch):
    monkeypatch.delenv("QWEN_KFD_CAPTURE_PATH", raising=False)
    assert trace.start_if_approved("id") is None


def test_event_subscription_is_process_specific():
    assert trace.EVENT_MASK == 0x7F0
    assert trace.EVENT_MASK & (1 << 63) == 0
    assert trace.SMI_IOCTL == 0xC0084B1F


def test_container_capability_is_distinct_from_host_capability(tmp_path, monkeypatch):
    (tmp_path / "status").write_text("CapEff:\t0000000000200000\n")
    (tmp_path / "ns").mkdir()
    namespace = tmp_path / "ns/user"
    namespace.touch()
    assert trace._process_local_subscription(tmp_path)
    monkeypatch.setattr(trace, "INITIAL_USER_NAMESPACE_INODE", namespace.stat().st_ino)
    assert not trace._process_local_subscription(tmp_path)
    (tmp_path / "status").write_text("CapEff:\t0000000000000000\n")
    assert trace._process_local_subscription(tmp_path)


def capture_pipe(tmp_path, monkeypatch, *, seconds=1, max_bytes=trace.MAX_BYTES):
    tmp_path.chmod(0o700)
    read, write = os.pipe()
    os.set_blocking(read, False)
    monkeypatch.setattr(trace, "gpu_ids", lambda: [51639])
    monkeypatch.setattr(trace, "open_events", lambda node: read)
    item = trace.Capture(
        tmp_path / "events.kfd", "test-id", seconds=seconds, max_bytes=max_bytes
    ).start()
    return item, read, write


def test_retains_raw_events_and_seals_identity_manifest(tmp_path, monkeypatch):
    item, read, write = capture_pipe(tmp_path, monkeypatch)
    event = b"9 100000 -42 51639 1\na 120000 -42 51639 R\n"
    os.write(write, event)
    deadline = time.monotonic() + 1
    while item.bytes < len(event) and time.monotonic() < deadline:
        time.sleep(0.005)
    item.close()
    os.close(write)
    assert item.state == "stopped"
    assert item.path.read_bytes() == event
    assert item.path.stat().st_mode & 0o777 == 0o400
    info = json.loads(item.path.with_name(item.path.name + ".json").read_text())
    assert info["trace_id"] == "test-id"
    assert info["pid"] == os.getpid()
    assert info["all_process_events"] is False
    assert info["end_clock"]["monotonic_ns"] >= info["start_clock"]["monotonic_ns"]
    with pytest.raises(OSError):
        os.fstat(read)


def test_size_limit_discards_whole_over_budget_read(tmp_path, monkeypatch):
    item, _, write = capture_pipe(tmp_path, monkeypatch, max_bytes=65540)
    os.write(write, b"over budget\n")
    item.thread.join(timeout=2)
    os.close(write)
    assert item.state == "size_limit"
    assert item.bytes == 0
    assert sum(p.stat().st_size for p in tmp_path.iterdir()) <= item.max_bytes


def test_idle_capture_expires_without_external_stop(tmp_path, monkeypatch):
    item, _, write = capture_pipe(tmp_path, monkeypatch, seconds=0.03)
    item.thread.join(timeout=1)
    os.close(write)
    assert item.state == "duration_limit"
    assert not item.thread.is_alive()


def test_existing_file_is_preserved(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    path = tmp_path / "events.kfd"
    path.write_bytes(b"preserved")
    monkeypatch.setattr(trace, "open_events", lambda node: pytest.fail("opened KFD"))
    item = trace.Capture(path, "test-id").start()
    item.thread.join(timeout=1)
    assert item.state == "failed"
    assert path.read_bytes() == b"preserved"


def test_unowned_public_directory_is_rejected(tmp_path, monkeypatch):
    tmp_path.chmod(0o755)
    monkeypatch.setattr(trace, "open_events", lambda node: pytest.fail("opened KFD"))
    item = trace.Capture(tmp_path / "events.kfd", "test-id").start()
    item.thread.join(timeout=1)
    assert item.state == "failed"
    assert not item.path.exists()


def test_ioctl_subscribes_and_cleans_device_fd(monkeypatch):
    read, write = os.pipe()
    monkeypatch.setattr(
        trace, "open", lambda *a, **kw: os.fdopen(os.dup(write), "wb"), raising=False
    )
    seen = []

    def ioctl(fd, command, args, mutate):
        seen.append((command, struct.unpack("=II", args)[0], mutate))
        args[:] = struct.pack("=II", 51639, os.dup(write))

    monkeypatch.setattr(trace.fcntl, "ioctl", ioctl)
    event_fd = trace.open_events(51639)
    assert os.read(read, 8) == struct.pack("=Q", trace.EVENT_MASK)
    assert seen == [(0xC0084B1F, 51639, True)]
    assert not os.get_inheritable(event_fd)
    os.close(event_fd)
    os.close(read)
    os.close(write)


TRACE_ID = "b" * 32
REQUEST = "a" * 64


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    now = [10_000_000_000]
    monkeypatch.setattr(trace.time, "monotonic_ns", lambda: now[0])
    prefix = tmp_path / "worker"
    (tmp_path / "worker-cache-jobs-health.json").write_text(
        json.dumps(
            {
                "trace_id": TRACE_ID,
                "gpu_rounds": {"enabled": True},
                "runtime_kfd_capture": {"supported": True},
            }
        )
    )
    item = trace.RuntimeKfdCapture(prefix, TRACE_ID)
    reader, writer = os.pipe2(os.O_NONBLOCK)
    opened = []

    def open_pipe(node):
        opened.append(node)
        return os.dup(reader)

    monkeypatch.setattr(trace, "gpu_ids", lambda: [31])
    monkeypatch.setattr(trace, "open_events", open_pipe)
    yield prefix, item, writer, now, opened
    item.close()
    os.close(reader)
    os.close(writer)


def observe_round(item, number, now, ms, **fields):
    item.observe(
        {
            "request_id": REQUEST,
            "round": number,
            "gpu_elapsed_ms": ms,
            "success": True,
            "stream_match": True,
            "scheduled_tokens": 8,
            "computed_tokens": 41_500,
            **fields,
        },
        now - 1,
        now,
    )


def receipt(item):
    path = item.directory / item.health()["last_receipt"]
    assert path.stat().st_mode & 0o777 == 0o600
    assert not (item.directory / item.arm_name).exists()
    return json.loads(path.read_bytes())


def test_runtime_no_subscriber_without_exact_private_worker_arm(runtime):
    prefix, item, _, now, opened = runtime
    item.poll()
    observe_round(item, 1, now[0], 418.0)
    assert item.health()["state"] == "idle" and not opened
    assert not item.directory.exists()
    directory = trace.arm_runtime_capture(prefix)
    marker = directory / item.arm_name
    marker.chmod(0o644)
    now[0] += 1_000_000_000
    item.poll()
    assert not opened
    marker.chmod(0o600)
    other = trace.RuntimeKfdCapture(prefix, "c" * 32)
    other.poll()
    assert not opened
    with pytest.raises(FileExistsError):
        trace.arm_runtime_capture(prefix)
    now[0] += 1_000_000_000
    item.poll()
    assert opened == [31]


def test_hitch_freezes_bounded_prehistory_and_keeps_post_and_request_identity(
    runtime, monkeypatch
):
    prefix, item, writer, now, opened = runtime
    monkeypatch.setattr(trace, "MAX_WINDOW_ROWS", 2)
    trace.arm_runtime_capture(prefix)
    item.poll()
    assert item.state == "armed"
    now[0] += 20
    observe_round(item, 1, now[0], 31)
    now[0] += trace.PRE_NS + 5
    observe_round(item, 2, now[0], 33)
    observe_round(item, 3, now[0], 34)
    os.write(writer, b"b 903 -18 @badface(8) f 1\n")
    item.poll()
    observe_round(item, 4, now[0], 425)
    assert item.state == "triggered"
    observe_round(item, 5, now[0], 35)
    os.write(writer, b"a 912 -18 f R\na 914 -18 f 0\n")
    item.poll()
    now[0] += trace.POST_NS + 5
    item.poll()
    report = receipt(item)
    assert item.state == "captured" and opened == [31]
    assert [v.get("round") for v in report["pre"]] == [3, None]
    assert report["trigger"]["cause"] == "gpu_round_hitch"
    assert (
        report["trigger"]["request_id"] == REQUEST and report["trigger"]["round"] == 4
    )
    assert "badface" not in json.dumps(report)
    assert report["pre"][-1]["pages"] == 8 and report["post"][1]["retry"] is True
    assert report["post"][0]["round"] == 5
    assert report["capacity_drops_pre_since_arm"] == report["capacity_drops_post"] == 1
    assert report["available_pre_ns"] == trace.PRE_NS
    assert report["available_post_ns"] == trace.POST_NS
    assert not item.fds
    assert len(list(item.directory.iterdir())) == 1


def test_queue_eviction_alone_triggers_one_window_and_handles_split_records(runtime):
    prefix, item, writer, now, _ = runtime
    trace.arm_runtime_capture(prefix, trigger_on_eviction=True)
    item.poll()
    os.write(writer, b"9 895 -18 f")
    item.poll()
    assert item.state == "armed"
    os.write(writer, b" 1\nbad\na 920 -18 f R\na 924 -18 f 0\n")
    item.poll()
    assert item.state == "triggered"
    now[0] += 1
    observe_round(item, 41, now[0], 346)
    now[0] += trace.POST_NS
    item.poll()
    report = receipt(item)
    assert (report["trigger"]["cause"], report["trigger"]["reason"]) == (
        "kfd_queue_eviction",
        "userptr",
    )
    assert [v.get("retry") for v in report["post"]] == [True, False, None]
    assert report["post"][-1]["round"] == 41
    assert report["parse_errors"] == 1
    assert report["kernel_fifo_loss_count"] is None


def test_trigger_filters_and_expiry_then_rearm(runtime):
    prefix, item, _, now, opened = runtime
    trace.arm_runtime_capture(prefix, seconds=2)
    item.poll()
    now[0] += 1
    for fields in (
        {"job_kind": "prefill"},
        {"stream_match": False},
        {"success": False},
        {"request_id": "raw id"},
        {"gpu_elapsed_ms": float("nan")},
    ):
        observe_round(item, 1, now[0], 430, **fields)
    observe_round(item, 2, now[0], 60)
    assert item.state == "armed"
    now[0] += 3_000_000_000
    item.poll()
    report = receipt(item)
    assert report["status"] == "expired" and report["trigger"] is None
    assert report["post"] == [] and not item.fds
    trace.arm_runtime_capture(prefix)
    item.poll()
    assert item.state == "armed" and opened == [31, 31]
    item.close()
    assert receipt(item)["status"] == "stopped"


def test_expired_ticket_never_subscribes_and_can_be_replaced(runtime):
    prefix, item, _, _, opened = runtime
    d = trace.arm_runtime_capture(prefix)
    marker = d / item.arm_name
    payload = json.loads(marker.read_bytes())
    payload["expires_at"] = time.time() - 3
    marker.write_text(json.dumps(payload))
    item.poll()
    assert not opened and receipt(item)["status"] == "expired"
    trace.arm_runtime_capture(prefix)


def test_partial_subscribe_failure_closes_first_descriptor_and_records_failure(
    runtime, monkeypatch
):
    prefix, item, writer, _, _ = runtime
    trace.arm_runtime_capture(prefix)
    first = os.dup(writer)
    monkeypatch.setattr(trace, "gpu_ids", lambda: [4, 8])

    def open_event(node):
        if node == 4:
            return first
        raise PermissionError("denied")

    monkeypatch.setattr(trace, "open_events", open_event)
    item.poll()
    with pytest.raises(OSError):
        os.fstat(first)
    assert item.state == "failed" and receipt(item)["error"] == "PermissionError"


@pytest.mark.parametrize(
    ("line", "fields"),
    [
        (
            b"5 2 -18 @cafe(10) 0->1f 1f:0 2",
            {"pages": 16, "from_node": 0, "to_node": 31, "reason_code": 2},
        ),
        (b"6 3 -18 @cafe(10) 1f->0 3 -16", {"reason_code": 3, "error_code": -16}),
        (b"7 4 -18 @cafe(1f) R", {"fault_flag": "R"}),
        (b"8 5 -18 @cafe(1f) M", {"fault_flag": "M"}),
        (b"9 6 -18 1f 0", {"reason": "svm"}),
        (b"9 7 -18 1f 2", {"reason": "ttm"}),
        (b"9 8 -18 1f 55", {"reason": "unknown", "reason_code": 55}),
    ],
)
def test_sanitized_driver_fields(line, fields):
    parsed = trace._driver_event(line, 31)
    assert all(parsed.get(k) == v for k, v in fields.items())
    assert "cafe" not in json.dumps(parsed)


def test_unrelated_evictions_retain_the_default_ticket_until_a_measured_hitch(runtime):
    prefix, item, writer, now, _ = runtime
    trace.arm_runtime_capture(prefix)
    item.poll()
    os.write(writer, b"9 2 -18 1f 0\na 3 -18 1f 0\n")
    item.poll()
    assert item.state == "armed"
    now[0] += 1
    observe_round(item, 12, now[0], 883)
    now[0] += trace.POST_NS
    item.poll()
    result = receipt(item)
    assert result["trigger"]["cause"] == "gpu_round_hitch"
    assert [r["event_id"] for r in result["pre"]] == [9, 10]
    assert result["trigger_on_eviction"] is False
