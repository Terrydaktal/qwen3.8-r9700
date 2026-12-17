"""Opt-in, bounded KFD events for this worker, without SDK/GPU instrumentation."""

import fcntl
import hashlib
import json
import math
import os
import re
import select
import stat
import struct
import threading
import time
import uuid
from collections import deque
from pathlib import Path

# Linux KFD SMI UAPI: _IOWR('K', 0x1f, two u32 values).
SMI_IOCTL = (3 << 30) | (8 << 16) | (ord("K") << 8) | 0x1F
# Migration, page faults, queue eviction/restoration, and GPU unmapping.
# Never request ALL_PROCESS: the kernel filters this descriptor to our process.
EVENT_MASK = sum(1 << (event - 1) for event in range(5, 12))
MAX_SECONDS = 300
MAX_BYTES = 64 * 1024 * 1024


def open_events(gpu_id):
    with open("/dev/kfd", "rb", buffering=0) as device:
        args = bytearray(struct.pack("=II", gpu_id, 0))
        fcntl.ioctl(device.fileno(), SMI_IOCTL, args, True)
    _, fd = struct.unpack("=II", args)
    try:
        os.set_inheritable(fd, False)
        os.set_blocking(fd, False)
        if os.write(fd, struct.pack("=Q", EVENT_MASK)) != 8:
            raise OSError("incomplete KFD event mask write")
    except BaseException:
        os.close(fd)
        raise
    return fd


def clocks():
    return {
        "monotonic_ns": time.monotonic_ns(),
        "boottime_ns": time.clock_gettime_ns(time.CLOCK_BOOTTIME),
        "wall_ns": time.time_ns(),
    }


def gpu_ids():
    return sorted(
        {
            int(p.read_text())
            for p in Path("/sys/class/kfd/kfd/topology/nodes").glob("*/gpu_id")
        }
        - {0}
    )


class Capture:
    def __init__(self, path, trace_id, *, seconds=300, max_bytes=MAX_BYTES):
        if not 0 < seconds <= MAX_SECONDS or not 65536 <= max_bytes <= MAX_BYTES:
            raise ValueError("KFD capture exceeds approved bounds")
        self.path = Path(path)
        self.trace_id, self.seconds, self.max_bytes = trace_id, seconds, max_bytes
        self.pid = os.getpid()
        self.state = "pending"
        self.error_errno = None
        self.bytes = 0
        self.stop = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self.run, name="kfd-events", daemon=True)
        self.thread.start()
        return self

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=1)

    def health(self):
        return {
            "state": self.state,
            "pid": self.pid,
            "bytes": self.bytes,
            "duration_limit_seconds": self.seconds,
            "byte_limit": self.max_bytes,
            "error_errno": self.error_errno,
        }

    def run(self):
        fds = []
        output = None
        started = clocks()
        info = {
            "schema": "urn:coherence:kfd-process-events:v1",
            "pid": self.pid,
            "trace_id": self.trace_id,
            "event_mask": EVENT_MASK,
            "start_clock": started,
            "duration_limit_seconds": self.seconds,
            "byte_limit": self.max_bytes,
            "all_process_events": False,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "clock_note": "Queue records use driver boottime timestamps; clock pairs bind them to application monotonic time. Other event producers must be checked separately.",
            "coverage_limit": "The driver FIFO may drop events without a loss counter; absence alone is not proof.",
            "scope": "Numeric kernel events only; no chat, token or tensor contents; no GPU API calls or timing markers.",
        }
        try:
            parent = self.path.parent
            # Diagnostic destinations are pre-created by the host operator.
            if parent.is_symlink():
                raise ValueError("unsafe KFD capture directory")
            parent = parent.resolve(strict=True)
            mode = parent.stat()
            if mode.st_uid != os.getuid() or mode.st_mode & 0o077:
                raise ValueError("KFD capture directory must be owner-only")
            self.path = parent / self.path.name
            descriptor = os.open(
                self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
            )
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                os.close(descriptor)
                raise ValueError("KFD capture must be a regular file")
            output = os.fdopen(descriptor, "wb", buffering=0)
            nodes = gpu_ids()
            if not nodes:
                raise ValueError("no KFD GPU node")
            for gpu_id in nodes:
                fds.append(open_events(gpu_id))
            info["gpu_ids"] = nodes
            self.state = "capturing"
            # Leave a fixed allowance for the small immutable manifest.
            budget = self.max_bytes - 65536
            deadline = started["boottime_ns"] + int(self.seconds * 1e9)
            while not self.stop.is_set():
                remaining = (deadline - clocks()["boottime_ns"]) / 1e9
                if remaining <= 0:
                    self.state = "duration_limit"
                    break
                ready, _, _ = select.select(fds, [], [], min(remaining, 0.1))
                for fd in ready:
                    try:
                        data = os.read(fd, 8192)
                    except BlockingIOError:
                        continue
                    if not data:
                        raise OSError("KFD event stream ended")
                    if len(data) > budget - self.bytes:
                        self.state = "size_limit"
                        self.stop.set()
                        break
                    output.write(data)
                    self.bytes += len(data)
            if self.state == "capturing":
                self.state = "stopped"
        except (OSError, ValueError) as error:
            self.state = "failed"
            self.error_errno = getattr(error, "errno", None)
            info["error_type"] = type(error).__name__
        finally:
            for fd in fds:
                os.close(fd)
            if output is not None:
                output.close()
                self.path.chmod(0o400)
                info["sha256"] = hashlib.sha256(self.path.read_bytes()).hexdigest()
                info.update(self.health(), end_clock=clocks())
                manifest = self.path.with_name(self.path.name + ".json")
                with manifest.open("x") as stream:
                    json.dump(info, stream, indent=2)
                    stream.write("\n")
                manifest.chmod(0o400)


def start_if_approved(trace_id):
    path = os.environ.get("QWEN_KFD_CAPTURE_PATH")
    if not path:
        return None
    seconds = int(os.environ.get("QWEN_KFD_CAPTURE_SECONDS", "300"))
    return Capture(path, trace_id, seconds=seconds).start()


# The telemetry writer drains nonblocking fds. These limits apply even if every
# round stalls or every memory operation generates a KFD record.
PRE_NS = 3_000_000_000
POST_NS = 1_000_000_000
MAX_WINDOW_ROWS = 1024  # separate budgets for before and after trigger
ARM_ACTION = "capture_kfd_hitch_once"
EVICTION_REASONS = (
    "svm",
    "userptr",
    "ttm",
    "suspend",
    "criu_checkpoint",
    "criu_restore",
)


def _directory_fd(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    info = os.fstat(fd)
    if info.st_uid == os.geteuid() and not info.st_mode & 0o077:
        return fd
    os.close(fd)
    raise ValueError("capture directory must be owner-private")


def _arm_name(trace_id):
    if not re.fullmatch("[0-9a-f]{32}", str(trace_id)):
        raise ValueError("invalid worker trace ID")
    return f"arm-{trace_id}.json"


def arm_runtime_capture(
    prefix, *, threshold=200, seconds=300, trigger_on_eviction=False
):
    if (
        type(trigger_on_eviction) is not bool
        or not 1 <= threshold <= 60_000
        or not 2 <= seconds <= MAX_SECONDS
    ):
        raise ValueError("invalid hitch threshold or capture lifetime")
    health = json.loads(Path(str(prefix) + "-cache-jobs-health.json").read_bytes())
    trace = health.get("trace_id")
    name = _arm_name(trace)
    if not health.get("gpu_rounds") or not health.get("runtime_kfd_capture", {}).get(
        "supported"
    ):
        raise ValueError("worker does not report support for runtime KFD capture")
    directory = Path(str(prefix) + "-kfd-capture")
    directory.mkdir(mode=0o700, exist_ok=True)
    fd = _directory_fd(directory)
    try:
        arm = {
            "action": ARM_ACTION,
            "worker_trace_id": trace,
            "expires_at": time.time() + seconds,
            "min_round_ms": threshold,
            "trigger_on_eviction": trigger_on_eviction,
        }
        tmp = f".new-{uuid.uuid4().hex}"
        new_fd = os.open(
            tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600, dir_fd=fd
        )
        try:
            with os.fdopen(new_fd, "w") as output:
                json.dump(arm, output)
            # Keeping the ticket until the receipt is sealed also excludes a second
            # concurrent arm. Tickets from a previous worker have a different name.
            os.link(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
        finally:
            os.unlink(tmp, dir_fd=fd)
    finally:
        os.close(fd)
    return directory


def _driver_event(line, node):
    """Extract only UAPI timing, size, direction and reason fields, never addresses."""
    fields = line.split()
    event, ns = int(fields[0], 16), int(fields[1])
    if not 5 <= event <= 11 or ns < 0 or not re.fullmatch(rb"-[0-9]+", fields[2]):
        raise ValueError("unexpected KFD record")
    row = {
        "kind": "kfd",
        "event_id": event,
        "driver_ns": ns,
        "gpu_node": node,
        "event_pid": int(fields[2][1:]),
    }
    if event == 9:
        reason = int(fields[4])
        row.update(
            reason_code=reason,
            reason=EVICTION_REASONS[reason]
            if 0 <= reason < len(EVICTION_REASONS)
            else "unknown",
        )
    elif event == 10:
        # Some versions leave the normal completion flag blank.
        if fields[4:] not in ([], [b"R"], [b"0"]):
            raise ValueError("unexpected KFD restore flag")
        row["retry"] = fields[4:] == [b"R"]
    elif event in (5, 6, 11):
        address_size = re.fullmatch(rb"@[0-9a-fA-F]+\(([0-9a-fA-F]+)\)", fields[3])
        if not address_size:
            raise ValueError("invalid KFD range")
        row["pages"] = int(address_size[1], 16)
        if event in (5, 6):
            src, dst = fields[4].split(b"->")
            row.update(from_node=int(src, 16), to_node=int(dst, 16))
        row["reason_code"] = int(fields[6 if event == 5 else 5])
        if event == 6 and len(fields) > 6:
            row["error_code"] = int(fields[6])
    elif fields[4] in (b"R", b"W", b"M", b"U"):
        row["fault_flag"] = fields[4].decode("ascii")
    return row


# Linux uapi/linux/nsfs.h. KFD's capable(CAP_SYS_ADMIN) tests this namespace.
INITIAL_USER_NAMESPACE_INODE = 0xEFFFFFFD
CAP_SYS_ADMIN = 1 << 21


def _process_local_subscription(proc=Path("/proc/thread-self")):
    capabilities = re.search(
        r"^CapEff:\s*([0-9a-fA-F]+)$", (proc / "status").read_text(), re.MULTILINE
    )
    if not capabilities:
        return False
    if not int(capabilities[1], 16) & CAP_SYS_ADMIN:
        return True
    # Container-local capabilities grant no permissions in init_user_ns.
    return (proc / "ns/user").stat().st_ino != INITIAL_USER_NAMESPACE_INODE


class RuntimeKfdCapture:
    """A trace-bound, bounded KFD capture driven entirely by the telemetry writer."""

    def __init__(self, status_path, trace_id):
        self.directory = Path(str(status_path) + "-kfd-capture")
        self.trace_id = trace_id
        self.arm_name = _arm_name(trace_id)
        self.checked_at = 0
        self.dir_fd = None
        self.fds = {}
        self.state = "idle"
        self.last_receipt = None
        self.error = None

    def health(self):
        return {
            "supported": True,
            "state": self.state,
            "last_receipt": self.last_receipt,
            "error": self.error,
        }

    def _subscribe(self, directory_fd):
        marker = os.open(
            self.arm_name,
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=directory_fd,
        )
        with os.fdopen(marker, "rb") as stream:
            info = os.fstat(marker)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or info.st_size > 512
            ):
                raise ValueError("invalid KFD arm permissions or size")
            arm = json.loads(stream.read(513))
        if (
            not isinstance(arm, dict)
            or arm.get("worker_trace_id") != self.trace_id
            or arm.get("action") != ARM_ACTION
        ):
            raise ValueError("invalid KFD arm identity")
        expires, threshold = arm.get("expires_at"), arm.get("min_round_ms")
        trigger_on_eviction = arm.get("trigger_on_eviction", False)
        if (
            type(trigger_on_eviction) is not bool
            or type(expires) not in (int, float)
            or not 0 < expires <= time.time() + MAX_SECONDS
            or type(threshold) not in (int, float)
            or not 1 <= threshold <= 60_000
        ):
            raise ValueError("invalid KFD arm bounds")
        self.dir_fd = os.dup(directory_fd)
        self.identity = (info.st_dev, info.st_ino)
        self.started = clocks()
        self.deadline = self.started["monotonic_ns"] + max(
            0, int((expires - time.time()) * 1e9)
        )
        self.threshold = threshold
        self.trigger_on_eviction = trigger_on_eviction
        self.trigger = None
        self.pre = deque(maxlen=MAX_WINDOW_ROWS)
        self.post = []
        self.overflow_pre = self.overflow_post = self.parse_errors = 0
        self.read_budget_hits = 0
        self.partial = {}
        self.last_receipt = None
        self.error = None
        if self.deadline <= self.started["monotonic_ns"]:
            self._finish("expired")
            return
        # Some driver versions deliver all processes to a subscriber holding
        # CAP_SYS_ADMIN. Open only as an unprivileged worker in this mode.
        if not _process_local_subscription():
            raise PermissionError(
                "process-local KFD subscription cannot be established"
            )
        nodes = gpu_ids()
        if not 1 <= len(nodes) <= 16:
            raise ValueError("no supported KFD GPU topology")
        for node in nodes:
            fd = open_events(node)
            self.fds[fd] = node
            self.partial[fd] = b""
        self.state = "armed"

    def _record(self, row, now, reason=None):
        row["observed_monotonic_ns"] = now
        if self.trigger is None:
            while self.pre and self.pre[0]["observed_monotonic_ns"] < now - PRE_NS:
                self.pre.popleft()
            if reason:
                self.trigger = {"cause": reason, **row}
                self.state = "triggered"
            else:
                self.overflow_pre += len(self.pre) == self.pre.maxlen
                self.pre.append(row)
        elif now < self.trigger["observed_monotonic_ns"] + POST_NS:
            if len(self.post) < MAX_WINDOW_ROWS:
                self.post.append(row)
            else:
                self.overflow_post += 1

    def observe(self, values, start_ns, end_ns):
        if self.state not in ("armed", "triggered"):
            return
        now = time.monotonic_ns()
        if now >= self.deadline:
            return
        req, number, ms = (
            values.get("request_id"),
            values.get("round"),
            values.get("gpu_elapsed_ms"),
        )
        if (
            values.get("success") is not True
            or values.get("stream_match") is not True
            or values.get("job_kind") == "prefill"
            or not isinstance(req, str)
            or not re.fullmatch("[0-9a-f]{64}", req)
            or type(number) is not int
            or number < 0
            or type(ms) not in (float, int)
            or not math.isfinite(ms)
            or ms < 0
            or not self.started["monotonic_ns"] <= start_ns <= end_ns <= now
        ):
            return
        row = {
            "kind": "decode_round",
            "request_id": req,
            "round": number,
            "gpu_elapsed_ms": ms,
            "host_submit_start_ns": start_ns,
            "host_submit_end_ns": end_ns,
        }
        for key in ("scheduled_tokens", "computed_tokens"):
            if type(values.get(key)) is int and values[key] >= 0:
                row[key] = values[key]
        self._record(row, now, "gpu_round_hitch" if ms >= self.threshold else None)

    def _read_events(self):
        for fd, node in self.fds.items():
            # Bound memory and writer time even during a driver event storm.
            for _ in range(2):
                try:
                    data = os.read(fd, 8192)
                except BlockingIOError:
                    break
                if not data:
                    raise OSError("unexpected KFD EOF")
                now = time.monotonic_ns()
                lines = (self.partial[fd] + data).split(b"\n")
                tail = lines.pop()
                self.partial[fd] = tail if len(tail) <= 256 else b""
                self.parse_errors += len(tail) > 256
                for line in lines:
                    try:
                        if len(line) > 256:
                            raise ValueError("oversize KFD record")
                        row = _driver_event(line, node)
                    except (ValueError, IndexError):
                        self.parse_errors += 1
                        continue
                    self._record(
                        row,
                        now,
                        "kfd_queue_eviction"
                        if self.trigger_on_eviction and row["event_id"] == 9
                        else None,
                    )
            else:
                self.read_budget_hits += 1

    def poll(self):
        now = time.monotonic_ns()
        if self.dir_fd is None:
            if now < self.checked_at:
                return
            self.checked_at = now + 1_000_000_000
            try:
                fd = _directory_fd(self.directory)
                try:
                    self._subscribe(fd)
                finally:
                    os.close(fd)
            except FileNotFoundError as error:
                if self.dir_fd is not None:
                    self.error = type(error).__name__
                    self._finish("failed")
            except (OSError, ValueError) as error:
                self.error = type(error).__name__
                if self.dir_fd is not None:
                    self._finish("failed")
            return
        try:
            if now >= self.deadline:
                self._finish("expired")
                return
            self._read_events()
            if self.trigger and now >= self.trigger["observed_monotonic_ns"] + POST_NS:
                self._finish("captured")
        except OSError as error:
            self.error = type(error).__name__
            self._finish("failed")

    def _finish(self, state):
        self.state = state
        end = clocks()
        # Include only the last requested prehistory even when the ticket expired
        # in an idle worker with no observations after the initial ring filled.
        anchor = (
            self.trigger["observed_monotonic_ns"]
            if self.trigger
            else end["monotonic_ns"]
        )
        coverage_end = min(end["monotonic_ns"], self.deadline)
        rows = [
            row for row in self.pre if row["observed_monotonic_ns"] >= anchor - PRE_NS
        ]
        report = {
            "schema": "urn:coherence:kfd-round-capture:v1",
            "worker_trace_id": self.trace_id,
            "pid": os.getpid(),
            "event_mask": EVENT_MASK,
            "all_process_events": False,
            "start_clock": self.started,
            "end_clock": end,
            "gpu_ids": sorted(self.fds.values()),
            "status": state,
            "error": self.error,
            "trigger": self.trigger,
            "min_round_ms": self.threshold,
            "trigger_on_eviction": self.trigger_on_eviction,
            "requested_pre_ns": PRE_NS,
            "requested_post_ns": POST_NS,
            "available_pre_ns": min(
                PRE_NS, max(0, anchor - self.started["monotonic_ns"])
            ),
            "available_post_ns": min(POST_NS, max(0, coverage_end - anchor))
            if self.trigger
            else 0,
            "pre": rows,
            "post": self.post,
            "row_limit_per_side": MAX_WINDOW_ROWS,
            "capacity_drops_pre_since_arm": self.overflow_pre,
            "capacity_drops_post": self.overflow_post,
            "parse_errors": self.parse_errors,
            "residual_bytes": sum(map(len, self.partial.values())),
            "read_budget_hits": self.read_budget_hits,
            "kernel_fifo_loss_count": None,
            "window_clock": "writer observation monotonic; GPU duration alone does not timestamp execution",
        }
        for fd in self.fds:
            os.close(fd)
        self.fds.clear()
        directory_fd, self.dir_fd = self.dir_fd, None
        tmp = ".capture-" + uuid.uuid4().hex
        name = tmp[1:] + ".json"
        try:
            out = os.open(
                tmp,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory_fd,
            )
            try:
                with os.fdopen(out, "w") as stream:
                    json.dump(report, stream, separators=(",", ":"), allow_nan=False)
                os.link(tmp, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
            finally:
                os.unlink(tmp, dir_fd=directory_fd)
            self.last_receipt = name
        except OSError as error:
            self.error = type(error).__name__
            self.state = "receipt_failed"
        finally:
            try:
                info = os.stat(
                    self.arm_name, dir_fd=directory_fd, follow_symlinks=False
                )
                if (info.st_dev, info.st_ino) == self.identity:
                    os.unlink(self.arm_name, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
            finally:
                os.close(directory_fd)
                self.pre.clear()
                self.post.clear()

    def close(self):
        if self.dir_fd is not None:
            self._finish("stopped")
