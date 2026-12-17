"""Bounded, content-free cache and round diagnostics. No added GPU waits.

Installed as qwen_radiance_cache_telemetry beside the pinned vLLM package.
The transfer adapter reuses timings which vLLM has already completed/read.
Nothing starts on import; configure() is called by the serving scheduler.
Optional generation timing adds two HIP markers per round, collected by the
writer after completion. It does not enable the stage profiler.
"""

# Diagnostic failures must not change a model/cache operation's result.
# ruff: noqa: BLE001

from __future__ import annotations

import atexit
import contextlib
import fcntl
import functools
import gc
import hashlib
import json
import math
import os
import resource
import stat
import sys
import threading
import time
import uuid
from collections import deque
from itertools import pairwise
from pathlib import Path

SCHEMA = "urn:coherence:cache-job-timings:v1"
DEFAULT_STATUS = "/dev/shm/qwen-radiance-fair-public"
MAX_BYTES = 16 * 1024 * 1024
MAX_PENDING = 4096
MAX_JOBS = 256
MAX_GPU_ROUNDS = 64
MEMORY_SAMPLE_NS = 1_000_000_000
MAX_MEMORY_SOURCE_BYTES = 64 * 1024
_recorder = None
_local = threading.local()
_round = {}
_gpu_origins = {}
_runtime_hooks_installed = False
_completion_baseline = None
_cache_loads = {}
_cache_loads_lock = threading.Lock()
_CACHE_LOAD_STAGES = ("disk_read", "decompression", "checksum", "restore_buffer_copy")
_CACHE_LOAD_INTERVAL_NS = 100_000_000
_MAX_CACHE_LOADS = 64

# No paths, exception messages, keys, token values, pointers or tensor contents.
_IDENTITIES = {
    "chat_id",
    "client_attempt_id",
    "generation",
    "request_id",
    "external_request_id",
    "http_request_id",
    "graph_id",
}
_COUNTS = {
    "scheduler_mamba_column",
    "round",
    "computed_tokens",
    "input_tokens",
    "scheduled_tokens",
    "job_id",
    "bytes",
    "block_count",
    "gc_generation",
    "collected",
    "uncollectable",
    "voluntary_switches",
    "involuntary_switches",
    "origin_thread_id",
    "endpoint_tokens",
    "hash_size",
    "cached_tokens",
    "dependency_count",
    "missing_dependencies",
    "pending_dependencies",
    "tier_index",
    "status_code",
    "compared_tokens",
    "previous_tokens",
    "current_tokens",
    "canonical_tokens",
    "admitted_tokens",
    "suffix_tokens",
    "first_difference",
    "previous_characters",
    "current_characters",
    "compared_characters",
    "difference_position",
    "previous_fields",
    "current_fields",
    "compared_fields",
    "message_index",
    "dropped_records",
    "host_mem_available_bytes",
    "host_mem_total_bytes",
    "host_swap_total_bytes",
    "host_swap_free_bytes",
    "host_swapin_pages",
    "host_swapout_pages",
    "host_pgmajfault",
    "host_anon_refaults",
    "host_memory_psi_some_us",
    "host_memory_psi_full_us",
    "cgroup_memory_current_bytes",
    "cgroup_anon_bytes",
    "cgroup_shmem_bytes",
    "cgroup_file_bytes",
    "cgroup_anon_refaults",
    "cgroup_pgmajfault",
    "cgroup_swapin_pages",
    "cgroup_swapout_pages",
    "cgroup_swapin_zero_pages",
    "cgroup_memory_psi_some_us",
    "cgroup_memory_psi_full_us",
    "memory_missing_fields",
    "memory_read_errors",
    "memory_parse_errors",
}
_LABELS = {
    "job_kind",
    "direction",
    "reason",
    "cache_source",
    "outcome",
    "comparison",
    "diagnostic_status",
    "operation",
    "unit",
    "scope",
    "graph_mode",
    "scheduler_mamba_status",
    "worker_mamba_status",
}
_LABEL_VALUES = {
    "eager",
    "piecewise",
    "full",
    "device_only",
    "gpu",
    "filesystem",
    "store",
    "load",
    "after_cache_prepare",
    "long_response_recovery",
    "tail_flush",
    "shutdown",
    "generation",
    "prefill",
    "execute_return",
    "execute_failed",
    "sample_return",
    "sample_failed",
    "gpu_endpoint",
    "offload_endpoint",
    "gpu_blocks",
    "hit",
    "miss",
    "rejected",
    "loading",
    "no_endpoint",
    "response_end_disabled",
    "prompt_does_not_extend_endpoint",
    "multimodal_request",
    "prompt_embeddings",
    "lora_request",
    "prefix_cache_disabled",
    "prefix_identity_unavailable",
    "cache_salt_changed",
    "prefix_hash_changed",
    "partial_prefix_changed",
    "prefix_identity_changed",
    "endpoint_schema_mismatch",
    "invalid_endpoint_metadata",
    "invalid_endpoint_token_count",
    "invalid_endpoint_block_size",
    "endpoint_not_ahead",
    "aligned_endpoint",
    "unsupported_blocks_per_chunk",
    "hash_block_size_mismatch",
    "cache_group_count_mismatch",
    "cache_group_block_size_mismatch",
    "missing_dependencies",
    "pending_dependencies",
    "no_endpoint_tier",
    "matching_endpoint",
    "matching_earlier_endpoint",
    "normal_prefix_lookup",
    "unspecified",
    "unknown",
    "raw_to_reencoded",
    "output_to_message",
    "template_normalization",
    "prompt_prefix",
    "input_processor",
    "complete",
    "incomplete",
    "unavailable",
    "not_applicable",
    "missing",
    "unsupported",
    "evicted",
    "restart",
    "dropped",
    "failed",
    "partial_output",
    "configuration_changed",
    "overlapping_requests",
    "missing_previous_output",
    "missing_cache_salt",
    "matching_prefix",
    "content_trim",
    "reasoning_trim",
    "leading_delimiter",
    "inline_reasoning_split",
    "assistant_delimiters",
    "trim",
    "delimiter",
    "tokens",
    "characters",
    "message_fields",
    "assistant_message_without_terminator",
    "unsupported_output_mode",
    "unsupported_prompt_mode",
    "missing_identity",
    "unsupported_messages",
    "overlapping_or_unavailable",
    "setup_unavailable",
    "no_previous_journal",
    "history_changed",
    "output_changed",
    "already_exact",
    "nonlossless_text_roundtrip",
    "changed_text_or_context_limit",
    "preserved_generated_tokens",
    "incremental_suffix_encoded",
    "incremental_generated_tokens",
    "rendered_assistant_prefix_preserved",
    "canonical_history_changed",
    "raw_assistant_correspondence_unverified",
    "canonical_render_unavailable",
    "incremental_unsupported_tokenizer_or_template",
    "incremental_rendered_prefix_changed",
    "incremental_decoded_text_changed",
    "incremental_unavailable",
    "render_unavailable",
    "input_processor_changed",
    "incomplete_answer",
    "journal_saved",
    "journal_unavailable",
    "invalid_identity",
    "storage_unavailable",
    "no_record",
    "identity_changed",
    "pending_budget",
    "construction_changed",
    "overlapping_or_stale_request",
    "journal_changed",
    "history_boundary_missing",
    "history_or_output_changed",
    "unsupported_boundary",
    "prompt_not_extended",
    "canonical_prefix_changed",
    "token_budget",
    "unsupported_tokens",
}
_METRICS = {
    "cache_preview_ms",
    "gpu_elapsed_ms",
    "queue_ms",
    "lifetime_ms",
    "gpu_inter_round_gap_ms",
    "gpu_inter_prefill_gap_ms",
    "thread_user_ms",
    "thread_system_ms",
    "off_cpu_ms",
}


def fields(values):
    """A whitelist is enforced at the sink, including calls from runtime hooks."""
    result = {}
    for name, value in values.items():
        if name in _IDENTITIES and isinstance(value, str) and len(value) == 64:
            if all(c in "0123456789abcdef" for c in value):
                result[name] = value
        elif (
            name in _COUNTS
            and type(value) is int
            and value >= 0
            or name in _LABELS
            and isinstance(value, str)
            and value in _LABEL_VALUES
        ):
            result[name] = value
        elif name in _METRICS and isinstance(value, (int, float)):
            if math.isfinite(value) and value >= 0:
                result[name] = round(value, 6)
        elif (
            name
            in {
                "success",
                "indices_truncated",
                "stream_match",
                "streaming",
                "equal",
                "trim_changed",
                "delimiter_changed",
                "history_changed",
                "config_changed",
                "comparison_complete",
                "processed_endpoint_known",
                "difference_position_available",
                "recognized_stop_marker_removed",
            }
            and type(value) is bool
        ):
            result[name] = value
        elif name == "scheduler_mamba_blocks" and isinstance(value, (tuple, list)):
            if len(value) <= 16 and all(
                isinstance(row, (tuple, list)) and len(row) == 2
                and all(type(v) is int and v >= 0 for v in row) for row in value
            ):
                # Allocation indices are process-local integers, never device pointers.
                result[name] = [list(row) for row in value]
        elif name in {"logical_ranges", "job_ids"} and isinstance(value, (tuple, list)):
            # Logical indices only, never physical addresses or cache-key bytes.
            if name == "job_ids":
                result[name] = [
                    v for v in value[:MAX_JOBS] if type(v) is int and v >= 0
                ]
            else:
                result[name] = [
                    [v for v in row[:64] if type(v) is int and v >= 0]
                    for row in value[:16]
                    if isinstance(row, (list, tuple))
                ]
    return result


class MemoryPressureSamples:
    """One bounded writer-thread sample per second; never read session data.

    Cumulative counters allow analysis over a blocked serving-thread interval.
    Missing counters are omitted, not reported as zero. All source paths remain
    private implementation details and never enter records or health output.
    """

    def __init__(self):
        self.last_sample_ns = None
        self.samples = self.read_errors = self.parse_errors = 0
        self.status = "inactive"
        self.missing = []
        self.failed_sources = []
        self.cgroup = None
        self.cgroup_discovered = False
        self.cgroup_status = "pending"

    @staticmethod
    def _read(path):
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        try:
            data = os.read(fd, MAX_MEMORY_SOURCE_BYTES + 1)
            if len(data) > MAX_MEMORY_SOURCE_BYTES:
                raise ValueError("memory source exceeds bound")
            return data.decode("ascii")
        finally:
            os.close(fd)

    @staticmethod
    def _integer(value):
        if not value.isascii() or not value.isdecimal() or len(value) > 20:
            raise ValueError("invalid memory counter")
        result = int(value)
        if result > 2**64 - 1:
            raise ValueError("memory counter exceeds bound")
        return result

    def _source(self, name, path):
        try:
            return self._read(path)
        except OSError:
            self.read_errors += 1
        except (UnicodeError, ValueError):
            self.parse_errors += 1
        self.failed_sources.append(name)
        return None

    def _discover_cgroup(self):
        self.cgroup_discovered = True
        text = self._source("cgroup_discovery", Path("/proc/self/cgroup"))
        if text is None:
            self.cgroup_status = "failed"
            return
        for line in text.splitlines():
            parts = line.split(":", 2)
            if len(parts) != 3 or parts[:2] != ["0", ""]:
                continue
            path = parts[2]
            if (
                not path.startswith("/")
                or any(part in {".", ".."} for part in path.split("/"))
                or "\x00" in path
            ):
                self.parse_errors += 1
                self.cgroup_status = "failed"
                return
            self.cgroup = Path("/sys/fs/cgroup") / path.lstrip("/")
            self.cgroup_status = "complete"
            return
        self.cgroup_status = "unsupported"

    def _mapped(self, values, source, path, mapping, *, kib=False):
        text = self._source(source, path)
        expected = set(mapping.values())
        if text is not None:
            seen = set()
            for line in text.splitlines():
                parts = line.split()
                if not parts or parts[0].rstrip(":") not in mapping:
                    continue
                key = parts[0].rstrip(":")
                target = mapping[key]
                try:
                    if target in seen or len(parts) != (3 if kib else 2):
                        raise ValueError("invalid memory row")
                    seen.add(target)
                    if kib and parts[2] != "kB":
                        raise ValueError("invalid memory unit")
                    number = self._integer(parts[1])
                    values[target] = number * 1024 if kib else number
                except ValueError:
                    values.pop(target, None)
                    self.parse_errors += 1
        self.missing.extend(sorted(expected - values.keys()))

    def _pressure(self, values, source, path, prefix):
        text = self._source(source, path)
        expected = {f"{prefix}_memory_psi_{kind}_us" for kind in ("some", "full")}
        if text is not None:
            seen = set()
            for line in text.splitlines():
                parts = line.split()
                if not parts or parts[0] not in {"some", "full"}:
                    continue
                target = f"{prefix}_memory_psi_{parts[0]}_us"
                try:
                    totals = [
                        part[6:] for part in parts[1:] if part.startswith("total=")
                    ]
                    if len(totals) != 1 or target in seen:
                        raise ValueError("invalid pressure counter")
                    seen.add(target)
                    values[target] = self._integer(totals[0])
                except ValueError:
                    values.pop(target, None)
                    self.parse_errors += 1
        self.missing.extend(sorted(expected - values.keys()))

    def sample(self, recorder, now_ns):
        # Called by Recorder._writer only; never by flush(), producer hooks, or
        # API recorders. Slow diagnostics cannot stall model execution.
        if not recorder.worker_first_work_hooks or (
            self.last_sample_ns is not None
            and now_ns - self.last_sample_ns < MEMORY_SAMPLE_NS
        ):
            return
        self.last_sample_ns = now_ns
        self.missing, self.failed_sources = [], []
        before = (self.read_errors, self.parse_errors)
        values = {}
        if not self.cgroup_discovered:
            self._discover_cgroup()
        self._mapped(
            values,
            "meminfo",
            Path("/proc/meminfo"),
            {
                "MemAvailable": "host_mem_available_bytes",
                "MemTotal": "host_mem_total_bytes",
                "SwapTotal": "host_swap_total_bytes",
                "SwapFree": "host_swap_free_bytes",
            },
            kib=True,
        )
        self._mapped(
            values,
            "vmstat",
            Path("/proc/vmstat"),
            {
                "pswpin": "host_swapin_pages",
                "pswpout": "host_swapout_pages",
                "pgmajfault": "host_pgmajfault",
                "workingset_refault_anon": "host_anon_refaults",
            },
        )
        self._pressure(values, "host_pressure", Path("/proc/pressure/memory"), "host")
        if self.cgroup is not None:
            text = self._source("cgroup_current", self.cgroup / "memory.current")
            if text is not None:
                try:
                    values["cgroup_memory_current_bytes"] = self._integer(text.strip())
                except ValueError:
                    self.parse_errors += 1
            if "cgroup_memory_current_bytes" not in values:
                self.missing.append("cgroup_memory_current_bytes")
            self._mapped(
                values,
                "cgroup_stat",
                self.cgroup / "memory.stat",
                {
                    "anon": "cgroup_anon_bytes",
                    "shmem": "cgroup_shmem_bytes",
                    "file": "cgroup_file_bytes",
                    "workingset_refault_anon": "cgroup_anon_refaults",
                    "pgmajfault": "cgroup_pgmajfault",
                    "pswpin": "cgroup_swapin_pages",
                    "pswpout": "cgroup_swapout_pages",
                    "swpin_zero": "cgroup_swapin_zero_pages",
                },
            )
            self._pressure(
                values, "cgroup_pressure", self.cgroup / "memory.pressure", "cgroup"
            )
        else:
            self.missing.append("cgroup")
        self.status = "complete" if not self.missing else "incomplete"
        self.samples += 1
        recorder.emit(
            "host_memory_pressure",
            now_ns,
            time.monotonic_ns(),
            {
                **values,
                "diagnostic_status": self.status,
                "memory_missing_fields": len(self.missing),
                "memory_read_errors": self.read_errors - before[0],
                "memory_parse_errors": self.parse_errors - before[1],
            },
        )

    def health(self):
        return {
            "status": self.status,
            "interval_ms": MEMORY_SAMPLE_NS // 1_000_000,
            "samples": self.samples,
            "read_errors": self.read_errors,
            "parse_errors": self.parse_errors,
            "last_sample_ns": self.last_sample_ns,
            "missing_fields": self.missing,
            "failed_sources": self.failed_sources,
            "cgroup_discovery": self.cgroup_status,
        }


def _valid_capture_digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


class NativeRoundCapture:
    """A bounded operator arm polled by the telemetry writer."""

    window_s = 0.6
    round_history_ns = 2_000_000_000
    max_arm_seconds = 3600

    def __init__(self, status_path, trace_id, clock_id=None):
        self.directory = Path(str(status_path) + "-native-capture")
        self.trace_id = trace_id
        self.clock_id = clock_id
        self.checked_at = 0.0
        self.arm = None
        self.previous = None
        self.consecutive = 0
        self.active = False
        self.phase = "slow"
        self.slow = None
        self.history = deque(maxlen=256)
        self.replays = deque(maxlen=256)
        self.gpu_times = deque(maxlen=256)
        self.finished = deque(maxlen=1)
        self.last_result = None

    def _directory_fd(self):
        fd = os.open(self.directory, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
        info = os.fstat(fd)
        if info.st_uid == os.geteuid() and not info.st_mode & 0o077:
            return fd
        os.close(fd)
        raise ValueError("capture directory must be owner-private")

    def read_arm(self, directory_fd):
        fd = os.open(
            "arm.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd
        )
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or info.st_size > 1024
            ):
                return None
            arm = json.loads(stream.read(1025))
        if (
            not isinstance(arm, dict)
            or arm.get("worker_trace_id") != self.trace_id
            or arm.get("action") != "capture_native_gpu_once"
        ):
            return None
        expires = arm.get("expires_at")
        if (
            type(expires) not in (float, int)
            or not 0 < expires <= time.time() + self.max_arm_seconds
        ):
            return None
        low = arm.get("min_context", 35_000)
        high = arm.get("max_context", 65_000)
        slow_ms = arm.get("min_round_ms", 52)
        recovery_ms = arm.get("recovery_round_ms", 46)
        paired = arm.get("paired", False)
        chat = arm.get("chat_id")
        if (
            type(low) is not int
            or type(high) is not int
            or not 0 <= low <= high <= 2_000_000
            or type(slow_ms) not in (int, float)
            or not 1 <= slow_ms <= 500
            or type(paired) is not bool
            or (
                paired
                and (
                    type(recovery_ms) not in (int, float)
                    or not 1 <= recovery_ms < slow_ms
                )
            )
            or (chat is not None and not _valid_capture_digest(chat))
        ):
            return None
        return {
            "file": (info.st_dev, info.st_ino),
            "expires_at": expires,
            "min_context": low,
            "max_context": high,
            "min_round_ms": slow_ms,
            "recovery_round_ms": recovery_ms,
            "paired": paired,
            "chat_id": chat,
            "pair_id": hashlib.sha256(
                f"{self.trace_id}:{info.st_dev}:{info.st_ino}:{expires}".encode()
            ).hexdigest()[:32],
        }

    def poll(self):
        now = time.monotonic()
        if self.finished:
            report, fd, arm, trigger, ready_ns = self.finished[0]
            if time.monotonic_ns() >= ready_ns:
                self.finished.popleft()
                self.finish(report, fd, arm, trigger)
        if self.active or now < self.checked_at:
            return
        self.checked_at = now + 1
        latest = None
        try:
            fd = self._directory_fd()
            try:
                latest = self.read_arm(fd)
            finally:
                os.close(fd)
        except (OSError, ValueError, UnicodeError):
            pass
        if latest and latest["expires_at"] <= time.time():
            if self.arm:
                self.last_result = "expired_waiting_for_" + self.phase
            latest = None
        if latest != self.arm:
            self.previous, self.consecutive = None, 0
            self.phase, self.slow = "slow", None
        self.arm = latest

    def observe(self, values, start_ns=None, end_ns=None):
        if not self.arm and not self.active:
            self.poll()
        if not self.arm and not self.active:
            return
        if type(start_ns) is int and type(end_ns) is int:
            self.gpu_times.append(
                {
                    **fields(values),
                    "submit_start_ns": start_ns,
                    "submit_end_ns": end_ns,
                    "observed_complete_ns": time.monotonic_ns(),
                }
            )
        if self.active or not self.arm:
            return
        arm = self.arm
        ctx, ms = values.get("computed_tokens"), values.get("gpu_elapsed_ms")
        request, number, chat = (
            values.get(key) for key in ("request_id", "round", "chat_id")
        )
        now = time.time()
        eligible = (
            values.get("success")
            and values.get("stream_match")
            and values.get("job_kind") != "prefill"
            and values.get("scheduled_tokens") == 8
            and type(ctx) is int
            and arm["min_context"] <= ctx <= arm["max_context"]
            and type(ms) in (int, float)
            and math.isfinite(ms)
            and isinstance(request, str)
            and type(number) is int
            and now < arm["expires_at"]
            and (arm["chat_id"] is None or chat == arm["chat_id"])
        )
        if self.phase == "slow":
            eligible = eligible and arm["min_round_ms"] <= ms <= 500
        else:
            same_owner = (
                chat == self.slow["chat_id"]
                if _valid_capture_digest(self.slow.get("chat_id"))
                else request == self.slow.get("request_id")
            )
            eligible = eligible and 0 < ms <= arm["recovery_round_ms"] and same_owner
        if not eligible:
            self.previous, self.consecutive = None, 0
            return
        self.consecutive = (
            self.consecutive + 1 if self.previous == (request, number - 1) else 1
        )
        self.previous = (request, number)
        if self.consecutive < 12:
            return

        fd = self._directory_fd()
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            if self.read_arm(fd) != arm:
                return
            if self.phase == "recovery" or not arm["paired"]:
                # Claim and verify the inode before consuming this arm.
                dev, inode = arm["file"]
                claim = f".claimed-{dev}-{inode}"
                os.link(
                    "arm.json",
                    claim,
                    src_dir_fd=fd,
                    dst_dir_fd=fd,
                    follow_symlinks=False,
                )
                try:
                    owned = os.stat(claim, dir_fd=fd, follow_symlinks=False)
                    if (owned.st_dev, owned.st_ino) != (dev, inode):
                        return
                    os.unlink("arm.json", dir_fd=fd)
                finally:
                    os.unlink(claim, dir_fd=fd)
                self.arm = None
            self.active = True
            target_fd = os.dup(fd)
            try:
                threading.Thread(
                    target=self._capture,
                    args=(target_fd, fields(values), self.phase, arm),
                    name="one-shot-native-gpu",
                    daemon=True,
                ).start()
            except BaseException:
                os.close(target_fd)
                self.active = False
                raise
        finally:
            os.close(fd)

    @staticmethod
    def _clock_anchor():
        before = time.monotonic_ns()
        realtime = time.time_ns()
        after = time.monotonic_ns()
        return {
            "monotonic_ns": (before + after) // 2,
            "realtime_ns": realtime,
            "uncertainty_ns": (after - before + 1) // 2,
        }

    @staticmethod
    def trace_clock(origin, launch_begin, started, stopped):
        offset = started["realtime_ns"] - started["monotonic_ns"]
        drift = abs(stopped["realtime_ns"] - stopped["monotonic_ns"] - offset)
        origin_in_start = (
            launch_begin["realtime_ns"] - 1_000_000
            <= origin
            <= started["realtime_ns"] + 1_000_000
        )
        if origin_in_start and drift <= 1_000_000:
            return {
                "status": "realtime_aligned",
                "origin_monotonic_ns": origin - offset,
                "uncertainty_ns": max(
                    started["uncertainty_ns"], stopped["uncertainty_ns"]
                )
                + drift,
            }
        return {"status": "unverified"}

    def _capture(self, directory_fd, trigger, phase, arm):
        report = {
            "schema": "urn:coherence:native-gpu-round-capture:v2",
            "worker_trace_id": self.trace_id,
            "clock_id": self.clock_id,
            "pair_id": arm["pair_id"],
            "capture_phase": phase,
            "paired": arm["paired"],
            "trigger": trigger,
            "trigger_context": trigger["computed_tokens"],
            "trigger_round_ms": trigger["gpu_elapsed_ms"],
            "window_ms": round(self.window_s * 1000),
        }
        try:
            import torch

            launch_begin = self._clock_anchor()
            profiler = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                profile_memory=False,
                with_stack=False,
                with_flops=False,
                with_modules=False,
            )
            profiler.start()
            started = self._clock_anchor()
            try:
                time.sleep(self.window_s)
            finally:
                stopped = self._clock_anchor()
                profiler.stop()
            drained = self._clock_anchor()
            results = profiler.profiler.kineto_results
            origin = results.trace_start_ns()
            report["profile_window"] = {
                "start_monotonic_ns": started["monotonic_ns"],
                "stop_monotonic_ns": stopped["monotonic_ns"],
                "start_call": launch_begin,
                "end_call": drained,
                "start_anchor": started,
                "stop_anchor": stopped,
                "trace_origin_ns": origin,
                "trace_clock": self.trace_clock(origin, launch_begin, started, stopped),
            }
            report.update(self.kernel_times(results))
        except Exception:
            report["status"] = "capture_failed"
        # The writer joins late marker results and retains a short post-capture control.
        self.finished.append(
            (report, directory_fd, arm, trigger, time.monotonic_ns() + 700_000_000)
        )

    def record_completed_rounds(self, batch):
        if self.arm or self.active:
            for row in batch:
                if row["stage"] == "main_thread_round":
                    self.history.append(
                        {
                            k: row[k]
                            for k in (
                                "request_id",
                                "round",
                                "start_ns",
                                "end_ns",
                                "duration_ms",
                            )
                            if k in row
                        }
                    )
                elif row["stage"] == "full_graph_replay":
                    self.replays.append(
                        {
                            k: row[k]
                            for k in (
                                "request_id",
                                "round",
                                "start_ns",
                                "end_ns",
                                "graph_id",
                            )
                            if k in row
                        }
                    )

    def validate_rounds(self, report, arm, trigger):
        window = report.get("profile_window")
        if not window:
            return {"status": "insufficient", "matched_rounds": []}
        start, stop = window["start_monotonic_ns"], window["stop_monotonic_ns"]
        gpu = {(row.get("request_id"), row.get("round")): row for row in self.gpu_times}
        expected = trigger.get("request_id")
        rows = []
        for row in self.history:
            if (
                row["end_ns"] < start - self.round_history_ns
                or row["start_ns"] > stop + self.round_history_ns
            ):
                continue
            timing = gpu.get((row.get("request_id"), row.get("round")), {})
            rows.append(
                {
                    **row,
                    **{
                        key: timing[key]
                        for key in (
                            "gpu_elapsed_ms",
                            "scheduled_tokens",
                            "computed_tokens",
                            "submit_start_ns",
                            "submit_end_ns",
                            "observed_complete_ns",
                        )
                        if key in timing
                    },
                    "inside_profile": start <= row["start_ns"] <= row["end_ns"] <= stop,
                    "verified_gpu_timing": timing.get("success") is True
                    and timing.get("stream_match") is True,
                }
            )
        mixed = any(
            row.get("request_id") != expected
            and row["start_ns"] < stop
            and row["end_ns"] > start
            for row in rows
        )
        inner = [
            row
            for row in rows
            if row["inside_profile"] and row.get("request_id") == expected
        ]
        measured = [
            row
            for row in inner
            if row.get("scheduled_tokens") == 8
            and row["verified_gpu_timing"]
            and "gpu_elapsed_ms" in row
            and arm["min_context"]
            <= row.get("computed_tokens", -1)
            <= arm["max_context"]
        ]
        slow = report["capture_phase"] == "slow"
        state = all(
            arm["min_round_ms"] <= row["gpu_elapsed_ms"] <= 500
            if slow
            else 0 < row["gpu_elapsed_ms"] <= arm["recovery_round_ms"]
            for row in measured
        )
        contiguous = all(b["round"] == a["round"] + 1 for a, b in pairwise(measured))
        if mixed:
            status = "mixed_requests"
        elif len(measured) < 3 or len(measured) != len(inner) or not contiguous:
            status = "insufficient"
        else:
            status = "matched" if state else "state_changed"
        replays = [
            row
            for row in self.replays
            if row["end_ns"] >= start - self.round_history_ns
            and row["start_ns"] <= stop + self.round_history_ns
        ]
        return {
            "status": status,
            "matched_rounds": [row["round"] for row in measured],
            "rounds": rows,
            "full_graph_replays": replays,
        }

    def finish(self, report, fd, arm, trigger):
        try:
            report["round_validation"] = self.validate_rounds(report, arm, trigger)
            name = f"capture-{time.time_ns()}-{self.trace_id}.json"
            temporary = "." + name
            output = os.open(
                temporary,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                0o600,
                dir_fd=fd,
            )
            try:
                with os.fdopen(output, "w") as stream:
                    json.dump(report, stream, separators=(",", ":"))
                os.rename(temporary, name, src_dir_fd=fd, dst_dir_fd=fd)
            finally:
                try:
                    os.unlink(temporary, dir_fd=fd)
                except FileNotFoundError:
                    pass
            self.last_result = report["status"]
            if arm["paired"] and self.phase == "slow":
                self.slow = trigger
                self.phase = "recovery"
        except OSError:
            self.last_result = "write_failed"
        finally:
            os.close(fd)
            self.active = False
            self.previous, self.consecutive = None, 0

    def health(self):
        return {
            "supported": True,
            "paired_supported": True,
            "armed": self.arm is not None,
            "active": self.active,
            "next_phase": self.phase,
            "last_result": self.last_result,
        }

    @staticmethod
    def kernel_times(result):
        # Keep numeric GPU intervals and digest symbols only. Never export a raw
        # Kineto trace or request any CPU annotations, arguments, tensors or stacks.
        symbols, groups, gpu_lanes, host_lanes, rows, activities = (
            {},
            {},
            {},
            {},
            [],
            [],
        )
        begin = result.trace_start_ns()
        for event in result.events():
            device = str(event.device_type()).rsplit(".", 1)[-1]
            kind = str(event.activity_type()).upper().replace(" ", "_")
            kernel = device == "CUDA" and kind in ("KERNEL", "CONCURRENT_KERNEL")
            activity = None
            if device == "CUDA" and kind in (
                "GPU_MEMCPY",
                "MEMCPY",
                "GPU_MEMSET",
                "MEMSET",
            ):
                activity = "copy" if "MEMCPY" in kind else "memset"
            elif device == "CPU" and kind in (
                "CUDA_RUNTIME",
                "HIP_RUNTIME",
                "CUDA_DRIVER",
            ):
                activity = _native_host_activity(event.name())
            if not kernel and activity is None:
                continue
            if len(rows) + len(activities) >= 65_536:
                return {"status": "event_limit_exceeded"}
            group = event.linked_correlation_id() or event.correlation_id()
            launch = groups.setdefault(group, len(groups)) if group else None
            lane = event.device_resource_id()
            lanes = gpu_lanes if device == "CUDA" else host_lanes
            lane_index = lanes.setdefault(lane, len(lanes))
            start = event.start_ns()
            duration = event.end_ns() - start
            if activity:
                activities.append(
                    [start - begin, duration, activity, lane_index, launch]
                )
                continue
            symbol = event.name()
            if symbol not in symbols:
                if len(symbols) >= 512:
                    return {"status": "symbol_limit_exceeded"}
                symbols[symbol] = len(symbols)
            rows.append([start - begin, duration, symbols[symbol], lane_index, launch])
        families = (
            "gemm",
            "recurrent",
            "gdn",
            "conv",
            "splitkv",
            "attn",
            "attention",
            "rerank",
            "topk",
            "norm",
            "quant",
            "embed",
            "sample",
            "copy",
        )
        return {
            "status": "complete" if rows else "no_native_kernels",
            "symbol_family": [
                next((kind for kind in families if kind in symbol.lower()), "other")
                for symbol in symbols
            ],
            "symbol_sha256": [
                hashlib.sha256(name.encode()).hexdigest() for name in symbols
            ],
            "interval_fields": [
                "relative_start_ns",
                "duration_ns",
                "symbol",
                "lane",
                "launch",
            ],
            "intervals": rows,
            "activity_fields": [
                "relative_start_ns",
                "duration_ns",
                "kind",
                "lane",
                "launch",
            ],
            "activity_coverage": sorted({row[2] for row in activities}),
            "activity_intervals": activities,
        }


def _native_host_activity(name):
    allowed = {
        "GraphLaunch": "host_graph_launch",
        "LaunchKernel": "host_kernel_launch",
        "ModuleLaunchKernel": "host_kernel_launch",
        "ExtModuleLaunchKernel": "host_kernel_launch",
        "StreamWaitEvent": "host_dependency",
        "DeviceSynchronize": "host_wait",
        "StreamSynchronize": "host_wait",
        "EventSynchronize": "host_wait",
    }
    for prefix in ("hip", "cuda", "cu"):
        if name.startswith(prefix):
            return allowed.get(name[len(prefix) :].split("_", 1)[0])
    return None


def install_graph_capture_hook(manager):
    if getattr(manager, "_qwen_native_graph_timing", False):
        return
    replay = manager.run_fullgraph

    @functools.wraps(replay)
    def run(self, desc):
        recorder = _recorder
        context = _round
        if (
            not recorder
            or not (recorder.native_capture.arm or recorder.native_capture.active)
            or not context.get("request_id")
        ):
            return replay(self, desc)
        start = time.monotonic_ns()
        try:
            return replay(self, desc)
        finally:
            try:
                graph = self.graphs.get(desc)
                if graph is not None:
                    identity = hashlib.sha256(
                        f"{recorder.trace_id}:{id(graph)}".encode()
                    ).hexdigest()
                    recorder.emit(
                        "full_graph_replay",
                        start,
                        time.monotonic_ns(),
                        {**context, "graph_id": identity},
                    )
            except Exception:
                recorder.round_sample_errors += 1

    manager.run_fullgraph = run
    manager._qwen_native_graph_timing = True


class Recorder:
    def __init__(
        self,
        status_path,
        *,
        capacity=MAX_PENDING,
        max_bytes=MAX_BYTES,
        start=True,
        gc_events=True,
    ):
        self.path = Path(str(status_path) + "-cache-jobs.jsonl")
        self.health_path = Path(str(status_path) + "-cache-jobs-health.json")
        self.capacity, self.max_bytes = capacity, max_bytes
        self.trace_id = uuid.uuid4().hex
        self.pid = os.getpid()
        self.started_ns = time.monotonic_ns()
        try:
            self.clock_id = hashlib.sha256(
                Path("/proc/sys/kernel/random/boot_id").read_bytes()
            ).hexdigest()
        except OSError:
            self.clock_id = None
        self.native_capture = NativeRoundCapture(status_path, self.trace_id, self.clock_id)
        try:
            from qwen_radiance_kfd_trace import RuntimeKfdCapture
        except ImportError:
            from qwen_r9700_lab.radiance_kfd_trace import RuntimeKfdCapture
        self.runtime_kfd_capture = RuntimeKfdCapture(status_path, self.trace_id)
        self.epoch_offset_ns = time.time_ns() - time.monotonic_ns()
        self.pending = deque()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.sequence = self.written = self.dropped = self.write_errors = 0
        self.context_drops = 0
        self.gpu_hooks = False
        self.worker_first_work_hooks = False
        self.native_graph_hook = False
        self.round_hook_attempt_ns = None
        self.round_sampler = None
        self.kfd_capture = None
        self.kfd_attempted = False
        self.main_thread_samples = self.round_sample_errors = 0
        self.memory_pressure = MemoryPressureSamples()
        self.source_hashes = {
            "recorder": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        }
        self.last_batch_ms = self.max_batch_ms = 0.0
        self.last_health = 0.0
        self.thread = None
        self.gc_starts = {}
        self.gc_callback = self._gc_callback
        if gc_events:
            gc.callbacks.append(self.gc_callback)
        if start:
            self.thread = threading.Thread(
                target=self._writer, name="cache-timing-writer", daemon=True
            )
            self.thread.start()

    def emit(self, stage, start_ns, end_ns, values=None, *, cpu_ns=None, faults=None):
        # A GC callback can interrupt a producer. Never wait on/reenter its lock.
        if not self.lock.acquire(blocking=False):
            self.dropped += 1
            return
        try:
            self.sequence += 1
            if len(self.pending) >= self.capacity:
                self.dropped += 1
                return
            active = _round
            event = {
                "schema": SCHEMA,
                "trace_id": self.trace_id,
                "pid": self.pid,
                "clock_id": self.clock_id,
                "sequence": self.sequence,
                "thread_id": threading.get_native_id(),
                "stage": stage,
                "start_ns": start_ns,
                "end_ns": end_ns,
                "observed_at_ms": (end_ns + self.epoch_offset_ns) // 1_000_000,
                "duration_ms": round(max(0, end_ns - start_ns) / 1e6, 6),
                "active": fields(active),
                **fields(values or {}),
            }
            if cpu_ns is not None:
                event["thread_cpu_ms"] = round(max(0, cpu_ns) / 1e6, 6)
            if faults is not None:
                event["minor_faults"], event["major_faults"] = faults
            self.pending.append(event)
        finally:
            self.lock.release()

    def _gc_callback(self, phase, info):
        try:
            key = (threading.get_native_id(), info["generation"])
            if phase == "start":
                self.gc_starts[key] = (time.monotonic_ns(), dict(_round))
            else:
                started = self.gc_starts.pop(key, None)
                if started is not None:
                    ns, context = started
                    self.emit(
                        "python_gc",
                        ns,
                        time.monotonic_ns(),
                        {
                            **context,
                            "gc_generation": info["generation"],
                            "collected": info["collected"],
                            "uncollectable": info["uncollectable"],
                        },
                    )
        except Exception:
            self.dropped += 1

    def flush(self):
        # All JSON formatting and file I/O happen on the writer, not producers.
        if self.round_sampler is not None:
            try:
                self.round_sampler.collect()
            except Exception:
                self.round_sample_errors += 1
        with self.lock:
            batch = [self.pending.popleft() for _ in range(min(128, len(self.pending)))]
        self.native_capture.record_completed_rounds(batch)
        try:
            self.native_capture.poll()
        except Exception:
            self.round_sample_errors += 1
        try:
            self.runtime_kfd_capture.poll()
        except Exception:
            self.round_sample_errors += 1
        started = time.monotonic_ns()
        if batch:
            try:
                payload = b"".join(
                    json.dumps(row, separators=(",", ":")).encode() + b"\n"
                    for row in batch
                )
                if (
                    self.path.exists()
                    and self.path.lstat().st_size + len(payload) > self.max_bytes
                ):
                    self.path.replace(str(self.path) + ".1")
                fd = os.open(
                    self.path,
                    os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
                    0o600,
                )
                try:
                    view = memoryview(payload)
                    while view:
                        count = os.write(fd, view)
                        if count <= 0:
                            raise OSError("short diagnostic write")
                        view = view[count:]
                finally:
                    os.close(fd)
                self.written += len(batch)
            except Exception:
                self.write_errors += 1
                self.dropped += len(batch)
            self.last_batch_ms = (time.monotonic_ns() - started) / 1e6
            self.max_batch_ms = max(self.max_batch_ms, self.last_batch_ms)
            if (
                self.last_batch_ms >= 1
                and not self.stop.is_set()
                and any(row["stage"] != "recorder_batch" for row in batch)
            ):
                self.emit("recorder_batch", started, time.monotonic_ns())
        if time.monotonic() - self.last_health >= 1 or self.stop.is_set():
            self.last_health = time.monotonic()
            self._health()

    def _health(self):
        health = {
            "schema": SCHEMA,
            "trace_id": self.trace_id,
            "pid": self.pid,
            "clock_id": self.clock_id,
            "started_ns": self.started_ns,
            "updated_at_ms": time.time_ns() // 1_000_000,
            "written": self.written,
            "dropped": self.dropped,
            "write_errors": self.write_errors,
            "context_drops": self.context_drops,
            "gpu_hooks": self.gpu_hooks,
            "worker_first_work_hooks": self.worker_first_work_hooks,
            "prefix_lineage_hooks": getattr(self, "prefix_lineage_hooks", None),
            "generation_round_telemetry": generation_timings_enabled(),
            "main_thread_samples": self.main_thread_samples,
            "round_sample_errors": self.round_sample_errors,
            "memory_pressure": {
                "enabled": self.worker_first_work_hooks,
                **self.memory_pressure.health(),
            },
            "gpu_rounds": self.round_sampler.health()
            if self.round_sampler is not None
            else None,
            "native_gpu_capture": self.native_capture.health(),
            "native_graph_hook": self.native_graph_hook,
            "runtime_kfd_capture": self.runtime_kfd_capture.health(),
            "kfd_capture": self.kfd_capture.health()
            if self.kfd_capture is not None
            else None,
            "source_sha256": self.source_hashes,
            "pending": len(self.pending),
            "capacity": self.capacity,
            "max_file_bytes": self.max_bytes,
            "retained_files": 2,
            "writer_last_batch_ms": self.last_batch_ms,
            "writer_max_batch_ms": self.max_batch_ms,
        }
        temporary = str(self.health_path) + f".{self.pid}.tmp"
        try:
            fd = os.open(
                temporary, os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_NOFOLLOW, 0o600
            )
            with os.fdopen(fd, "w") as stream:
                json.dump(health, stream)
            os.replace(temporary, self.health_path)
        except Exception:
            self.write_errors += 1

    def _writer(self):
        while not self.stop.wait(0.1):
            try:
                self.memory_pressure.sample(self, time.monotonic_ns())
            except Exception:
                self.memory_pressure.status = "failed"
                self.memory_pressure.read_errors += 1
            self.flush()
        # Bounded best-effort shutdown; cache durability never depends on this.
        while self.pending:
            self.flush()
        self._health()

    def close(self):
        if self.kfd_capture is not None:
            self.kfd_capture.close()
        if self.gc_callback in gc.callbacks:
            gc.callbacks.remove(self.gc_callback)
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=1)
        if self.thread is None or not self.thread.is_alive():
            self.runtime_kfd_capture.close()


def configure(status_path=DEFAULT_STATUS):
    global _recorder
    if (_recorder is None or _recorder.pid != os.getpid()) and os.environ.get(
        "QWEN_CACHE_JOB_TELEMETRY", "1"
    ) != "0":
        _recorder = Recorder(status_path)
        atexit.register(_recorder.close)
    return _recorder


def trace_id():
    return _recorder.trace_id if _recorder is not None else None


def begin_round(context):
    global _round
    _round = fields(context)
    emit("round_start", **_round)


def generation_timings_enabled():
    return (
        _recorder is not None
        and os.environ.get("QWEN_GENERATION_ROUND_TELEMETRY", "1") != "0"
    )


def record_execution_path(runner, output, graph_mode):
    """Emit one worker-owned dispatch observation per change and every 128 rounds."""
    if not generation_timings_enabled():
        return
    try:
        metadata = output.qwen_fair
        context = metadata.get("cache_timing_context") or {}
        request = context.get("request_id")
        number = context.get("round")
        if not request or type(number) is not int or len(output.num_scheduled_tokens) != 1:
            return
        raw_mode = getattr(graph_mode, "name", None)
        mode = {"FULL": "full", "PIECEWISE": "piecewise", "NONE": "eager"}.get(
            raw_mode, "unavailable"
        )
        mapping = metadata.get("scheduler_mamba") or {"scheduler_mamba_status": "unavailable"}
        align = getattr(getattr(runner, "model_state", None), "_align_mode", None)
        worker_status = {True: "device_only", False: "not_applicable"}.get(align, "unavailable")
        # Keep one observation per runner. A dropped transition can be recovered
        # from the bounded periodic refresh even after file rotation.
        key = (request, mode, mapping, worker_status)
        if getattr(runner, "_qwen_last_execution_path", None) == key and number % 128:
            return
        runner._qwen_last_execution_path = key
        emit(
            "round_execution_path", **context,
            scheduled_tokens=output.total_num_scheduled_tokens,
            graph_mode=mode, worker_mamba_status=worker_status, **mapping,
        )
    except Exception:
        _recorder.round_sample_errors += 1


def _thread_snapshot():
    usage = resource.getrusage(resource.RUSAGE_THREAD)
    return (
        time.thread_time_ns(),
        usage.ru_utime,
        usage.ru_stime,
        usage.ru_minflt,
        usage.ru_majflt,
        usage.ru_nvcsw,
        usage.ru_nivcsw,
    )


def _thread_delta(before, after):
    changes = tuple(b - a for a, b in zip(before, after, strict=True))
    if any(v < 0 for v in changes):
        raise ValueError("thread counters moved backwards")
    cpu_ns, user, system, minor, major, voluntary, involuntary = changes
    return (
        cpu_ns,
        (minor, major),
        {
            "thread_user_ms": user * 1000,
            "thread_system_ms": system * 1000,
            "voluntary_switches": voluntary,
            "involuntary_switches": involuntary,
        },
    )


def _consecutive(previous, current):
    return (
        all(
            previous.get(k) == current.get(k) and k in current
            for k in ("request_id", "chat_id", "generation")
        )
        and type(previous.get("round")) is int
        and current.get("round") == previous["round"] + 1
    )


def _consecutive_prefill(previous, current):
    """Only adjacent completed prompt ranges of this exact request may join."""
    return (
        all(
            previous.get(k) == current.get(k) and k in current
            for k in ("request_id", "chat_id", "generation", "input_tokens")
        )
        and previous.get("job_kind") == current.get("job_kind") == "prefill"
        and type(previous.get("computed_tokens")) is int
        and type(previous.get("scheduled_tokens")) is int
        and previous["scheduled_tokens"] > 0
        and current.get("computed_tokens")
        == previous["computed_tokens"] + previous["scheduled_tokens"]
    )


def complete_round(context, end_ns, *, contiguous):
    """RUSAGE_THREAD deltas over the same completed-step interval as Pi.

    This includes scheduler and host work outside the worker's forward call.
    It excludes handover/idle periods and other requests, rather than sampling
    only execute_model and missing a stall after the worker returned.
    """
    global _completion_baseline
    if not generation_timings_enabled():
        _completion_baseline = None
        return
    try:
        current = (
            fields(context),
            end_ns,
            threading.get_native_id(),
            _thread_snapshot(),
        )
        previous, _completion_baseline = _completion_baseline, current
        if (
            contiguous
            and previous is not None
            and previous[2] == current[2]
            and _consecutive(previous[0], current[0])
            and end_ns >= previous[1]
        ):
            cpu_ns, faults, values = _thread_delta(previous[3], current[3])
            values["off_cpu_ms"] = max(0, end_ns - previous[1] - cpu_ns) / 1e6
            _recorder.emit(
                "main_thread_round",
                previous[1],
                end_ns,
                {**current[0], **values},
                cpu_ns=cpu_ns,
                faults=faults,
            )
            _recorder.main_thread_samples += 1
    except Exception:
        _completion_baseline = None
        _recorder.round_sample_errors += 1


class GpuRoundTimings:
    """Two HIP events per round; only the writer queries completed events.

    The writer retains the last completed pair until the next round is read,
    so measuring an inter-round gap cannot read a recycled marker. Deques have
    one producer and one consumer in the pinned CPython/TP1 runtime; no serving
    thread waits for the collector or holds a lock across driver calls.
    """

    def __init__(self, cuda, recorder, *, capacity=MAX_GPU_ROUNDS):
        self.cuda, self.recorder = cuda, recorder
        self.free = deque(
            (cuda.Event(enable_timing=True), cuda.Event(enable_timing=True))
            for _ in range(capacity)
        )
        self.pending = deque()
        self.previous = None
        self.quarantined = []
        self.capacity = capacity
        self.completed = self.dropped = self.errors = 0

    def begin(self, context):
        try:
            pair = self.free.pop()
        except IndexError:
            self.dropped += 1
            return None
        try:
            stream = self.cuda.current_stream()
            item = {
                "pair": pair,
                "context": fields(context),
                "stream": stream,
                "stream_id": stream.cuda_stream,
                "start_ns": time.monotonic_ns(),
                "origin_thread_id": threading.get_native_id(),
                "before": _thread_snapshot(),
            }
            pair[0].record(stream)
            return item
        except Exception:
            self.errors += 1
            self.quarantined.append(pair)
        return None

    def end(self, item, *, success, reason):
        if item is None:
            return
        try:
            if threading.get_native_id() != item["origin_thread_id"]:
                raise ValueError("runner moved between threads")
            # An unexpected stream change is not repaired by inserting a wait.
            # Record on the original stream, but decline to report a round time.
            item["stream_match"] = (
                self.cuda.current_stream().cuda_stream == item["stream_id"]
            )
            item["pair"][1].record(item["stream"])
            item.update(
                end_ns=time.monotonic_ns(),
                after=_thread_snapshot(),
                success=success,
                reason=reason,
            )
            self.pending.append(item)
        except Exception:
            self.errors += 1
            self.quarantined.append(item["pair"])

    def collect(self):
        started = time.monotonic_ns()
        # Keep all event query/elapsed_time calls away from the serving thread.
        for _ in range(self.capacity):
            if not self.pending:
                break
            item = self.pending[0]
            try:
                if not item["pair"][1].query():
                    break
                values = {
                    **item["context"],
                    "origin_thread_id": item["origin_thread_id"],
                    "success": item["success"],
                    "reason": item["reason"],
                    "stream_match": item["stream_match"],
                }
                if item["stream_match"]:
                    values["gpu_elapsed_ms"] = item["pair"][0].elapsed_time(
                        item["pair"][1]
                    )
                    previous = self.previous
                    prefill = item["context"].get("job_kind") == "prefill"
                    if (
                        previous is not None
                        and previous["success"]
                        and item["success"]
                        and previous["stream_match"]
                        and previous["stream_id"] == item["stream_id"]
                        and (
                            _consecutive_prefill(previous["context"], item["context"])
                            if prefill
                            else (
                                previous["context"].get("job_kind") != "prefill"
                                and _consecutive(previous["context"], item["context"])
                            )
                        )
                    ):
                        gap = (
                            "gpu_inter_prefill_gap_ms"
                            if prefill
                            else "gpu_inter_round_gap_ms"
                        )
                        values[gap] = previous["pair"][1].elapsed_time(item["pair"][0])
                cpu_ns, faults, resources = _thread_delta(item["before"], item["after"])
                self.recorder.emit(
                    "gpu_prefill"
                    if item["context"].get("job_kind") == "prefill"
                    else "gpu_round",
                    item["start_ns"],
                    item["end_ns"],
                    {**values, **resources},
                    cpu_ns=cpu_ns,
                    faults=faults,
                )
                if capture := getattr(self.recorder, "native_capture", None):
                    try:
                        capture.observe(values, item["start_ns"], item["end_ns"])
                    except (OSError, ValueError, RuntimeError):
                        self.recorder.round_sample_errors += 1
                if capture := getattr(self.recorder, "runtime_kfd_capture", None):
                    try:
                        capture.observe(values, item["start_ns"], item["end_ns"])
                    except (OSError, ValueError, RuntimeError):
                        self.recorder.round_sample_errors += 1
                self.completed += 1
            except Exception:
                # Completion is uncertain: quarantine rather than reuse/wait.
                self.errors += 1
                self.quarantined.append(item["pair"])
                item = None
            self.pending.popleft()
            if self.previous is not None:
                self.free.append(self.previous["pair"])
            self.previous = item
        end = time.monotonic_ns()
        if end - started >= 1_000_000:
            self.recorder.emit("gpu_observer_poll", started, end)

    def health(self):
        return {
            "capacity": self.capacity,
            "pending": len(self.pending),
            "free": len(self.free),
            "completed": self.completed,
            "dropped": self.dropped,
            "errors": self.errors,
            "quarantined": len(self.quarantined),
        }


def install_round_hooks(owner, cuda):
    if not generation_timings_enabled() or getattr(
        owner, "_qwen_cache_round_hooks", False
    ):
        return
    execute, sample = owner.execute_model, owner.sample_tokens
    sampler = _recorder.round_sampler = GpuRoundTimings(cuda, _recorder)

    @functools.wraps(execute)
    def execute_wrapped(self, *args, **kwargs):
        item = None
        first_work = {}
        try:
            output = args[0] if args else kwargs.get("scheduler_output")
            fair = getattr(output, "qwen_fair", None) or {}
            context = fair.get("cache_timing_context", {})
            count = getattr(output, "total_num_scheduled_tokens", 0)
            dummy = kwargs.get("dummy_run", args[2] if len(args) > 2 else False)
            # Keep host spans for every prefill chunk and the first generation
            # step. Prefill GPU markers use the same bounded asynchronous pool
            # as decode; event queries remain off the serving thread.
            if (
                not dummy
                and not fair.get("barrier")
                and context.get("request_id")
                and context.get("round", 1) <= 1
                and count > 0
                and len(getattr(output, "num_scheduled_tokens", {})) == 1
            ):
                first_work = {**context, "scheduled_tokens": count}
            if (
                generation_timings_enabled()
                and not dummy
                and not fair.get("barrier")
                and context.get("request_id")
                and count > 0
                and (count <= 16 or first_work)
                and len(getattr(output, "num_scheduled_tokens", {})) == 1
            ):
                if count <= 16 and not _recorder.kfd_attempted:
                    _recorder.kfd_attempted = True
                    if os.environ.get("QWEN_KFD_CAPTURE_PATH"):
                        try:
                            from qwen_radiance_kfd_trace import start_if_approved
                        except ImportError:
                            from qwen_r9700_lab.radiance_kfd_trace import (
                                start_if_approved,
                            )
                        _recorder.kfd_capture = start_if_approved(_recorder.trace_id)
                gpu_context = {**context, "scheduled_tokens": count}
                computed = context.get("computed_tokens")
                total = context.get("input_tokens")
                if (
                    type(computed) is int and type(total) is int and computed < total
                ) or count > 16:
                    gpu_context["job_kind"] = "prefill"
                item = sampler.begin(gpu_context)
        except Exception:
            sampler.recorder.round_sample_errors += 1
        self._qwen_cache_round_item = item
        self._qwen_first_work_context = first_work
        try:
            with (
                span("worker_execute", resources=True, **first_work)
                if first_work
                else _NO_SPAN
            ):
                result = execute(self, *args, **kwargs)
        except BaseException:
            sampler.end(item, success=False, reason="execute_failed")
            self._qwen_cache_round_item = None
            self._qwen_first_work_context = {}
            raise
        if getattr(self, "execute_model_state", None) is None:
            sampler.end(item, success=True, reason="execute_return")
            self._qwen_cache_round_item = None
            self._qwen_first_work_context = {}
        _tag_first_work_output(result, first_work)
        return result

    @functools.wraps(sample)
    def sample_wrapped(self, *args, **kwargs):
        success = False
        try:
            context = getattr(self, "_qwen_first_work_context", {})
            with (
                span("worker_sample", resources=True, **context)
                if context
                else _NO_SPAN
            ):
                result = sample(self, *args, **kwargs)
            _tag_first_work_output(result, context)
            success = True
            return result
        finally:
            item = getattr(self, "_qwen_cache_round_item", None)
            self._qwen_cache_round_item = None
            self._qwen_first_work_context = {}
            sampler.end(
                item,
                success=success,
                reason="sample_return" if success else "sample_failed",
            )

    owner.execute_model, owner.sample_tokens = execute_wrapped, sample_wrapped
    owner._qwen_cache_round_hooks = True
    _recorder.worker_first_work_hooks = True


def _tag_first_work_output(result, context):
    # The context belongs to this actual asynchronous result, never to a global
    # "current chat". Class-level wrapping avoids a bound-method reference cycle
    # that could otherwise keep its GPU tensors alive after output collection.
    if context and getattr(type(result), "_qwen_first_work_output_hooks", False):
        try:
            result._qwen_first_work_context = fields(context)
        except Exception:
            _recorder.round_sample_errors += 1


def install_async_output_hooks(owner):
    """Observe the existing completion wait without adding GPU operations."""
    if getattr(owner, "_qwen_first_work_output_hooks", False):
        return
    original = owner.get_output

    @functools.wraps(original)
    def get_output(self, *args, **kwargs):
        context = getattr(self, "_qwen_first_work_context", None)
        with (
            span("worker_get_output", resources=True, **context)
            if context
            else _NO_SPAN
        ):
            return original(self, *args, **kwargs)

    owner.get_output = get_output
    owner._qwen_first_work_output_hooks = True


def emit(stage, **values):
    if _recorder is not None:
        try:
            now = time.monotonic_ns()
            _recorder.emit(stage, now, now, values)
        except Exception:
            _recorder.dropped += 1


def emit_at(stage, start_ns, end_ns, **values):
    """Persist a boundary/span without I/O, waits or exception propagation."""
    if _recorder is not None:
        try:
            _recorder.emit(stage, start_ns, end_ns, values)
        except Exception:
            _recorder.dropped += 1


class CacheLoadProgress:
    """Bounded per-request progress; never read cache contents or do file I/O.

    stage_ms is accumulated worker time; stage_wall_ms is each stage's time
    union. Different stages can overlap, so neither is an additive breakdown
    of elapsed_ms. Only verified blocks copied into their destination count.
    """

    def __init__(self, context, *, total_blocks, total_bytes, workers):
        self.identity = {name: context[name] for name in ("request_id", "chat_id", "generation", "job_id")}
        self.total_blocks, self.total_bytes, self.workers = total_blocks, total_bytes, workers
        self.started_ns = time.monotonic_ns()
        self.finished_ns = None
        self.completed_blocks = self.completed_bytes = 0
        self.status = "loading"
        self.lock = threading.Lock()
        self.work_ns = dict.fromkeys(_CACHE_LOAD_STAGES, 0)
        self.active = dict.fromkeys(_CACHE_LOAD_STAGES, 0)
        self.completed_intervals = {stage: [] for stage in _CACHE_LOAD_STAGES}
        self.active_starts = {stage: {} for stage in _CACHE_LOAD_STAGES}
        self.started_counts = dict.fromkeys(_CACHE_LOAD_STAGES, 0)
        # Each stage occurs at most once per restored block. Starts with the
        # same measured timestamp require a multiset, not a set. These limits
        # bound retained intervals and active starts even if a hook is misused.
        self.stage_span_limit = max(0, total_blocks)
        self.stage_active_limit = max(1, workers)
        self.cached = None
        self.sampled_ns = 0

    def stage_started(self, stage, now):
        if stage not in self.active:
            return
        with self.lock:
            if self.started_counts[stage] >= self.stage_span_limit or self.active[stage] >= self.stage_active_limit:
                raise ValueError("cache load stage exceeds its block or worker bound")
            starts = self.active_starts[stage]
            starts[now] = starts.get(now, 0) + 1
            self.started_counts[stage] += 1
            self.active[stage] += 1

    @staticmethod
    def _add_interval(intervals, start, end):
        """Keep exact sorted, disjoint intervals, independent of callback order."""
        if end <= start:
            return
        first = 0
        while first < len(intervals) and intervals[first][1] < start:
            first += 1
        last = first
        while last < len(intervals) and intervals[last][0] <= end:
            start = min(start, intervals[last][0])
            end = max(end, intervals[last][1])
            last += 1
        intervals[first:last] = [(start, end)]

    def stage_finished(self, stage, start, end):
        if stage not in self.active:
            return
        with self.lock:
            starts = self.active_starts[stage]
            remaining = starts.get(start, 0)
            if not remaining:
                raise ValueError("cache load stage completion has no matching start")
            if remaining == 1:
                del starts[start]
            else:
                starts[start] = remaining - 1
            self.work_ns[stage] += max(0, end - start)
            self.active[stage] -= 1
            self._add_interval(self.completed_intervals[stage], start, end)

    def _stage_wall_ns(self, stage, end):
        # Called only under self.lock, at the existing 100ms snapshot rate.
        # In-progress workers extend to the snapshot boundary; completed spans
        # always use their actual timestamps, even if delivered out of order.
        intervals = list(self.completed_intervals[stage])
        for start in self.active_starts[stage]:
            self._add_interval(intervals, start, end)
        return sum(finish - start for start, finish in intervals)

    def block_completed(self, size):
        with self.lock:
            self.completed_blocks += 1
            self.completed_bytes += size

    def finish(self, success):
        with self.lock:
            self.finished_ns = time.monotonic_ns()
            complete = success and self.completed_blocks == self.total_blocks and self.completed_bytes == self.total_bytes
            self.status = "complete" if complete else "failed"
            self.cached = None

    def snapshot(self):
        with self.lock:
            now = time.monotonic_ns()
            if self.cached is not None and (self.finished_ns is not None or now - self.sampled_ns < _CACHE_LOAD_INTERVAL_NS):
                return self.cached
            end = now if self.finished_ns is None else self.finished_ns
            self.cached = {
                **self.identity,
                "updated_at_ms": int(time.time() * 1000),
                "total_blocks": self.total_blocks,
                "completed_blocks": self.completed_blocks,
                "total_bytes": self.total_bytes,
                "completed_bytes": self.completed_bytes,
                "workers": self.workers,
                "stage_ms": {key: round(value / 1e6, 3) for key, value in self.work_ns.items()},
                "stage_wall_ms": {
                    key: round(self._stage_wall_ns(key, end) / 1e6, 3)
                    for key in _CACHE_LOAD_STAGES
                },
                "active_stages": dict(self.active),
                "elapsed_ms": round(max(0, end - self.started_ns) / 1e6, 3),
                "status": self.status,
            }
            self.sampled_ns = now
            return self.cached


def capture_context():
    """Carry the submitting job identity and progress into parallel workers."""
    return (dict(getattr(_local, "context", {})), getattr(_local, "cache_load", None))


def run_with_context(operation, captured):
    prior = capture_context()
    _local.context, _local.cache_load = captured
    try:
        return operation()
    finally:
        _local.context, _local.cache_load = prior


@contextlib.contextmanager
def cache_load(*, total_blocks, total_bytes, workers):
    progress = None
    context = getattr(_local, "context", {})
    try:
        if all(name in context for name in ("request_id", "chat_id", "generation", "job_id")):
            progress = CacheLoadProgress(context, total_blocks=total_blocks, total_bytes=total_bytes, workers=workers)
            with _cache_loads_lock:
                if len(_cache_loads) >= _MAX_CACHE_LOADS:
                    expired = next((key for key, value in _cache_loads.items() if value.finished_ns is not None), None)
                    if expired is not None:
                        _cache_loads.pop(expired)
                if len(_cache_loads) < _MAX_CACHE_LOADS or context["request_id"] in _cache_loads:
                    _cache_loads[context["request_id"]] = progress
    except Exception:
        progress = None
    prior = getattr(_local, "cache_load", None)
    _local.cache_load = progress
    success = False
    try:
        yield progress
        success = True
    finally:
        _local.cache_load = prior
        if progress is not None:
            progress.finish(success)


def cache_load_progress(request_id):
    try:
        with _cache_loads_lock:
            progress = _cache_loads.get(request_id)
        return progress.snapshot() if progress is not None else None
    except Exception:
        return None


class Span:
    def __init__(self, stage, values, minimum_ms=0, resources=False):
        self.recorder, self.stage = _recorder, stage
        self.values = {**getattr(_local, "context", {}), **values}
        self.minimum_ms, self.resources = minimum_ms, resources
        self.progress = getattr(_local, "cache_load", None)

    def __enter__(self):
        try:
            self.start = time.monotonic_ns()
            self.cpu = time.thread_time_ns()
            self.faults = (
                resource.getrusage(resource.RUSAGE_THREAD) if self.resources else None
            )
            if self.progress is not None:
                self.progress.stage_started(self.stage, self.start)
        except Exception:
            if self.recorder is not None:
                self.recorder.dropped += 1
            self.start = None
        return self

    def __exit__(self, kind, _error, _tb):
        if self.start is None:
            return False
        try:
            end = time.monotonic_ns()
            if self.progress is not None:
                self.progress.stage_finished(self.stage, self.start, end)
            if self.recorder is not None and (end - self.start) / 1e6 >= self.minimum_ms:
                faults = None
                if self.faults is not None:
                    after = resource.getrusage(resource.RUSAGE_THREAD)
                    faults = (
                        after.ru_minflt - self.faults.ru_minflt,
                        after.ru_majflt - self.faults.ru_majflt,
                    )
                self.recorder.emit(
                    self.stage,
                    self.start,
                    end,
                    {**self.values, "success": kind is None},
                    cpu_ns=time.thread_time_ns() - self.cpu,
                    faults=faults,
                )
        except Exception:
            if self.recorder is not None:
                self.recorder.dropped += 1
        return False


_NO_SPAN = contextlib.nullcontext()


def span(stage, *, minimum_ms=0, resources=False, **values):
    return (
        Span(stage, values, minimum_ms, resources)
        if _recorder is not None or getattr(_local, "cache_load", None) is not None
        else _NO_SPAN
    )


@contextlib.contextmanager
def _timed_lock(mutex, stage):
    with span(stage, minimum_ms=0.05):
        mutex.acquire()
    try:
        yield
    finally:
        mutex.release()


def lock(mutex, stage="tier_lock"):
    return _timed_lock(mutex, stage) if _recorder is not None else mutex


def measured(stage, *, minimum_ms=0, **values):
    def decorate(operation):
        @functools.wraps(operation)
        def wrapped(*args, **kwargs):
            with span(stage, minimum_ms=minimum_ms, **values):
                return operation(*args, **kwargs)

        return wrapped

    return decorate


def request_context(req_id, chat, job_id, *, is_store, size, block_count):
    request_id = hashlib.sha256(str(req_id).encode()).hexdigest()
    origin = _round if _round.get("request_id") == request_id else {}
    return {
        **origin,
        "request_id": request_id,
        "chat_id": chat["id"],
        "generation": chat["generation"],
        "job_id": int(job_id),
        "job_kind": "filesystem",
        "direction": "store" if is_store else "load",
        "bytes": size,
        "block_count": block_count,
    }


def task(operation, context, queued_ns):
    """Capture the submitter context; do not attribute a parked chat to the active one."""
    prior = getattr(_local, "context", {})
    _local.context = context
    try:
        now = time.monotonic_ns()
        if _recorder is not None:
            try:
                _recorder.emit("cpu_queue", queued_ns, now, context)
            except Exception:
                _recorder.dropped += 1
        with span("cpu_job", resources=True):
            return operation()
    finally:
        _local.context = prior


def install_transfer_hooks(handler):
    """Wrap the pinned handler without adding HIP operations or consuming results.

    get_finished() already queries readiness and reads start/end elapsed time.
    The observed lifetime also includes queue/dependency waits and polling delay;
    it must not be reported as the duration of DMA alone.
    """
    if getattr(handler, "_qwen_cache_timing_hooks", False):
        return
    submit, finished, wait = handler.transfer_async, handler.get_finished, handler.wait

    @functools.wraps(submit)
    def traced_submit(self, job_id, src_spec, dst_spec):
        if _recorder is None:
            return submit(self, job_id, src_spec, dst_spec)
        context = {
            **_gpu_origins.pop(job_id, _round),
            "job_kind": "gpu",
            "job_id": int(job_id),
            "direction": "store" if self.gpu_to_cpu else "load",
        }
        try:
            spec = src_spec if self.gpu_to_cpu else dst_spec
            indices, sizes = spec.block_indices, spec.group_sizes
            context["logical_ranges"] = [
                [int(first), int(count)]
                for first, count in zip(indices[:16], sizes[:16], strict=True)
            ]
            context["indices_truncated"] = len(indices) > 16
            context["block_count"] = sum(int(count) for count in sizes)
        except Exception:
            _recorder.context_drops += 1
        started = time.monotonic_ns()
        with span("gpu_submit", resources=True, **context) as measurement:
            result = submit(self, job_id, src_spec, dst_spec)
            if result:
                try:
                    transfer = self._transfers[-1]
                    context["bytes"] = int(transfer.num_bytes)
                    measurement.values.update(context)
                    jobs = getattr(self, "_qwen_cache_timing_jobs", None)
                    if jobs is None:
                        jobs = self._qwen_cache_timing_jobs = {}
                    if len(jobs) >= MAX_JOBS:
                        jobs.pop(next(iter(jobs)))
                        _recorder.context_drops += 1
                    jobs[job_id] = (started, context)
                except Exception:
                    _recorder.context_drops += 1
            return result

    @functools.wraps(finished)
    def traced_finished(self):
        if _recorder is None:
            return finished(self)
        with span("gpu_poll", minimum_ms=1):
            results = finished(self)
        now = time.monotonic_ns()
        for result in results:
            try:
                origin = getattr(self, "_qwen_cache_timing_jobs", {}).pop(
                    result.job_id, None
                )
                if origin is not None:
                    started, context = origin
                    values = {
                        **context,
                        "success": bool(result.success),
                        "lifetime_ms": (now - started) / 1e6,
                    }
                    if result.transfer_time is not None:
                        values["gpu_elapsed_ms"] = result.transfer_time * 1000
                    _recorder.emit("gpu_complete", started, now, values)
                else:
                    _recorder.context_drops += 1
            except Exception:
                _recorder.dropped += 1
        return results

    @functools.wraps(wait)
    def traced_wait(self, job_ids):
        if _recorder is None:
            return wait(self, job_ids)
        with span(
            "gpu_wait",
            job_kind="gpu",
            **_round,
            job_ids=sorted(job_ids),
            direction="store" if self.gpu_to_cpu else "load",
        ):
            return wait(self, job_ids)

    handler.transfer_async, handler.get_finished, handler.wait = (
        traced_submit,
        traced_finished,
        traced_wait,
    )
    handler._qwen_cache_timing_hooks = True


def install_connector_hooks(connector):
    if getattr(connector, "_qwen_cache_timing_hooks", False):
        return

    def remember(jobs):
        if _recorder is None:
            return
        for job_id, entry in jobs.items():
            request_id = hashlib.sha256(str(entry.req_id).encode()).hexdigest()
            origin = _round if _round.get("request_id") == request_id else {}
            if job_id not in _gpu_origins and len(_gpu_origins) >= MAX_JOBS:
                _gpu_origins.pop(next(iter(_gpu_origins)))
                _recorder.context_drops += 1
            _gpu_origins[job_id] = {**origin, "request_id": request_id}

    for name, job_field in (
        ("prepare_store_kv", "store_jobs"),
        ("start_kv_transfers", "load_jobs"),
        ("handle_preemptions", "store_jobs"),
    ):
        original = getattr(connector, name)

        def wrap(original, job_field):
            @functools.wraps(original)
            def method(self, metadata):
                try:
                    remember(getattr(metadata, job_field))
                except Exception:
                    if _recorder is not None:
                        _recorder.context_drops += 1
                return original(self, metadata)

            return method

        setattr(connector, name, wrap(original, job_field))
    connector._qwen_cache_timing_hooks = True


def install_runtime_hooks():
    global _runtime_hooks_installed
    if _recorder is None:
        return
    if not _runtime_hooks_installed:
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
            OffloadingConnectorWorker,
        )
        from vllm.v1.kv_offload.cpu.gpu_worker import SingleDirectionOffloadingHandler

        install_transfer_hooks(SingleDirectionOffloadingHandler)
        install_connector_hooks(OffloadingConnectorWorker)
        for name, cls in (
            ("transfer_handler", SingleDirectionOffloadingHandler),
            ("connector", OffloadingConnectorWorker),
        ):
            _recorder.source_hashes[name] = hashlib.sha256(
                Path(sys.modules[cls.__module__].__file__).read_bytes()
            ).hexdigest()
        _runtime_hooks_installed = True
        _recorder.gpu_hooks = True
    if generation_timings_enabled() and not _recorder.worker_first_work_hooks:
        # A failed early import must not permanently remove cold-prefill timing.
        # Retry at most once per second, never rewrap already installed methods.
        now = time.monotonic_ns()
        if (
            _recorder.round_hook_attempt_ns is not None
            and now - _recorder.round_hook_attempt_ns < 1_000_000_000
        ):
            return
        _recorder.round_hook_attempt_ns = now
        try:
            import torch
            from vllm.v1.worker.gpu.async_utils import AsyncOutput
            from vllm.v1.worker.gpu.model_runner import GPUModelRunner

            install_async_output_hooks(AsyncOutput)
            install_round_hooks(GPUModelRunner, torch.cuda)
            _recorder.worker_first_work_hooks = bool(
                getattr(GPUModelRunner, "_qwen_cache_round_hooks", False)
            )
            _recorder.source_hashes["round_runner"] = hashlib.sha256(
                Path(sys.modules[GPUModelRunner.__module__].__file__).read_bytes()
            ).hexdigest()
            try:
                from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

                install_graph_capture_hook(CudaGraphManager)
                _recorder.native_graph_hook = True
            except (ImportError, AttributeError):
                _recorder.native_graph_hook = False
        except Exception:
            _recorder.round_sample_errors += 1
