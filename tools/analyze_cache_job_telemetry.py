#!/usr/bin/env python3
"""Correlate content-free round or first-output timing; overlap is not causation."""

from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path
from statistics import median

SCHEMA = "urn:coherence:cache-job-timings:v1"
ROUND_SCHEMA = "urn:qwen-r9700:decode-rounds:v1"
PI_LINEAGE_SCHEMA = "urn:coherence:pi-prefix-lineage:v1"
PI_TOOL_CYCLE_SCHEMA = "urn:coherence:pi-tool-cycle:v1"
IDENTITIES = ("request_id", "external_request_id", "http_request_id")
HEX_ID = re.compile(r"[0-9a-f]{64}\Z")
CYCLE_ID = re.compile(r"[0-9a-f]{32}\Z")
MAX_SAFE_NUMBER = 2**53 - 1

# Envelopes, observer work and point markers do not explain what happens
# inside a request. Preserve them in the timeline without claiming coverage.
REQUEST_ENVELOPES = {
    "http_request",
    "http_end",
    "recorder_batch",
    "prefix_lineage",
    "prefix_lineage_observer",
}
PREFIX_COMPARISONS = (
    "raw_to_reencoded",
    "output_to_message",
    "template_normalization",
    "prompt_prefix",
    "input_processor",
)
PREFIX_REJECTION_REASONS = {
    "prefix_hash_changed",
    "partial_prefix_changed",
    "prefix_identity_changed",
    "prefix_identity_unavailable",
}
PREFIX_DIAGNOSTIC_STATUSES = {"complete", "incomplete", "unavailable", "not_applicable"}
PREFIX_GAP_REASONS = {
    "missing",
    "unsupported",
    "evicted",
    "restart",
    "dropped",
    "failed",
    "missing_source",
    "unsupported_tokenizer",
    "source_evicted",
    "source_restart",
    "source_unavailable",
    "comparison_failed",
    "invalid_evidence",
    "not_applicable",
    "missing_cache_salt",
    "partial_output",
    "configuration_changed",
    "matching_prefix",
    "missing_previous_output",
    "overlapping_requests",
}
PREFIX_UNITS = {
    "tokens": ("compared_tokens", "previous_tokens", "current_tokens"),
    "characters": ("compared_characters", "previous_characters", "current_characters"),
    "message_fields": ("compared_fields", "previous_fields", "current_fields"),
}
PREFIX_TEMPLATE_OPERATIONS = {
    "content_trim",
    "reasoning_trim",
    "leading_delimiter",
    "inline_reasoning_split",
    "assistant_delimiters",
    "trim",
    "delimiter",
}
PREFIX_TEMPLATE_SCOPES = {"assistant_message_without_terminator"}
PREFIX_CAUSES = {
    "raw_to_reencoded": "token_roundtrip_changed",
    "output_to_message": "assistant_message_changed",
    "template_normalization": "template_normalization_changed",
    "prompt_prefix": "rendered_prompt_prefix_changed",
    "input_processor": "input_processor_changed",
}


def read_records(paths, schema, *, keep=None):
    records, invalid = [], 0
    for path in paths:
        with Path(path).open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    invalid += 1
                    continue
                if isinstance(row, dict) and row.get("schema") == schema:
                    if keep is None or keep(row):
                        records.append(row)
                else:
                    invalid += 1
    return records, invalid


def union_ms(spans):
    total, right = 0, None
    for start, end in sorted(spans):
        if end <= start:
            continue
        total += max(0, end - max(start, right if right is not None else start))
        right = max(end, right if right is not None else end)
    return total / 1e6


def _identities(event):
    return {
        (name, event[name])
        for name in IDENTITIES
        if isinstance(event.get(name), str) and HEX_ID.fullmatch(event[name])
    }


def _valid_event(event):
    return (
        isinstance(event, dict)
        and type(event.get("pid")) is int
        and isinstance(event.get("trace_id"), str)
        and bool(event["trace_id"])
        and (event.get("clock_id") is None or isinstance(event["clock_id"], str))
        and type(event.get("sequence")) is int
        and event["sequence"] >= 0
        and isinstance(event.get("stage"), str)
        and type(event.get("start_ns")) is int
        and type(event.get("end_ns")) is int
        and 0 <= event["start_ns"] <= event["end_ns"]
    )


def _number_fields(value, names):
    if not isinstance(value, dict):
        return {}
    return {
        name: value[name]
        for name in names.split()
        if type(value.get(name)) in (int, float) and 0 <= value[name] <= MAX_SAFE_NUMBER
    }


def _bounded_objects(value, limit):
    if isinstance(value, list):
        return [item for item in value[:limit] if isinstance(item, dict)]
    return []


def _digest_field(value):
    return value if isinstance(value, str) and HEX_ID.fullmatch(value) else None


def _enum(value, allowed):
    return value if isinstance(value, str) and value in allowed else None


def _pi_tool_cycle_row(row):
    """Project only the recorder's known numeric fields and fixed outcomes."""
    if not isinstance(row, dict) or row.get("schema") != PI_TOOL_CYCLE_SCHEMA or row.get("kind") != "response":
        return None
    if not all(type(row.get(key)) is int and 0 < row[key] <= MAX_SAFE_NUMBER for key in ("pid", "sequence", "response")):
        return None
    if not all(isinstance(row.get(key), str) and CYCLE_ID.fullmatch(row[key]) for key in ("trace_id", "cycle_id")):
        return None
    previous = row.get("previous_response")
    if not (previous is None and row["response"] == 1 or type(previous) is int and previous == row["response"] - 1 > 0):
        return None
    provider = row.get("provider")
    provider_record = None
    if isinstance(provider, dict):
        provider_record = {
            **_number_fields(provider, "startMs attemptCount"),
            "responseIdSha256": _digest_field(provider.get("responseIdSha256")),
            "points": _number_fields(provider.get("points"), "lineageContext conversionStart conversionEnd payloadHooksStart payloadHooksEnd wireObservationStart sdkDispatch responseHookStart responseHookEnd firstChunk firstContent streamReadEnd responseAssemblyEnd terminal"),
            "preparation": _number_fields(provider.get("preparation"), "startMs readyMs transformMs convertMs authMs totalMs"),
            "arguments": _number_fields(provider.get("arguments"), "incrementalCount incrementalMs finalCount finalMs rejected"),
            "attempts": [
                {
                    **_number_fields(attempt, "number startedMs headersMs failedMs status"),
                    "idSha256": _digest_field(attempt.get("idSha256")),
                    "failureCode": _enum(attempt.get("failureCode"), (
                        "UND_ERR_CONNECT_TIMEOUT", "UND_ERR_HEADERS_TIMEOUT", "UND_ERR_BODY_TIMEOUT",
                        "UND_ERR_SOCKET", "UND_ERR_ABORTED", "UND_ERR_DESTROYED", "UND_ERR_CLOSED",
                        "ECONNREFUSED", "ECONNRESET", "ECONNABORTED", "ETIMEDOUT", "EPIPE",
                        "ENETUNREACH", "EHOSTUNREACH", "ENOTFOUND", "EAI_AGAIN", "ABORT_ERR",
                    )),
                }
                for attempt in _bounded_objects(provider.get("attempts"), 8)
            ],
        }
    continuation = row.get("continuation")
    continuation_record = None
    if isinstance(continuation, dict):
        continuation_record = _number_fields(
            continuation,
            "fromResponse totalMs postResultMs beforePreparationMs compactionMs gateMs queueMs "
            "providerToFetchMs fetchToBoundaryMs unattributedMs",
        )
        if type(continuation.get("firstOutputObserved")) is bool:
            continuation_record["firstOutputObserved"] = continuation["firstOutputObserved"]
    return {
        **{key: row[key] for key in ("pid", "trace_id", "sequence", "cycle_id", "response")},
        "previous_response": previous,
        "outcome": _enum(row.get("outcome"), ("stop", "toolUse", "length", "error", "aborted", "unobserved")),
        **_number_fields(row, "assistantPersistenceMs continuationGateMs omittedTools omittedArguments"),
        "client": _number_fields(row.get("client"), "nextAgentStart payloadHook headersHook firstOutput firstRenderableOutput assistantReady firstResultMessage lastResultMessage resultsReady turnEnd compactionStart compactionEnd agentEnd terminal"),
        "tools": [
            {
                **_number_fields(tool, "ordinal startedMs readyMs messageHookMs persistenceMs"),
                "outcome": _enum(tool.get("outcome"), ("success", "error", "blocked", "aborted", "invalid", "missing", "truncated")),
                "phases": _number_fields(tool.get("phases"), "prepareMs validationMs beforeHookMs dispatchWaitMs executeMs updatesDrainMs resultHooksMs totalMs"),
                "dispatch": _number_fields(tool.get("dispatch"), "extensionMs subscriberMs"),
                "archive": _number_fields(tool.get("archive"), "readFullResultMs inspectMs writeArchiveMs summaryMs archivedBytes"),
                "result": _number_fields(tool.get("result"), "textBytes images"),
            }
            for tool in _bounded_objects(row.get("tools"), 64)
        ],
        "arguments": [_number_fields(arg, "index startedMs parsedMs") for arg in _bounded_objects(row.get("arguments"), 64)],
        "usage": _number_fields(row.get("usage"), "input output reasoning cacheRead"),
        "toolBatch": _number_fields(row.get("toolBatch"), "wallMs coveredMs summedMs"),
        "provider": provider_record,
        "continuation": continuation_record,
        "recorder": _number_fields(row.get("recorder"), "enqueued written dropped errors rotations retired retention_errors pending sequence"),
    }


def analyze_pi_tool_cycles(records, request_id, external_ids, attempt_ids, *, invalid_records=0):
    """Attach one response and its immediate predecessor by explicit IDs only."""
    response_keys = external_ids | {request_id}
    attempt_keys = attempt_ids | {request_id}
    groups = defaultdict(list)
    for row in records:
        projected = _pi_tool_cycle_row(row)
        if projected is None:
            invalid_records += 1
            continue
        key = tuple(projected[field] for field in ("pid", "trace_id", "cycle_id", "response"))
        if projected not in groups[key]:
            groups[key].append(projected)
    matches = []
    for key, rows in groups.items():
        for row in rows:
            provider = row["provider"] or {}
            joins = []
            if provider.get("responseIdSha256") in response_keys:
                joins.append("external_response_id")
            if any(attempt["idSha256"] in attempt_keys for attempt in provider.get("attempts", ())):
                joins.append("client_attempt_id")
            if joins:
                matches.append((key, row, joins))

    response = previous = None
    joins = []
    gaps = []
    if invalid_records:
        gaps.append("invalid_client_records")
    if not matches:
        gaps.append("missing_client_response")
    elif len(matches) != 1 or len(groups[matches[0][0]]) != 1:
        gaps.append("ambiguous_client_response")
    else:
        key, response, joins = matches[0]
        if response["previous_response"] is not None:
            history = groups.get((*key[:3], response["previous_response"]), ())
            if len(history) == 1 and history[0]["sequence"] < response["sequence"]:
                previous = history[0]
            else:
                gaps.append("missing_or_ambiguous_previous_response")
        if not external_ids and not attempt_ids:
            gaps.append("backend_identity_unobserved")
        for row in (response, previous):
            if row is None:
                continue
            attempt_count = (row["provider"] or {}).get("attemptCount", 0)
            if row.get("omittedTools") or row.get("omittedArguments") or attempt_count > 8:
                gaps.append("client_record_truncated")
            if any(row["recorder"].get(key) for key in ("dropped", "errors", "retention_errors")):
                gaps.append("client_recorder_loss")
    return {
        "response": response,
        "previous_response": previous,
        "matched_by": joins,
        "coverage": {"status": "INCOMPLETE" if gaps else "COMPLETE",
                     "incomplete_reasons": sorted(set(gaps)), "invalid_records": invalid_records},
        "clock": "Client cycle offsets are monotonic within one Pi process. Provider points are relative to provider start. No client and backend clocks are subtracted.",
    }


def analyze_prefix_lineage(matches, *, evidence_gaps=()):
    """Keep causal prefix evidence separate from complete timing boundaries.

    Comparisons are supplied by their actual producers. Counts and differences
    are observations, not an inference that a particular transformation caused
    the cache rejection. No token values, text or arbitrary producer messages
    are copied into this report.
    """
    lookups = [row for row in matches if row["stage"] == "response_end_lookup"]
    rejected = [
        row
        for row in lookups
        if isinstance(row.get("reason"), str)
        and row["reason"] in PREFIX_REJECTION_REASONS
    ]
    gaps = set(evidence_gaps)
    for row in lookups:
        outcome, reason = row.get("outcome"), row.get("reason")
        if (
            not isinstance(outcome, str)
            or outcome not in {"hit", "miss", "rejected", "loading"}
            or not isinstance(reason, str)
            or not reason
        ):
            gaps.add("invalid_response_end_lookup")
        elif reason in PREFIX_REJECTION_REASONS and outcome not in {"miss", "rejected"}:
            gaps.add("inconsistent_response_end_lookup")
    comparisons = {}
    template_operations = []
    lineage = [row for row in matches if row["stage"] == "prefix_lineage"]
    for row in lineage:
        if "dropped_records" in row:
            if type(row["dropped_records"]) is not int or row["dropped_records"] < 0:
                gaps.add("invalid_prefix_source_health")
            elif row["dropped_records"]:
                gaps.add("prefix_source_recorder_loss")
        comparison = row.get("comparison")
        if not isinstance(comparison, str) or comparison not in PREFIX_CAUSES:
            gaps.add("invalid_comparison")
            continue
        operation = row.get("operation")
        is_template_operation = (
            operation is not None and row.get("comparison_complete") is not True
        )
        if is_template_operation and not (
            comparison == "template_normalization"
            and isinstance(operation, str)
            and operation in PREFIX_TEMPLATE_OPERATIONS
        ):
            gaps.add("invalid_template_subevent")
            continue
        status = row.get("diagnostic_status")
        observed = {"comparison": comparison}
        if not isinstance(status, str) or status not in PREFIX_DIAGNOSTIC_STATUSES:
            observed["status"] = "invalid"
            gaps.add(f"invalid_status:{comparison}")
        elif status != "complete":
            observed["status"] = status
            reason = row.get("reason")
            observed["reason"] = (
                reason
                if isinstance(reason, str) and reason in PREFIX_GAP_REASONS
                else "missing"
            )
            if rejected:
                gaps.add(f"{observed['reason']}:{comparison}")
        else:
            unit = row.get("unit", "tokens")
            counts = PREFIX_UNITS.get(unit, ()) if isinstance(unit, str) else ()
            valid = (
                bool(counts)
                and type(row.get("equal")) is bool
                and all(
                    type(row.get(name)) is int and row[name] >= 0 for name in counts
                )
            )
            different = row.get("first_difference", row.get("difference_position"))
            valid = valid and (
                row.get("equal") is True
                and different is None
                or row.get("equal") is False
                and type(different) is int
                and 0 <= different <= row[counts[0]]
                or row.get("equal") is False
                and unit in {"message_fields", "characters"}
                and different is None
                and row.get("difference_position_available") is False
            )
            if not valid:
                observed["status"] = "invalid"
                gaps.add(f"invalid_evidence:{comparison}")
            else:
                observed.update(status="complete", equal=row["equal"], unit=unit)
                observed.update({name: row[name] for name in counts})
                if different is not None:
                    observed["first_difference"] = different
                elif row["equal"] is False:
                    observed["difference_position_available"] = False
        if "scope" in row:
            scope = row["scope"]
            if (
                comparison == "template_normalization"
                and row.get("unit") == "characters"
                and isinstance(scope, str)
                and scope in PREFIX_TEMPLATE_SCOPES
            ):
                observed["scope"] = scope
            else:
                observed["status"] = "invalid"
                gaps.add("invalid_template_scope")
        if "recognized_stop_marker_removed" in row:
            removed = row["recognized_stop_marker_removed"]
            if (
                comparison == "template_normalization"
                and row.get("unit") == "characters"
                and type(removed) is bool
            ):
                observed["recognized_stop_marker_removed"] = removed
            else:
                observed["status"] = "invalid"
                gaps.add("invalid_template_stop_marker")
        if is_template_operation:
            # Keep the admitted operation scope visible without allowing an
            # individual transformation to certify the final normalization.
            observed["operation"] = operation
            if observed not in template_operations:
                template_operations.append(observed)
            continue
        previous = comparisons.get(comparison)
        if previous is not None and previous != observed:
            gaps.add(f"conflicting_comparison:{comparison}")
        else:
            comparisons[comparison] = observed
    if not lookups:
        gaps.add("missing_response_end_lookup")
    if rejected:
        for name in PREFIX_COMPARISONS:
            if name not in comparisons:
                gaps.add(f"missing:{name}")
            elif comparisons[name]["status"] != "complete":
                gaps.add(f"incomplete:{name}")
    endpoint_scope = []
    relevant_prefix_change = False
    for lookup in rejected:
        endpoint = lookup.get("endpoint_tokens")
        source = lookup.get("cache_source")
        inspected = {
            "cache_source": source
            if isinstance(source, str)
            and source in {"gpu_endpoint", "offload_endpoint"}
            else "unknown",
            "covered": False,
        }
        if type(endpoint) is not int or endpoint <= 0:
            gaps.add("exact_endpoint_missing")
        else:
            inspected["endpoint_tokens"] = endpoint
            prefix = comparisons.get("prompt_prefix", {})
            processor = comparisons.get("input_processor", {})
            complete = prefix.get("status") == processor.get("status") == "complete"
            if complete:
                covered = (
                    prefix.get("unit") == processor.get("unit") == "tokens"
                    and prefix["previous_tokens"] >= endpoint
                    and prefix["current_tokens"] >= endpoint
                    and processor["previous_tokens"] >= endpoint
                    and processor["current_tokens"] >= endpoint
                )
                inspected["covered"] = covered
                if not covered:
                    gaps.add("exact_endpoint_missing")
                else:
                    differences = [
                        row["first_difference"]
                        for row in (prefix, processor)
                        if row.get("equal") is False and "first_difference" in row
                    ]
                    if differences:
                        first = min(differences)
                        inspected["first_difference"] = first
                        inspected["difference_within_endpoint"] = first < endpoint
                        if first < endpoint:
                            relevant_prefix_change = True
                        else:
                            gaps.add("emitted_unprocessed_boundary")
                    else:
                        inspected["difference_within_endpoint"] = False
                        if lookup["reason"] != "prefix_identity_unavailable":
                            gaps.add("prefix_identity_unexplained")
        endpoint_scope.append(inspected)
    known_endpoints = [
        row["endpoint_tokens"] for row in endpoint_scope if "endpoint_tokens" in row
    ]
    roundtrip = comparisons.get("raw_to_reencoded", {})
    prefix = comparisons.get("prompt_prefix", {})
    processor = comparisons.get("input_processor", {})
    if (
        roundtrip.get("status") == "not_applicable"
        and roundtrip.get("reason") == "matching_prefix"
        and prefix.get("status") == processor.get("status") == "complete"
        and prefix.get("equal") is True
        and processor.get("equal") is False
        and known_endpoints
        and all(row.get("covered") for row in endpoint_scope)
        and processor.get("first_difference", max(known_endpoints))
        < min(known_endpoints)
    ):
        roundtrip["not_applicable_justified"] = True
        gaps.discard("matching_prefix:raw_to_reencoded")
        gaps.discard("incomplete:raw_to_reencoded")
    observed_causes = sorted(
        PREFIX_CAUSES[name]
        for name, row in comparisons.items()
        if row.get("status") == "complete"
        and row.get("equal") is False
        and f"conflicting_comparison:{name}" not in gaps
        and relevant_prefix_change
        and (
            row.get("unit") != "tokens"
            or known_endpoints
            and row.get("first_difference", max(known_endpoints)) < max(known_endpoints)
        )
    )
    status = (
        "UNAVAILABLE"
        if not lookups
        else "INCOMPLETE"
        if gaps
        else "COMPLETE"
        if rejected
        else "NOT_APPLICABLE"
    )
    return {
        "status": status,
        "complete": status in {"COMPLETE", "NOT_APPLICABLE"},
        "required_comparisons": list(PREFIX_COMPARISONS) if rejected else [],
        "comparisons": [comparisons[name] for name in sorted(comparisons)],
        "template_operations": template_operations,
        "rejection_reasons": sorted({row["reason"] for row in rejected}),
        "endpoint_scope": endpoint_scope,
        "observed_causes": observed_causes,
        "missing_evidence": sorted(gaps),
        "interpretation": (
            "Observed causes identify failed boundary comparisons, not a speculative root cause. "
            "COMPLETE requires the declared comparisons and retained producer evidence; "
            "NOT_APPLICABLE means no recorded prefix-identity rejection required them."
        ),
    }


PI_STAGES = {
    "context_before_conversion",
    "provider_converted",
    "provider_sdk_input",
    "provider_wire",
    "provider_response_identity",
    "provider_response_assembled",
}
PI_COMPARISON_STAGES = {"provider_converted", "provider_sdk_input", "provider_wire"}
PI_CHANGE_FLAGS = {
    "provider_converted": "provider_conversion_changed",
    "provider_sdk_input": "payload_hooks_changed",
    "provider_wire": "wire_serialization_changed",
}


def analyze_pi_prefix_lineage(
    records, external_ids, *, invalid_records=0, require_predecessor=False
):
    """Join client evidence only through its explicitly observed SSE response ID.

    Client wall clocks may be on another machine. Neither timestamps nor chat
    identities are used to bridge a request, and no client/server duration is
    subtracted. Early events share the anchor event's producer/ordinal identity.
    """
    valid = []
    for row in records or []:
        if (
            isinstance(row, dict)
            and row.get("schema") == PI_LINEAGE_SCHEMA
            and type(row.get("pid")) is int
            and row["pid"] > 0
            and isinstance(row.get("trace_id"), str)
            and bool(row["trace_id"])
            and type(row.get("ordinal")) is int
            and row["ordinal"] > 0
            and isinstance(row.get("stage"), str)
        ):
            valid.append(row)
        else:
            invalid_records += 1
    groups = defaultdict(list)
    for row in valid:
        groups[(row["pid"], row["trace_id"], row["ordinal"])].append(row)
    matches = [
        (key, rows)
        for key, rows in groups.items()
        if any(
            isinstance(row.get("request_id_sha256"), str)
            and row["request_id_sha256"] in external_ids
            for row in rows
        )
    ]
    gaps = set()
    if not records:
        gaps.add("missing_pi_lineage")
    if not external_ids:
        gaps.add("missing_backend_external_id")
    if not matches:
        gaps.add("missing_pi_request_bridge")
    elif len(matches) != 1:
        gaps.add("ambiguous_pi_request_bridge")
    if invalid_records:
        gaps.add("invalid_pi_records")
    selected = matches[0][1] if len(matches) == 1 else []
    by_stage = defaultdict(list)
    sources = set()
    observed_changes = set()
    safe_rows = []
    count_fields = (
        "hook_mask",
        "messages",
        "common_messages",
        "first_changed_message",
        "before_messages",
        "after_messages",
        "history_first_changed_message",
        "text_bytes",
        "reasoning_bytes",
        "thinking_blocks",
        "whitespace_only_blocks",
    )
    bool_fields = (
        "equal",
        "coverage_complete",
        "truncated",
        "unsupported",
        "observer_failed",
        "body_unavailable",
        "config_changed",
        "serialization_config_changed",
        "previous_available",
        "history_equal",
        "previous_output_equal",
        "previous_output_text_equal",
        "previous_output_reasoning_equal",
        "success",
        "response_id_changed",
        "first_change_text_equal",
        "first_change_reasoning_equal",
        "first_change_toolcalls_equal",
        "first_change_role_equal",
    )
    for row in selected:
        stage = row["stage"]
        if stage not in PI_STAGES | {"provider_response_failed"}:
            gaps.add("unsupported_pi_stage")
            continue
        by_stage[stage].append(row)
        source = row.get("source_id")
        if isinstance(source, str) and HEX_ID.fullmatch(source):
            sources.add(source)
        else:
            gaps.add("missing_pi_source_identity")
        recorder = row.get("recorder")
        if not isinstance(recorder, dict) or any(
            type(recorder.get(name)) is not int or recorder[name] < 0
            for name in ("dropped", "errors")
        ):
            gaps.add("missing_pi_recorder_health")
        elif recorder["dropped"] or recorder["errors"]:
            gaps.add("pi_recorder_loss")
        safe = {"stage": stage}
        for name in count_fields:
            if name in row and row[name] is not None:
                if type(row[name]) is int and row[name] >= 0:
                    safe[name] = row[name]
                else:
                    gaps.add("invalid_pi_evidence")
        for name in bool_fields:
            if name in row and row[name] is not None:
                if type(row[name]) is bool:
                    safe[name] = row[name]
                else:
                    gaps.add("invalid_pi_evidence")
        if safe not in safe_rows:
            safe_rows.append(safe)
        for name in ("truncated", "unsupported", "observer_failed", "body_unavailable"):
            if row.get(name) is True:
                gaps.add(f"pi_{name}")
        if row.get("response_id_changed") is True:
            gaps.add("pi_response_identity_changed")
        if stage in PI_COMPARISON_STAGES:
            if (
                row.get("coverage_complete") is not True
                or type(row.get("equal")) is not bool
            ):
                gaps.add(f"incomplete_pi_comparison:{stage}")
            elif row["equal"] is False:
                observed_changes.add(PI_CHANGE_FLAGS[stage])
        for name in ("config_changed", "serialization_config_changed"):
            if row.get(name) is True:
                observed_changes.add(name)
        if row.get("history_equal") is False:
            observed_changes.add("client_history_changed")
        if row.get("previous_output_equal") is False:
            observed_changes.add("client_previous_output_changed")
    if len(sources) > 1:
        gaps.add("pi_source_identity_changed")
    if selected:
        for stage in PI_STAGES:
            if not by_stage[stage]:
                gaps.add(f"missing_pi_stage:{stage}")
        terminal = by_stage["provider_response_assembled"]
        if not terminal or any(
            row.get("success") is not True
            or row.get("coverage_complete") is not True
            or type(row.get("hook_mask")) is not int
            or row["hook_mask"] != 63
            for row in terminal
        ):
            gaps.add("incomplete_pi_response")
        if by_stage["provider_response_failed"]:
            gaps.add("pi_response_failed")
        if require_predecessor and not any(
            row.get("previous_available") is True
            and type(row.get("previous_output_equal")) is bool
            and type(row.get("history_equal")) is bool
            for row in by_stage["provider_sdk_input"]
        ):
            gaps.add("previous_client_output_unavailable")
    return {
        "status": "UNAVAILABLE"
        if not selected
        else "INCOMPLETE"
        if gaps
        else "COMPLETE",
        "complete": bool(selected) and not gaps,
        "join": "explicit_sse_response_id_sha256",
        "source_ids": sorted(sources),
        "observations": safe_rows,
        "observed_changes": sorted(observed_changes),
        "missing_evidence": sorted(gaps),
        "invalid_records": invalid_records,
        "interpretation": (
            "Only an explicit hashed streamed response ID joins Pi to backend evidence. "
            "Client timestamps do not contribute cross-host durations. COMPLETE describes "
            "the admitted request-construction route, not all client internals or hardware."
        ),
    }


def analyze_request(
    events,
    request_id,
    health=None,
    *,
    invalid_records=0,
    pi_lineage=None,
    invalid_pi_records=0,
):
    """Join explicit hashed-ID bridges and account for a same-host latency window.

    Numeric monotonic timestamps from processes on the same boot can be compared.
    A request identity must travel through an explicit bridge to a new identity;
    proximity, active chat identity or matching PID is never a substitute.
    """
    if not isinstance(request_id, str) or not HEX_ID.fullmatch(request_id):
        raise ValueError("request ID must be a lowercase SHA-256 digest")
    valid = [event for event in events if _valid_event(event)]
    invalid_records += len(events) - len(valid)
    linked = {(name, request_id) for name in IDENTITIES}
    reasons = []
    # A client attempt can select one HTTP arrival. Never use the attempt as a
    # reverse link: a repeated client ID must not merge two server requests.
    attempt_arrivals = {
        event["http_request_id"]
        for event in valid
        if event["stage"] == "http_request"
        and event.get("client_attempt_id") == request_id
        and isinstance(event.get("http_request_id"), str)
        and HEX_ID.fullmatch(event["http_request_id"])
    }
    if len(attempt_arrivals) == 1:
        linked.add(("http_request_id", attempt_arrivals.pop()))
    elif attempt_arrivals:
        reasons.append("ambiguous_client_attempt_id")
    # Only bridges can connect namespace-specific identifiers. A background
    # record's active-chat snapshot must never bring another request into scope.
    while True:
        expanded = set(linked)
        for event in valid:
            ids = _identities(event)
            if event["stage"] == "internal_id_bridge" and linked & ids:
                expanded.update(ids)
        if expanded == linked:
            break
        linked = expanded
    matches = [event for event in valid if _identities(event) & linked]
    # Duplicate inputs (e.g. the same file twice) do not create extra spans.
    unique = {}
    conflicts = 0
    for event in matches:
        key = (event["pid"], event["trace_id"], event["sequence"])
        if key in unique and unique[key] != event:
            conflicts += 1
        else:
            unique[key] = event
    matches = sorted(
        unique.values(), key=lambda row: (row["start_ns"], row["sequence"])
    )
    by_stage = defaultdict(list)
    for event in matches:
        by_stage[event["stage"]].append(event)
    clocks = {row.get("clock_id") for row in matches}
    clock_verified = (
        len(clocks) == 1
        and None not in clocks
        and all(isinstance(clock, str) and HEX_ID.fullmatch(clock) for clock in clocks)
    )
    if not clock_verified:
        reasons.append(
            "clock_domain_mismatch"
            if len(clocks - {None}) > 1
            else "clock_domain_unverified"
        )
    starts = by_stage["http_request"]
    if len(starts) != 1:
        reasons.append("missing_http_start" if not starts else "ambiguous_http_start")
    start = starts[0]["start_ns"] if len(starts) == 1 else None
    # A protocol-first-body marker is deliberately not treated as a token.
    checkpoints = {
        "engine_first_output": "first_engine_output",
        "api_first_content": "first_api_content",
        "http_first_body": "http_first_body",
        "http_headers": "http_headers",
        "http_end": "http_end",
        "scheduler_first_output": "scheduler_first_output",
    }
    points = {}
    for label, stage in checkpoints.items():
        values = by_stage[stage]
        points[label] = min((row["end_ns"] for row in values), default=None)
    if not by_stage["internal_id_bridge"]:
        reasons.append("missing_internal_id_bridge")
    if points["engine_first_output"] is None:
        reasons.append("missing_engine_first_output")
    if len(by_stage["http_end"]) != 1:
        reasons.append(
            "missing_http_end" if not by_stage["http_end"] else "ambiguous_http_end"
        )
    elif by_stage["http_end"][0].get("success") is not True:
        reasons.append("http_request_failed_or_cancelled")
    if any(row.get("success") is False for row in matches):
        reasons.append("failed_phase")
    if invalid_records:
        reasons.append("invalid_records")
    if conflicts:
        reasons.append("conflicting_duplicate_events")
    if start is not None and any(
        value is not None and value < start for value in points.values()
    ):
        reasons.append("noncausal_timestamps")
    sequences = defaultdict(set)
    for row in valid:
        sequences[(row["pid"], row["trace_id"])].add(row["sequence"])
    lifecycles = {(row["pid"], row["trace_id"]) for row in matches}
    gaps = sum(
        max(sequences[key]) - min(sequences[key]) + 1 - len(sequences[key])
        for key in lifecycles
        if sequences[key]
    )
    if gaps:
        reasons.append("sequence_gaps")
    # One health file covers one producer; cross-process captures should include
    # all health snapshots. Missing health is unknown, never a clean zero.
    health_rows = [health] if isinstance(health, dict) else (health or [])
    health_by_key = {
        (row.get("pid"), row.get("trace_id")): row
        for row in health_rows
        if isinstance(row, dict)
    }
    unmatched_health = sorted(lifecycles - set(health_by_key))
    if unmatched_health:
        reasons.append("missing_lifecycle_health")
    for key in lifecycles & set(health_by_key):
        row = health_by_key[key]
        if (
            not clock_verified
            or not isinstance(row.get("clock_id"), str)
            or row["clock_id"] not in clocks
        ):
            reasons.append("lifecycle_clock_unverified")
            clock_verified = False
        if type(row.get("started_ns")) is not int or row["started_ns"] < 0:
            reasons.append("missing_lifecycle_start")
        elif any(
            event["start_ns"] < row["started_ns"]
            for event in matches
            if (event["pid"], event["trace_id"]) == key
        ):
            reasons.append("event_precedes_lifecycle")
        if (
            any(
                event["stage"] == "scheduler_admitted"
                and (event["pid"], event["trace_id"]) == key
                for event in matches
            )
            and row.get("worker_first_work_hooks") is not True
        ):
            reasons.append("worker_first_work_hooks_unconfirmed")
        if any(
            type(row.get(name)) is not int or row[name] < 0
            for name in ("dropped", "write_errors")
        ):
            reasons.append("invalid_lifecycle_health")
        elif row["dropped"] or row["write_errors"] or row.get("context_drops", 0):
            reasons.append("recorder_loss")
    selected_label = (
        "api_first_content"
        if points["api_first_content"] is not None
        else "engine_first_output"
    )
    end = points[selected_label]
    window_valid = (
        clock_verified and start is not None and end is not None and end >= start
    )
    unterminated = []
    if window_valid:
        for row in matches:
            if not row["stage"].startswith("phase_enter_") or row["start_ns"] >= end:
                continue
            stage = "phase_" + row["stage"].removeprefix("phase_enter_")
            if not any(
                close["pid"] == row["pid"]
                and close["trace_id"] == row["trace_id"]
                and close["start_ns"] <= row["start_ns"] <= close["end_ns"]
                for close in by_stage[stage]
            ):
                unterminated.append(stage)
        if unterminated:
            reasons.append("unterminated_phase")
    intervals = defaultdict(list)
    timeline = []
    for row in matches:
        timeline.append(
            {
                "stage": row["stage"],
                "pid": row["pid"],
                "trace_id": row["trace_id"],
                "sequence": row["sequence"],
                "start_offset_ms": (row["start_ns"] - start) / 1e6
                if clock_verified and start is not None
                else None,
                "end_offset_ms": (row["end_ns"] - start) / 1e6
                if clock_verified and start is not None
                else None,
                **{
                    name: row[name]
                    for name in (
                        *IDENTITIES,
                        "success",
                        "status_code",
                        "bytes",
                        "input_tokens",
                        "computed_tokens",
                        "scheduled_tokens",
                    )
                    if name in row
                },
            }
        )
        attempt = row.get("client_attempt_id")
        if row["stage"] == "http_request" and isinstance(attempt, str) and HEX_ID.fullmatch(attempt):
            timeline[-1]["client_attempt_id"] = attempt
        if window_valid and row["stage"] not in REQUEST_ENVELOPES:
            first, last = max(start, row["start_ns"]), min(end, row["end_ns"])
            if last > first:
                intervals[row["stage"]].append((first, last))
    covered = (
        union_ms([span for spans in intervals.values() for span in spans])
        if window_valid
        else None
    )
    elapsed = (end - start) / 1e6 if window_valid else None
    timings = {
        label + "_ms": (value - start) / 1e6
        if clock_verified and start is not None and value is not None and value >= start
        else None
        for label, value in points.items()
    }
    prefix_integrity_reasons = {
        "clock_domain_mismatch",
        "clock_domain_unverified",
        "invalid_records",
        "conflicting_duplicate_events",
        "sequence_gaps",
        "missing_lifecycle_health",
        "lifecycle_clock_unverified",
        "missing_lifecycle_start",
        "event_precedes_lifecycle",
        "invalid_lifecycle_health",
        "recorder_loss",
    }
    prefix_gaps = set(reasons) & prefix_integrity_reasons
    prefix_producers = {
        (row["pid"], row["trace_id"])
        for row in matches
        if row["stage"] == "prefix_lineage"
    }
    for key in prefix_producers:
        producer = health_by_key.get(key, {})
        hooks = producer.get("prefix_lineage_hooks")
        if not isinstance(hooks, dict) or any(
            hooks.get(name) is not True
            for name in (
                "api_request",
                "engine_tokens",
                "serialized_delta",
                "input_processor",
            )
        ):
            prefix_gaps.add("prefix_hooks_unconfirmed")
        sources = producer.get("source_sha256")
        if not isinstance(sources, dict) or any(
            not isinstance(sources.get(name), str)
            or not HEX_ID.fullmatch(sources[name])
            for name in ("prefix_lineage", "prefix_runtime")
        ):
            prefix_gaps.add("prefix_source_identity_unconfirmed")
    prefix_diagnosis = analyze_prefix_lineage(matches, evidence_gaps=prefix_gaps)
    external_ids = {
        row["external_request_id"]
        for row in matches
        if isinstance(row.get("external_request_id"), str)
        and HEX_ID.fullmatch(row["external_request_id"])
    }
    pi_diagnosis = analyze_pi_prefix_lineage(
        pi_lineage,
        external_ids,
        invalid_records=invalid_pi_records,
        require_predecessor=bool(prefix_diagnosis["rejection_reasons"]),
    )
    return {
        "schema": "urn:coherence:request-timeline:v1",
        "request_id": request_id,
        "status": "INCOMPLETE" if reasons else "COMPLETE",
        "timing_complete": not reasons,
        "prefix_diagnosis_complete": prefix_diagnosis["complete"],
        "prefix_diagnosis": prefix_diagnosis,
        "pi_prefix_diagnosis": pi_diagnosis,
        "production_path_diagnosis_complete": not reasons
        and prefix_diagnosis["complete"]
        and pi_diagnosis["complete"],
        "incomplete_reasons": sorted(set(reasons)),
        "latencies": timings,
        "window": {
            "start": "http_request",
            "end": selected_label,
            "elapsed_ms": elapsed,
        },
        "covered_union_ms": covered,
        "unattributed_ms": max(0.0, elapsed - covered) if window_valid else None,
        "overlap_by_stage_ms": {
            stage: union_ms(spans) for stage, spans in intervals.items()
        },
        "timeline": timeline,
        "coverage": {
            "invalid_records": invalid_records,
            "sequence_gaps": gaps,
            "conflicting_duplicates": conflicts,
            "clock_domain_verified": clock_verified,
            "unterminated_phases": sorted(set(unterminated)),
            "missing_health_lifecycles": [
                {"pid": pid, "trace_id": trace} for pid, trace in unmatched_health
            ],
            "recorder_health": health_rows,
        },
        "interpretation": (
            "Engine TTFT, serialized API content, first HTTP body and completed HTTP wall time are separate boundaries. "
            "An HTTP body can be a role-only SSE event, not a generated token. Cross-process joins require explicit "
            "hashed-ID bridges on the same host/boot. Phase spans are clipped to the selected window and covered "
            "time is their union; per-stage overlaps must not be summed. Unattributed time is an observed gap, "
            "not an identified cause. COMPLETE means captured boundaries/health are present, not proof of a "
            "blocking mechanism or guaranteed retention; missing/drop/corrupt/failed evidence is INCOMPLETE."
        ),
    }


def analyze(rounds, events, health=None, *, threshold_ms=65):
    # Joining on lifecycle identity prevents attributing old-process events.
    indexed = defaultdict(list)
    sequences = defaultdict(set)
    for row in events:
        key = (row["trace_id"], row["pid"])
        indexed[key].append(row)
        sequences[key].add(row["sequence"])
    outliers = []
    timed = [r for r in rounds if isinstance(r.get("round_ms"), (int, float))]
    for row in timed:
        if row["round_ms"] < threshold_ms:
            continue
        end = row.get("monotonic_ns")
        key = (row.get("cache_trace_id"), row["pid"])
        matches = []
        if end is not None and key in indexed:
            start = end - int(row["round_ms"] * 1e6)
            matches = [
                e for e in indexed[key] if e["end_ns"] > start and e["start_ns"] < end
            ]
        by_stage = defaultdict(list)
        for event in matches:
            by_stage[event["stage"]].append(
                (max(start, event["start_ns"]), min(end, event["end_ns"]))
            )
        outliers.append(
            {
                "request_id": row["request_id"],
                "round": row["round"],
                "round_ms": row["round_ms"],
                "computed_tokens": row.get("computed_tokens"),
                "matched_lifecycle": end is not None and key in indexed,
                "overlap_by_stage_ms": {
                    name: round(union_ms(spans), 6) for name, spans in by_stage.items()
                },
                "events": [
                    {
                        "start_offset_ms": round((e["start_ns"] - start) / 1e6, 6),
                        "end_offset_ms": round((e["end_ns"] - start) / 1e6, 6),
                        **{
                            name: e[name]
                            for name in (
                                "stage",
                                "duration_ms",
                                "thread_cpu_ms",
                                "minor_faults",
                                "major_faults",
                                "job_kind",
                                "job_id",
                                "direction",
                                "request_id",
                                "round",
                                "bytes",
                                "logical_ranges",
                                "gpu_elapsed_ms",
                                "gpu_inter_round_gap_ms",
                                "thread_user_ms",
                                "thread_system_ms",
                                "off_cpu_ms",
                                "voluntary_switches",
                                "involuntary_switches",
                                "origin_thread_id",
                                "stream_match",
                                "lifetime_ms",
                                "success",
                                "thread_id",
                            )
                            if name in e
                        },
                    }
                    for e in matches
                ],
            }
        )
    gaps = sum(
        max(values) - min(values) + 1 - len(values)
        for values in sequences.values()
        if values
    )
    return {
        "schema": "urn:coherence:cache-round-correlation:v1",
        "timed_rounds": len(timed),
        "threshold_ms": threshold_ms,
        "outlier_count": len(outliers),
        "outliers": outliers,
        "coverage": {
            "sequence_gaps": gaps,
            "recorder_health": health,
            "unmatched_outliers": sum(not r["matched_lifecycle"] for r in outliers),
        },
        "interpretation": (
            "Intervals overlap; this does not establish the blocking cause. gpu_elapsed_ms uses "
            "the handler's existing completed HIP events. gpu_complete lifetime includes host "
            "submission, queue/dependency waits and completion polling delay. CPU spans can nest "
            "and run concurrently; never add their durations to infer round cost. Missing or "
            "dropped events, rotation and incomplete boundary jobs limit attribution. "
            "main_thread_round measures thread counters over the completed-step interval, "
            "including work outside execute_model. off_cpu_ms is wall minus thread CPU, not "
            "an identified wait reason. gpu_round is the current-stream marker span from "
            "execute_model entry to sample_tokens return; it includes GPU idle/dependency "
            "gaps inside that span, not just active kernels. Its inter-round gap is reported "
            "only for consecutive successful rounds of the same request and stream."
        ),
    }


GPU_SCHEMA = "urn:coherence:gpu-hardware-sample:v1"
PCI_BDF = re.compile(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-1][0-9a-f]\.[0-7]\Z")
GPU_SKEW_NS = 750_000_000
WALL_TOLERANCE_MS = 50
DECODE_STAGES = {
    "main_thread_round",
    "gpu_round",
    "round_execution_path",
    "gpu_submit",
    "gpu_complete",
    "gpu_wait",
    "decode_sync_wait",
}


def _counts(value, limit):
    if (
        isinstance(value, list)
        and len(value) <= limit
        and all(type(n) is int and 0 <= n <= MAX_SAFE_NUMBER for n in value)
    ):
        return value
    return None


def _event_summary(row):
    result = _number_fields(
        row,
        "sequence duration_ms gpu_elapsed_ms gpu_inter_round_gap_ms thread_cpu_ms "
        "off_cpu_ms thread_user_ms thread_system_ms minor_faults major_faults "
        "voluntary_switches involuntary_switches origin_thread_id thread_id "
        "job_id lifetime_ms bytes block_count scheduler_mamba_column",
    )
    result.update(stage=row["stage"], start_ns=row["start_ns"], end_ns=row["end_ns"])
    for key in ("success", "stream_match", "indices_truncated"):
        if type(row.get(key)) is bool:
            result[key] = row[key]
    for key, values in (
        ("direction", {"load", "store"}),
        ("reason", {"after_cache_prepare", "long_response_recovery"}),
        ("graph_mode", {"full", "piecewise", "eager", "unavailable"}),
        ("scheduler_mamba_status", {"complete", "unavailable", "not_applicable"}),
        ("worker_mamba_status", {"device_only", "not_applicable", "unavailable"}),
    ):
        if isinstance(row.get(key), str) and row[key] in values:
            result[key] = row[key]
    for key in ("logical_ranges", "scheduler_mamba_blocks"):
        value = row.get(key)
        if (
            isinstance(value, list)
            and len(value) <= 32
            and all(_counts(pair, 2) is not None and len(pair) == 2 for pair in value)
        ):
            result[key] = value
    return result


def _hardware_summary(row):
    result = _number_fields(
        row,
        "observed_at_ms sample_duration_ms gfx_clock_mhz soc_clock_mhz fabric_clock_mhz "
        "memory_clock_mhz gfx_busy_percent memory_busy_percent socket_power_w power_cap_w "
        "junction_c edge_c memory_c pcie_link_gt_s pcie_link_width throttle_status",
    )
    mask = row.get("indep_throttle_status")
    if type(mask) is int and 0 <= mask < 2**64:
        result["indep_throttle_status"] = mask
    result.update(
        clock_id=row["clock_id"],
        pci_bdf=row["pci_bdf"],
        monotonic_ns=row["monotonic_ns"],
    )
    if type(row.get("kfd_scan_complete")) is bool:
        result["kfd_scan_complete"] = row["kfd_scan_complete"]
    if row.get("runtime_pm_state") in (
        "active",
        "suspending",
        "suspended",
        "resuming",
        "unsupported",
    ):
        result["runtime_pm_state"] = row["runtime_pm_state"]
    rev = row.get("metrics_revision")
    if isinstance(rev, str) and re.fullmatch(r"\d{1,3}\.\d{1,3}", rev):
        result["metrics_revision"] = rev
    result["kfd_clients"] = None
    if isinstance(row.get("kfd_clients"), list):
        result["kfd_clients"] = []
        for pid in _bounded_objects(row["kfd_clients"], 64):
            item = _number_fields(
                pid, "pid queues vram_bytes evicted_ms faults page_in page_out"
            )
            if type(pid.get("drm_scan_complete")) is bool:
                item["drm_scan_complete"] = pid["drm_scan_complete"]
            item["drm"] = []
            for client in _bounded_objects(pid.get("drm"), 256):
                data = _number_fields(client, "client_id delta_window_ns")
                for key in ("engine_ns", "engine_delta_ns"):
                    counters = client.get(key)
                    data[key] = (
                        {
                            name: n
                            for name, n in counters.items()
                            if re.fullmatch(
                                r"(?:gfx|compute|dma|sdma|dec|enc|jpeg|vpe|vcn|uvd|vce)[_-]?[0-9]{0,2}",
                                name,
                            )
                            and type(n) is int
                            and 0 <= n < 2**64
                        }
                        if isinstance(counters, dict)
                        else None
                    )
                item["drm"].append(data)
            result["kfd_clients"].append(item)
    return result


def _round_summary(row):
    result = _number_fields(
        row,
        "round round_ms observed_at_ms computed_tokens input_tokens "
        "draft_tokens accepted_tokens acceptance_rate",
    )
    result["monotonic_ns"] = (
        row["monotonic_ns"] if type(row.get("monotonic_ns")) is int else None
    )
    shape = row.get("scheduled_shape")
    if isinstance(shape, dict):
        out = _number_fields(shape, "scheduled_tokens request_count")
        if shape.get("mode") in ("prefill_or_other", "decode", "unknown"):
            out["mode"] = shape["mode"]
        for key in ("draft_widths", "tokens_per_request"):
            values = _counts(shape.get(key), 1024)
            if values is not None:
                out[key] = values
        result["scheduled_shape"] = out
    return result


def _match_hardware(row, boot_ids, devices, gpu_device):
    """Compare both clocks at scheduler completion, independent of async writer delays."""
    if gpu_device is None:
        return None, {"status": "not_requested"}
    end_ns, wall = row.get("monotonic_ns"), row.get("observed_at_ms")
    if len(boot_ids) != 1 or type(end_ns) is not int or type(wall) is not int:
        return None, {"status": "clock_or_timestamp_unavailable"}
    samples = devices.get(next(iter(boot_ids)), [])
    if not samples:
        return None, {"status": "no_sample_for_clock_and_device"}
    first = bisect_left(samples, end_ns - GPU_SKEW_NS, key=lambda point: point[0])
    nearest, distance = [], None
    status = "no_sample_in_window"
    for index in range(first, len(samples)):
        when, sample = samples[index]
        if when > end_ns + GPU_SKEW_NS:
            break
        skew_ms = (when - end_ns) / 1e6
        error_ms = sample["observed_at_ms"] - wall - skew_ms
        if abs(error_ms) > WALL_TOLERANCE_MS:
            status = "wall_clock_mismatch"
            continue
        delta = abs(when - end_ns)
        entry = sample, skew_ms, error_ms
        if distance is None or delta < distance:
            nearest, distance = [entry], delta
        elif delta == distance and entry not in nearest:
            nearest.append(entry)
    if len(nearest) == 1:
        sample, skew_ms, error_ms = nearest[0]
        return sample, {
            "status": "matched",
            "skew_ms": skew_ms,
            "wall_disagreement_ms": error_ms,
        }
    return None, {"status": "ambiguous_nearest_sample" if nearest else status}


TRANSITION_WINDOW = 12


def _transition_side(rows, index, step):
    """Require contiguous, measured B7 single-request rounds on each side independently."""
    selected = []
    gap = None
    for offset in range(TRANSITION_WINDOW):
        position = index + step * offset
        if not 0 <= position < len(rows):
            gap = "capture_boundary"
            break
        r = rows[position]
        if offset and r["round"] != selected[-1]["round"] + step:
            gap = "missing_round"
            break
        shape = r.get("scheduled_shape", {})
        if not (
            shape.get("mode") == "decode"
            and shape.get("request_count") == 1
            and shape.get("scheduled_tokens") == 8
            and shape.get("draft_widths") == [7]
        ):
            gap = "different_or_unknown_shape"
            break
        main = r.get("main_thread_round")
        gpu = r.get("gpu_round") or {}
        if (
            main is None
            or r.get("round_ms") is None
            or gpu.get("gpu_elapsed_ms") is None
            or gpu.get("success") is False
            or gpu.get("stream_match") is False
        ):
            gap = "incomplete_timing"
            break
        if selected:
            earlier, later = (r, selected[-1]) if step == -1 else (selected[-1], r)
            if (
                earlier["main_thread_round"]["end_ns"]
                != later["main_thread_round"]["start_ns"]
            ):
                gap = "noncontiguous_execution"
                break
        selected.append(r)
    return {
        "rounds_observed": len(selected),
        "round_range": sorted([selected[0]["round"], selected[-1]["round"]])
        if selected
        else None,
        "gap": gap,
        "median_round_ms": median(r["round_ms"] for r in selected)
        if gap is None
        else None,
        "median_gpu_ms": median(r["gpu_round"]["gpu_elapsed_ms"] for r in selected)
        if gap is None
        else None,
    }


def _transition_windows(output):
    lifecycles = defaultdict(list)
    for row in output:
        lifecycles[(row["trace_id"], row["pid"])].append(row)
    transitions = []
    for rows in lifecycles.values():
        ends = [r.get("monotonic_ns") for r in rows]
        ordered = all(type(t) is int for t in ends) and all(
            a < b for a, b in pairwise(ends)
        )
        for owner in rows:
            transfers = owner.get("transfers", ())
            submits = [
                e
                for e in transfers
                if e["stage"] == "gpu_submit" and e.get("direction") == "store"
            ]
            completed = {
                e.get("job_id"): e
                for e in transfers
                if e["stage"] == "gpu_complete" and e.get("direction") == "store"
            }
            events = submits + list(owner.get("sync_waits", ()))
            for job_id, e in completed.items():
                if not any(s.get("job_id") == job_id for s in submits):
                    events.append(e)
            for e in events:
                summary = {
                    "trace_id": owner["trace_id"],
                    "pid": owner["pid"],
                    "owner_round": owner["round"],
                    "event": e,
                    "before": None,
                    "after": None,
                    "excluded_overlapping_rounds": [],
                    "gap": None,
                }
                transitions.append(summary)
                if e["stage"] == "gpu_complete":
                    summary["gap"] = "missing_store_submit"
                    continue
                if e["stage"] == "gpu_submit":
                    summary["transfer_completion"] = completed.get(e.get("job_id"))
                if not ordered:
                    summary["gap"] = "missing_or_ambiguous_round_timestamps"
                    continue
                first = bisect_right(ends, e["start_ns"])
                after = bisect_right(ends, e["end_ns"])
                if after < len(rows):
                    main = rows[after].get("main_thread_round")
                    if main is None:
                        summary["gap"] = "missing_transition_interval"
                        continue
                    if main["start_ns"] < e["end_ns"]:
                        after += 1
                region = rows[max(0, first - 1) : min(len(rows), after + 1)]
                if any(b["round"] != a["round"] + 1 for a, b in pairwise(region)):
                    summary["gap"] = "missing_round_at_transition"
                    continue
                summary["excluded_overlapping_rounds"] = [
                    r["round"] for r in rows[first:after]
                ]
                summary["before"] = _transition_side(rows, first - 1, -1)
                summary["after"] = _transition_side(rows, after, 1)
    return transitions


def _decode_timing_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        shape = row.get("scheduled_shape", {})
        if shape.get("mode") == "decode":
            key = (
                row["trace_id"],
                row["pid"],
                shape.get("request_count"),
                tuple(shape.get("tokens_per_request", ())),
                tuple(shape.get("draft_widths", ())),
            )
            groups[key].append(row)
    result = []
    for (trace, pid, count, tokens, widths), group in groups.items():
        measured = [row for row in group if row.get("round_ms") is not None]
        gpu = [
            row["gpu_round"]
            for row in measured
            if row.get("gpu_round")
            and row["gpu_round"].get("success") is True
            and row["gpu_round"].get("stream_match") is True
            and row["gpu_round"].get("gpu_elapsed_ms") is not None
        ]
        cpu = [event["thread_cpu_ms"] for event in gpu if "thread_cpu_ms" in event]
        longest = max(measured, key=lambda row: row["round_ms"], default={})
        result.append(
            {
                "trace_id": trace,
                "pid": pid,
                "request_count": count,
                "tokens_per_request": tokens,
                "draft_widths": widths,
                "rounds": len(group),
                "wall_samples": len(measured),
                "median_wall_ms": median(row["round_ms"] for row in measured)
                if measured
                else None,
                "gpu_samples": len(gpu),
                "median_gpu_ms": median(event["gpu_elapsed_ms"] for event in gpu)
                if gpu
                else None,
                "submit_cpu_samples": len(cpu),
                "median_submit_cpu_ms": median(cpu) if cpu else None,
                "longest_round": longest.get("round"),
                "longest_wall_ms": longest.get("round_ms"),
            }
        )
    return result


def _eviction_windows(rows, samples):
    # A PID alone can be recycled. Require a common DRM client on both reads.
    def counters(sample):
        return {
            client["pid"]: (
                client["evicted_ms"],
                {d["client_id"] for d in client["drm"] if "client_id" in d},
            )
            for client in (sample["kfd_clients"] or [])
            if "pid" in client and "evicted_ms" in client
        }

    matched = defaultdict(list)
    for row in rows:
        index = row["hardware"].get("sample_index")
        if index is not None and row.get("main_thread_round"):
            matched[samples[index]["clock_id"]].append(row)
    windows = []
    ordered = sorted(samples, key=lambda s: (s["clock_id"], s["monotonic_ns"]))
    for before, after in pairwise(ordered):
        start, end = before["monotonic_ns"], after["monotonic_ns"]
        if (
            before["clock_id"] != after["clock_id"]
            or not 0 < end - start <= 2 * GPU_SKEW_NS
            or abs(
                after["observed_at_ms"] - before["observed_at_ms"] - (end - start) / 1e6
            )
            > WALL_TOLERANCE_MS
        ):
            continue
        old = counters(before)
        for pid, (current, clients) in counters(after).items():
            if (
                pid not in old
                or current <= old[pid][0]
                or not clients.intersection(old[pid][1])
            ):
                continue
            overlap = [
                r
                for r in matched[after["clock_id"]]
                if r["main_thread_round"]["start_ns"] < end
                and r["main_thread_round"]["end_ns"] > start
            ]
            if overlap:

                def elapsed_ns(row):
                    span = row["main_thread_round"]
                    return span["end_ns"] - span["start_ns"]

                longest = max(overlap, key=elapsed_ns)
                windows.append(
                    {
                        "host_pid": pid,
                        "delta_evicted_ms": current - old[pid][0],
                        "sample_start_ns": start,
                        "sample_end_ns": end,
                        "overlapping_rounds": len(overlap),
                        "longest_round": longest["round"],
                        "longest_round_trace_id": longest["trace_id"],
                        "longest_round_wall_ms": elapsed_ns(longest) / 1e6,
                    }
                )
    return windows


def analyze_decode(rounds, events, request_id, gpu=(), *, gpu_device=None):
    grouped = defaultdict(list)
    for row in rounds:
        if (
            row.get("request_id") == request_id
            and type(row.get("round")) is int
            and 0 < row["round"] <= MAX_SAFE_NUMBER
        ):
            trace = row.get("cache_trace_id")
            trace = (
                trace if isinstance(trace, str) and CYCLE_ID.fullmatch(trace) else None
            )
            pid = (
                row.get("pid")
                if type(row.get("pid")) is int and 0 < row["pid"] < 2**32
                else None
            )
            group = grouped[(trace, pid, row["round"])]
            if row not in group:
                group.append(row)
    lifecycles = {(trace, pid) for trace, pid, _ in grouped}
    indexed, clocks, syncs = defaultdict(list), defaultdict(set), defaultdict(list)
    seen = set()
    invalid_events = 0
    for event in events:
        life = (event.get("trace_id"), event.get("pid"))
        if (
            not isinstance(life[0], str)
            or type(life[1]) is not int
            or life not in lifecycles
        ):
            continue
        if not _valid_event(event):
            invalid_events += 1
            continue
        if _digest_field(event.get("clock_id")):
            clocks[life].add(event["clock_id"])
        stage = event["stage"]
        if stage not in DECODE_STAGES:
            continue
        owner = event.get("request_id")
        # Older transition fences capture the scheduler's exact active owner at
        # emission, even though the span has no explicit owner at its root.
        if (
            stage == "decode_sync_wait"
            and owner is None
            and isinstance(event.get("active"), dict)
        ):
            active = event["active"]
            if (
                _digest_field(active.get("request_id")) is not None
                and type(active.get("round")) is int
            ):
                event = {
                    **event,
                    "request_id": active["request_id"],
                    "round": active["round"],
                    "_active_sync": True,
                }
                owner = event["request_id"]
        if owner == request_id and type(event.get("round")) is int:
            dest = indexed[(*life, event["round"])]
        elif (
            stage == "decode_sync_wait" and owner is None and event.get("round") is None
        ):
            dest = syncs[life]
        else:
            continue
        # Rotations supplied twice must not fabricate duplicate timings. A same-sequence
        # conflict survives as ambiguous evidence rather than silently picking a writer.
        identity = (life, event["sequence"], json.dumps(event, sort_keys=True))
        if identity not in seen:
            seen.add(identity)
            dest.append(event)

    devices = defaultdict(list)
    for row in gpu:
        if (
            row.get("pci_bdf") == gpu_device
            and _digest_field(row.get("clock_id"))
            and type(row.get("monotonic_ns")) is int
            and type(row.get("observed_at_ms")) is int
            and 0 <= row["observed_at_ms"] <= MAX_SAFE_NUMBER
        ):
            devices[row["clock_id"]].append(
                (row["monotonic_ns"], _hardware_summary(row))
            )
    for samples in devices.values():
        samples.sort(key=lambda point: point[0])

    output, matched_samples, sample_indices = [], [], {}
    hardware_counts, stage_counts = Counter(), Counter()
    for (trace, pid, ordinal), candidates in sorted(
        grouped.items(),
        key=lambda item: (item[0][0] or "", item[0][1] or 0, item[0][2]),
    ):
        life = (trace, pid)
        out = {"trace_id": trace, "pid": pid, "round": ordinal, "gaps": []}
        output.append(out)
        if len(candidates) > 1:
            out["gaps"].append("conflicting_round_records")
            out["hardware"] = {"status": "conflicting_round_records"}
            hardware_counts["conflicting_round_records"] += 1
            continue
        row = candidates[0]
        out.update(_round_summary(row))
        if None in life:
            out["gaps"].append("missing_round_lifecycle")
        stages = defaultdict(list)
        if len(clocks[life]) > 1:
            out["gaps"].append("conflicting_lifecycle_clocks")
        else:
            for event in indexed[(*life, ordinal)]:
                stages[event["stage"]].append(event)
        for stage in ("main_thread_round", "gpu_round", "round_execution_path"):
            matching = stages[stage]
            out[stage] = None
            if len(matching) == 1:
                out[stage] = _event_summary(matching[0])
                stage_counts[stage] += 1
            elif not matching and stage == "round_execution_path":
                out["gaps"].append("no_path_sample_on_this_round")
            else:
                out["gaps"].append(
                    ("missing_" if not matching else "ambiguous_") + stage
                )
        out["transfers"] = [
            _event_summary(e)
            for name in ("gpu_submit", "gpu_complete", "gpu_wait")
            for e in stages[name]
        ]
        out["sync_waits"] = [
            {
                **_event_summary(e),
                "join": "active_round_context"
                if e.get("_active_sync")
                else "round_identity",
            }
            for e in stages["decode_sync_wait"]
        ]
        main = out["main_thread_round"]
        if main:
            for e in syncs[life]:
                if (
                    main.get("thread_id") is not None
                    and main["thread_id"] == e.get("thread_id")
                    and main["start_ns"]
                    <= e["start_ns"]
                    <= e["end_ns"]
                    <= main["end_ns"]
                ):
                    out["sync_waits"].append(
                        {**_event_summary(e), "join": "within_main_thread_interval"}
                    )
        sample, hardware = _match_hardware(row, clocks[life], devices, gpu_device)
        if sample:
            identity = (sample["clock_id"], sample["monotonic_ns"])
            if identity not in sample_indices:
                sample_indices[identity] = len(matched_samples)
                matched_samples.append(sample)
            hardware["sample_index"] = sample_indices[identity]
        out["hardware"] = hardware
        hardware_counts[hardware["status"]] += 1
    ordinals = defaultdict(list)
    for trace, pid, ordinal in grouped:
        ordinals[trace, pid].append(ordinal)
    missing = sum(
        max(values) - min(values) + 1 - len(values) for values in ordinals.values()
    )
    return {
        "schema": "urn:coherence:decode-request-timeline:v1",
        "request_id": request_id,
        "rounds": output,
        "gpu_samples": matched_samples,
        "decode_timing_summary": _decode_timing_summary(output),
        "kfd_eviction_windows": _eviction_windows(output, matched_samples),
        "transitions": _transition_windows(output),
        "coverage": {
            "round_records": len(output),
            "transition_window_rounds": TRANSITION_WINDOW,
            "distinct_lifecycles": len(lifecycles),
            "missing_intermediate_ordinals": missing,
            "request_evidence": "retained_rounds" if output else "no_matching_rounds",
            "stage_matches": dict(stage_counts),
            "hardware_status": dict(hardware_counts),
            "invalid_lifecycle_events": invalid_events,
            "max_gpu_skew_ms": GPU_SKEW_NS / 1e6,
            "max_wall_disagreement_ms": WALL_TOLERANCE_MS,
        },
        "interpretation": "gpu_round.gpu_elapsed_ms measures the stream marker span; gpu_round.thread_cpu_ms "
        "measures host thread CPU during submission. Transfers belong to their originating round. "
        "Hardware samples describe a point in time. Open KFD queues and allocated VRAM identify "
        "clients; their presence alone cannot establish GPU execution or contention. An unsampled "
        "execution path has no graph or block attribution. KFD eviction deltas cover hardware sampling "
        "intervals and identify the host PID whose counter increased. Overlap alone does not identify "
        "the eviction trigger or attribute the full delta to one round.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round-log", type=Path, action="append")
    parser.add_argument("--cache-log", type=Path, action="append", required=True)
    parser.add_argument(
        "--pi-lineage-log",
        type=Path,
        action="append",
        help="optional Pi prefix-lineage JSONL files, joined by streamed response identity",
    )
    parser.add_argument(
        "--pi-tool-cycle-log",
        type=Path,
        action="append",
        help="optional Pi tool-cycle JSONL files, joined by response or physical HTTP attempt identity",
    )
    parser.add_argument("--health", type=Path, action="append")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--decode-request-id",
        help="Internal request SHA-256 for every retained scheduler round",
    )
    parser.add_argument(
        "--gpu-log",
        type=Path,
        action="append",
        help="Host GPU sample JSONL, including rotations",
    )
    parser.add_argument(
        "--gpu-device", help="Exact host PCI address matching the serving GPU"
    )
    mode.add_argument(
        "--request-id",
        help="Hashed HTTP, external, internal or client-attempt ID for first-output analysis",
    )
    parser.add_argument("--threshold-ms", type=float, default=65)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.threshold_ms <= 0:
        parser.error("threshold must be positive")
    if (args.gpu_log or args.gpu_device) and not (
        args.decode_request_id
        and args.gpu_log
        and args.gpu_device
        and PCI_BDF.fullmatch(args.gpu_device)
    ):
        parser.error(
            "--gpu-log requires --decode-request-id and a valid --gpu-device PCI address"
        )
    if args.decode_request_id:
        if not (HEX_ID.fullmatch(args.decode_request_id) and args.round_log):
            parser.error(
                "--decode-request-id requires a lowercase SHA-256 digest and --round-log"
            )
        if args.pi_lineage_log or args.pi_tool_cycle_log:
            parser.error("Pi lineage and tool cycle logs require --request-id")
        rounds, bad_rounds = read_records(
            args.round_log,
            ROUND_SCHEMA,
            keep=lambda row: row.get("request_id") == args.decode_request_id,
        )
        lives = {
            (r.get("cache_trace_id"), r.get("pid"))
            for r in rounds
            if isinstance(r.get("cache_trace_id"), str) and type(r.get("pid")) is int
        }
        events, bad_events = read_records(
            args.cache_log,
            SCHEMA,
            keep=lambda row: (
                isinstance(row.get("trace_id"), str)
                and type(row.get("pid")) is int
                and (row["trace_id"], row["pid"]) in lives
            ),
        )
        times = [
            r["monotonic_ns"] for r in rounds if type(r.get("monotonic_ns")) is int
        ]
        low, high = (
            (min(times) - GPU_SKEW_NS, max(times) + GPU_SKEW_NS) if times else (0, -1)
        )
        # Preserve the first valid observation for each relevant boot even
        # outside this time window, to distinguish old samples from a wrong host.
        boot_ids = {_digest_field(row.get("clock_id")) for row in events} - {None}
        observed_boots = set()

        def keep_gpu(row):
            boot = _digest_field(row.get("clock_id"))
            if (
                row.get("pci_bdf") != args.gpu_device
                or boot not in boot_ids
                or type(row.get("monotonic_ns")) is not int
                or type(row.get("observed_at_ms")) is not int
                or not 0 <= row["observed_at_ms"] <= MAX_SAFE_NUMBER
            ):
                return False
            first = boot not in observed_boots
            observed_boots.add(boot)
            return first or low <= row["monotonic_ns"] <= high

        gpu, bad_gpu = read_records(args.gpu_log or [], GPU_SCHEMA, keep=keep_gpu)
        result = analyze_decode(
            rounds, events, args.decode_request_id, gpu, gpu_device=args.gpu_device
        )
        result["coverage"]["invalid_records"] = bad_rounds + bad_events + bad_gpu
    else:
        events, bad_events = read_records(args.cache_log, SCHEMA)
    health_rows = [json.loads(path.read_text()) for path in args.health or []]
    if args.request_id:
        if not HEX_ID.fullmatch(args.request_id):
            parser.error("request ID must be a lowercase SHA-256 digest")
        pi_rows, bad_pi = read_records(args.pi_lineage_log or [], PI_LINEAGE_SCHEMA)
        result = analyze_request(
            events,
            args.request_id,
            health_rows,
            invalid_records=bad_events,
            pi_lineage=pi_rows,
            invalid_pi_records=bad_pi,
        )
        if args.pi_tool_cycle_log:
            cycles, bad_cycles = read_records(
                args.pi_tool_cycle_log, PI_TOOL_CYCLE_SCHEMA
            )
            external = {
                value
                for row in result["timeline"]
                if (value := _digest_field(row.get("external_request_id")))
            }
            attempts = {
                value
                for row in result["timeline"]
                if (value := _digest_field(row.get("client_attempt_id")))
            }
            result["client_tool_cycles"] = analyze_pi_tool_cycles(
                cycles, args.request_id, external, attempts, invalid_records=bad_cycles
            )
    elif not args.decode_request_id:
        if args.pi_lineage_log:
            parser.error("--pi-lineage-log requires --request-id")
        if args.pi_tool_cycle_log:
            parser.error("--pi-tool-cycle-log requires --request-id")
        if not args.round_log:
            parser.error("--round-log is required unless --request-id is supplied")
        rounds, bad_rounds = read_records(args.round_log, ROUND_SCHEMA)
        health = health_rows[0] if len(health_rows) == 1 else health_rows or None
        result = analyze(rounds, events, health, threshold_ms=args.threshold_ms)
        result["coverage"]["invalid_records"] = bad_rounds + bad_events
    text = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
