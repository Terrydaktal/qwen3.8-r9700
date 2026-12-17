"""Persist exact DFlash response ends through the existing tiered block store.

The physical block format is unchanged. A domain-separated endpoint hash names
the partial attention block and canonical GDN/conv block for each group. Older
readers safely miss these keys. Publication verifies the complete dependency set
before retiring the preceding durable head.
"""

import hashlib
import json
from contextlib import contextmanager
from copy import copy
from itertools import islice
from time import perf_counter_ns

SCHEMA = "urn:coherence:response-end:v1"


def fingerprint(request, count, hash_size):
    from qwen_radiance_response_end import prefix_identity

    identity = prefix_identity(request, count, hash_size)
    if identity is None:
        return None
    salt, parent, tail = identity
    data = [
        SCHEMA,
        count,
        hash_size,
        salt,
        bytes(parent).hex() if parent else None,
        tail,
    ]
    return hashlib.sha256(json.dumps(data, separators=(",", ":")).encode()).hexdigest()


def endpoint_key(endpoint, group_idx):
    from vllm.v1.kv_offload.base import make_offload_key

    return make_offload_key(bytes.fromhex(endpoint["prefix_sha256"]), group_idx)


def endpoint_rejection_reason(status, endpoint):
    """Same compatibility checks, with a content-free reason for every miss."""
    if endpoint is None:
        return "no_endpoint"
    if not isinstance(endpoint, dict):
        return "invalid_endpoint_metadata"
    if endpoint.get("schema") != SCHEMA:
        return "endpoint_schema_mismatch"
    count, block = endpoint.get("tokens"), endpoint.get("block_size")
    if type(count) is not int:
        return "invalid_endpoint_token_count"
    if type(block) is not int or block <= 0:
        return "invalid_endpoint_block_size"
    if count <= status.num_locally_computed_tokens:
        return "endpoint_not_ahead"
    if count >= status.req.num_prompt_tokens:
        return "prompt_does_not_extend_endpoint"
    if count % block == 0:
        return "aligned_endpoint"
    if status.config.blocks_per_chunk != 1:
        return "unsupported_blocks_per_chunk"
    if endpoint.get("hash_size") != status.config.tokens_per_hash:
        return "hash_block_size_mismatch"
    if endpoint.get("groups") != len(status.config.kv_group_configs):
        return "cache_group_count_mismatch"
    if any(g.tokens_per_block != block for g in status.config.kv_group_configs):
        return "cache_group_block_size_mismatch"
    actual = fingerprint(status.req, count, status.config.tokens_per_hash)
    if actual is None:
        return "prefix_identity_unavailable"
    if actual != endpoint.get("prefix_sha256"):
        return "prefix_identity_changed"
    return None


def compatible_endpoint(status, endpoint):
    """Corrupt, stale or differently shaped metadata is always a cache miss."""
    return endpoint_rejection_reason(status, endpoint) is None


def endpoint_dependencies(status, endpoint):
    """All ordinary prefix/window blocks plus one endpoint block per group."""
    count, block = endpoint["tokens"], endpoint["block_size"]
    full = count // block
    result, changing = [], []
    for group, state in zip(
        status.config.kv_group_configs, status.group_states, strict=True
    ):
        window = group.sliding_window_size_in_chunks
        if group.requires_cow_source:
            prefix = []
        elif window is None:
            prefix = state.offload_keys[:full]
        else:
            # A partial final block can require one additional physical page.
            prefix = state.offload_keys[max(0, full - window) : full]
            changing.extend(prefix)
        result.extend(prefix)
        key = endpoint_key(endpoint, group.group_idx)
        result.append(key)
        changing.append(key)
    return result, changing


def store_response_ends(scheduler, output):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        GPULoadStoreSpec,
        TransferJob,
        TransferJobStatus,
    )

    jobs = {}
    for rid in output.finished_req_ids:
        status = scheduler._req_status.get(rid)
        capture = getattr(status.req, "qwen_response_end", None) if status else None
        if capture is None:
            continue
        count = capture["tokens"]
        groups = status.config.kv_group_configs
        block = groups[0].tokens_per_block
        if (
            count % block == 0
            or status.config.blocks_per_chunk != 1
            or any(g.tokens_per_block != block for g in groups)
        ):
            continue
        endpoint = {
            "schema": SCHEMA,
            "tokens": count,
            "block_size": block,
            "hash_size": status.config.tokens_per_hash,
            "groups": len(groups),
            "prefix_sha256": fingerprint(
                status.req, count, status.config.tokens_per_hash
            ),
        }
        if endpoint["prefix_sha256"] is None:
            continue
        keys = [endpoint_key(endpoint, g.group_idx) for g in groups]
        prepared = scheduler.manager.prepare_store(keys, status.req_context)
        if prepared is None:
            continue
        # Set classification before store completion reaches the secondary tier:
        # partial attention pages belong to the bounded RAM tail, not immutable
        # full-prefix storage written after every tool call.
        for tier in getattr(scheduler.manager, "secondary_tiers", ()):
            if hasattr(tier, "set_response_end_head"):
                tier.set_response_end_head(status, endpoint)
        if not prepared.keys_to_store:
            continue
        by_key = {key: i for i, key in enumerate(keys)}
        selected = [by_key[key] for key in prepared.keys_to_store]
        sources = [capture["block_ids"][i] for i in selected]
        sizes, indices = [0] * len(groups), [0] * len(groups)
        for i in selected:
            sizes[i], indices[i] = 1, count // block
        job_id = scheduler._generate_job_id()
        status.transfer_jobs.add(job_id)
        for bid in sources:
            scheduler._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)
        scheduler._jobs[job_id] = TransferJobStatus(
            req_id=rid,
            pending_count=status.config.num_workers,
            keys=set(prepared.keys_to_store),
            is_store=True,
            fenced_block_ids=sources,
        )
        jobs[job_id] = TransferJob(
            req_id=rid,
            src_spec=GPULoadStoreSpec(
                sources, group_sizes=sizes, block_indices=indices
            ),
            dst_spec=prepared.store_spec,
        )
    return jobs


def lookup_response_end(scheduler, status):
    """Return (handled, hit); None hit means a verified endpoint is loading."""
    from qwen_radiance_response_end import record_response_end_decision
    from vllm.v1.kv_offload.base import LookupResult

    found_tier = False
    for index, tier in enumerate(getattr(scheduler.manager, "secondary_tiers", ())):
        if not hasattr(tier, "response_end_head"):
            continue
        found_tier = True
        endpoint = tier.response_end_head(status.req_context)
        reason = endpoint_rejection_reason(status, endpoint)
        details = {"tier_index": index}
        if isinstance(endpoint, dict):
            details["endpoint_tokens"] = endpoint.get("tokens")
            details["hash_size"] = endpoint.get("hash_size")
        if reason:
            record_response_end_decision(
                status.req, "offload_endpoint", "rejected", reason, **details
            )
            continue
        count = endpoint["tokens"]
        keys, _ = endpoint_dependencies(status, endpoint)
        pending, missing = 0, 0
        for key in keys:
            found = scheduler.manager.lookup(key, status.req_context)
            missing += found is LookupResult.MISS
            pending += found in (LookupResult.HIT_PENDING, LookupResult.RETRY)
        details.update(
            dependency_count=len(keys),
            missing_dependencies=missing,
            pending_dependencies=pending,
        )
        if missing:
            record_response_end_decision(
                status.req,
                "offload_endpoint",
                "rejected",
                "missing_dependencies",
                **details,
            )
            continue
        if pending:
            record_response_end_decision(
                status.req,
                "offload_endpoint",
                "loading",
                "pending_dependencies",
                **details,
            )
            return True, None
        status.req.qwen_response_end_lookup = endpoint
        status.partial_tail_boundary = count
        record_response_end_decision(
            status.req,
            "offload_endpoint",
            "hit",
            "matching_endpoint",
            cached_tokens=count,
            **details,
        )
        return True, count - status.num_locally_computed_tokens
    if not found_tier:
        record_response_end_decision(
            status.req, "offload_endpoint", "rejected", "no_endpoint_tier"
        )
    return False, None


class CachePreviewEvents:
    """The scratch lookup must not emit regular request events."""

    def record_lookup(self, *_args):
        pass

    record_partial_lookup = record_lookup


class CachePreviewStorage:
    """Read-only inputs for the existing offload scheduler lookup."""

    def __init__(self, primary, disk, ram, endpoint):
        self.primary = primary
        self.disk = disk
        self.ram = ram
        self.endpoint = endpoint
        self.secondary_tiers = (self,)
        self.consult_disk = True
        self.saw_disk_only_hit = False

    def response_end_head(self, _context):
        return self.endpoint

    def lookup(self, key, _context):
        from qwen_radiance_chat_tier import object_key
        from vllm.v1.kv_offload.base import LookupResult

        block = self.primary._policy.get(key) if self.primary is not None else None
        if block is not None:
            return LookupResult.HIT if block.is_ready else LookupResult.HIT_PENDING
        name = object_key(key)
        if name in self.ram:
            return LookupResult.HIT
        if self.consult_disk and name in self.disk:
            self.saw_disk_only_hit = True
            return LookupResult.HIT
        return LookupResult.MISS

    def can_stage(self, request):
        """Prove possible promotions cannot displace a key this request can use."""
        from vllm.v1.kv_offload.base import get_offload_block_hash
        from vllm.v1.kv_offload.cpu.policies.lru import LRUCachePolicy

        hashes = {bytes(value).hex() for value in request.block_hashes}
        if isinstance(self.endpoint, dict):
            digest = self.endpoint.get("prefix_sha256")
            if isinstance(digest, str):
                hashes.add(digest)
        # Include possible asynchronous speculative lookups as well as the
        # final dependencies. Promotion capacity cannot depend on I/O order.
        possible = sum(
            name.partition("-")[2].removesuffix(".qkv") in hashes
            for name in self.ram | self.disk
        )
        evictions = possible - self.primary._get_num_free_blocks()
        if evictions <= 0:
            return True
        policy = self.primary._policy
        if not isinstance(policy, LRUCachePolicy):
            return False
        oldest = tuple(islice(policy.evictable_blocks, evictions))
        return len(oldest) == evictions and all(
            bytes(get_offload_block_hash(key)).hex() not in hashes for key in oldest
        )


def _preview_offload(connector, request, local, view):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        RequestOffloadState,
        _create_req_context,
    )
    from vllm.v1.kv_offload.base import RequestOffloadingContext

    # Reset the per-request endpoint selected by the preceding scratch pass.
    request = copy(request)
    scratch = copy(connector)
    scratch.manager = view
    scratch._events_tracker = CachePreviewEvents()
    status = RequestOffloadState(
        config=scratch.config,
        req=request,
        req_context=_create_req_context(request),
        offloading_context=RequestOffloadingContext(),
        num_locally_computed_tokens=local,
    )
    status.update_offload_keys()
    return scratch._lookup(status)


@contextmanager
def _preview_stage(timings, stage):
    started = perf_counter_ns()
    try:
        yield
    finally:
        timings[stage] = round((perf_counter_ns() - started) / 1e6, 3)


def check_cache_reuse(core, tokens, salt, params):
    """Inspect one settled request's scheduling decision without adding the request."""
    timings = {}
    with _preview_stage(timings, "engine_total"):
        try:
            result = _check_cache_reuse(core, tokens, salt, params, timings)
        except Exception:  # noqa: BLE001 - private check details never leave the engine.
            result = {"status": "unchecked", "reason": "cache_state_unavailable"}
    return {**result, "_timings_ms": timings}


def _check_cache_reuse(core, tokens, salt, params, timings):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    scheduler = core.scheduler
    if scheduler.requests or scheduler.pending_switch is not None:
        return {"status": "unchecked", "reason": "scheduler_busy"}
    with _preview_stage(timings, "block_hashes"):
        request = Request(
            request_id="qwen-cache-preview",
            prompt_token_ids=tokens,
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            cache_salt=salt,
            block_hasher=core.request_block_hasher,
        )
    request.kv_transfer_params = params
    request.qwen_cache_preview = True
    result = _preview_combined(scheduler, request, tokens, params, timings)
    if result.get("status") == "checked":
        # Scratch lookup from offset zero, excluding both parked GPU banks
        # and the RAM-only tail. Never infer disk coverage from a mixed hit.
        try:
            connector = scheduler.connector.connector_scheduler
            manager = connector.manager
            if (
                not connector._req_status
                and not manager._jobs
                and not manager._pending_load_submissions
                and not request.skip_reading_prefix_cache
            ):
                (tier,) = manager.secondary_tiers
                endpoint, _, disk = tier.preview_contents(
                    params["qwen_chat"], durable_only=True
                )
                view = CachePreviewStorage(None, disk, set(), endpoint)
                durable = _preview_offload(connector, request, 0, view)
                if type(durable) is int and 0 <= durable < len(tokens):
                    result["disk_saved_tokens"] = durable
        except Exception:  # noqa: BLE001 - optional measurement, never disrupt the live preview
            return result
    return result


def _preview_combined(scheduler, request, tokens, params, timings):
    from qwen_radiance_fair_scheduler import bank_key

    key = bank_key(request)
    banks = scheduler.banks
    bank = banks.managers.get(key)
    if bank is None and not banks.managers and banks.active is None:
        bank = banks.initial

    local = 0
    divergent = False
    connector = scheduler.connector
    if bank is not None:
        with _preview_stage(timings, "local_lookup"):
            endpoint = getattr(bank, "qwen_response_end", None)
            if endpoint is not None and scheduler.response_end_enabled:
                local = endpoint.preview_tokens(request)
                if local:
                    return _checked_preview(len(tokens), local, False)
            # vLLM's default incremental report mode does not emit events.
            if connector is not None and connector.supports_divergent_local_hybrid_hits:
                _, local, _, divergent = bank.get_computed_blocks_for_connector(request)
            else:
                _, local, _ = bank.get_computed_blocks(request)
    if connector is None:
        return _checked_preview(len(tokens), local, False)

    offload = connector.connector_scheduler
    manager = offload.manager
    tiers = manager.secondary_tiers
    if len(tiers) != 1 or not hasattr(tiers[0], "preview_contents"):
        return {"status": "unchecked", "reason": "unsupported_cache_tiers"}
    if offload._req_status or manager._jobs or manager._pending_load_submissions:
        return {"status": "unchecked", "reason": "cache_transfer_pending"}
    if request.skip_reading_prefix_cache:
        return _checked_preview(len(tokens), local, False)

    with _preview_stage(timings, "snapshot_inventory"):
        endpoint, ram, disk = tiers[0].preview_contents(params["qwen_chat"])
    view = CachePreviewStorage(manager.primary_tier, disk, ram, endpoint)
    local_aligned = local - local % scheduler.block_size
    with _preview_stage(timings, "offload_lookup"):
        hit = _preview_offload(offload, request, local_aligned, view)
    if hit is None:
        return {"status": "unchecked", "reason": "cache_transfer_pending"}
    with _preview_stage(timings, "promotion_capacity"):
        if not view.can_stage(request):
            return {"status": "unchecked", "reason": "promotion_capacity_unverified"}
    if hit <= local - local_aligned:
        if divergent:
            with _preview_stage(timings, "local_fallback"):
                _, local, _ = bank.get_computed_blocks(request)
        return _checked_preview(len(tokens), local, False)
    if not view.saw_disk_only_hit:
        # Every lookup returned the same result it would without the disk tier.
        return _checked_preview(len(tokens), local_aligned + hit, False)
    view.consult_disk = False
    with _preview_stage(timings, "without_disk_lookup"):
        without_disk = _preview_offload(offload, request, local_aligned, view)
    if without_disk is None:
        return {"status": "unchecked", "reason": "cache_transfer_pending"}
    return _checked_preview(len(tokens), local_aligned + hit, without_disk < hit)


def _checked_preview(total, matched, disk_restore_pending):
    if not 0 <= matched < total:
        return {"status": "unchecked", "reason": "invalid_cache_boundary"}
    return {
        "status": "checked",
        "matched_tokens": matched,
        "total_tokens": total,
        "disk_restore_pending": disk_restore_pending,
    }
