"""Refresh the chat-storage ABI and launcher hashes after reviewing source edits."""

import hashlib
import json
import re
from pathlib import Path

from patch_draft_head_initialization import POSTIMAGE as DRAFT_POSTIMAGE
from patch_draft_head_initialization import PREIMAGE as DRAFT_PREIMAGE
from patch_draft_head_initialization import UPSTREAM as DRAFT_UPSTREAM
from patch_gdn_extreme_decay import LIBRARY_SHA256, PREIMAGE, SOURCE_SHA256

ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


manifest = json.loads((ROOT / "experiments/radiance-public/snapshot-abi.json").read_text())
profile = json.loads((BASE / "runtime-radiance-1.0.16.json").read_text())
prior_path = BASE / "snapshot-abi-chat-cache-v1.json"
prior = json.loads(prior_path.read_text()) if prior_path.exists() else {}
manifest["schema"] = "qwen-radiance-durable-hybrid-snapshot-abi-v4"
patch_sha = sha(BASE / "patch_streaming_snapshot.py")
manifest["runtime"] = {
    "image": profile["image"],
    "image_digest": profile["image_digest"],
    "image_id": profile["image_id"],
    "source_commit": profile["source_commit"],
    "package_versions": profile["package_versions"],
    "kernel_hashes": profile["kernel_hashes"],
    "kernel_environment": profile["kernel_environment"],
    "deterministic_offload_hashes": {"PYTHONHASHSEED": "0"},
    "bounded_sliding_lookup_and_settled_tail_patch": {
        "path": "patch_streaming_snapshot.py",
        "sha256": patch_sha,
    },
    "release_files": {
        name: sha(BASE / name)
        for name in (
            "bootstrap_radiance_release.py",
            "qualified_speed_release.py",
            "qualified-speed-release.json",
            "speed_candidate_worker.py",
            "runtime-radiance-1.0.16.json",
            "radiance_request_guard.py",
            "patch_verify_head_memory.py",
            "patch_dflash_sampling_rng.py",
            "patch_dflash_response_cache.py",
            "radiance_response_end.py",
            "radiance_response_offload.py",
            "patch_draft_head_initialization.py",
            "patch_gdn_initial_prefill.py",
            "patch_gdn_extreme_decay.py",
            "gdn_extreme_decay_reference.hip",
            "qwen-fixed-v22.3.jinja",
        )
    },
}
manifest["runtime"]["process_memory_policy"] = {
    "helper": "radiance_memory.py:disable_transparent_hugepages",
    "policy": "PR_SET_THP_DISABLE=1; verify PR_GET_THP_DISABLE=1",
    "scope": "backend process tree before release imports and model initialization",
    "failure_behavior": "Abort startup before importing GPU/model code if setup or verification fails.",
    "host_global_policy_changed": False,
    "per_round_calls": 0,
    "model_arithmetic_changed": False,
    "qualification": "CPU fork/exec inheritance and fail-closed startup checks; queue-stall elimination requires live evidence.",
}
manifest["runtime"]["draft_head_initialization"] = {
    "installer": "patch_draft_head_initialization.py",
    "upstream_commit": DRAFT_UPSTREAM,
    "source_preimage_sha256": DRAFT_PREIMAGE,
    "source_postimage_sha256": DRAFT_POSTIMAGE,
    "contract": (
        "Always defer INT2 draft-head packing until the real shared lm_head is passed to first use; "
        "unchanged quantizer, target arithmetic and snapshot data layout."
    ),
    "verification": (
        "CPU lifecycle and installed-source regressions; no new GPU throughput or "
        "full-model numerical qualification claimed."
    ),
}
manifest["runtime"]["qualified_speed"] = json.loads(
    (BASE / "qualified-speed-release.json").read_text()
)
if profile.get("optimized_d7"):
    manifest["runtime"]["optimized_d7"] = profile["optimized_d7"]
    for name in ("optimized-release.json", "optimized_pi_release.py"):
        manifest["runtime"]["release_files"][name] = sha(BASE / name)
    if profile["optimized_d7"].get("m1_arithmetic"):
        for name in (
            "m1_arithmetic_release.py",
            "mxfp4_fold_precision.py",
            "patch_gdn_stable_softplus.py",
            "probe_m1_arithmetic_repairs.py",
            "stock_gdn_scan_kernel.py",
        ):
            manifest["runtime"]["release_files"][name] = sha(BASE / name)
    if profile["optimized_d7"].get("attention_precision"):
        for name in profile["optimized_d7"]["attention_precision"]["sources"]:
            manifest["runtime"]["release_files"][name] = sha(BASE / name)
    if profile["optimized_d7"].get("prefill_alignment"):
        for name in profile["optimized_d7"]["prefill_alignment"]["sources"]:
            manifest["runtime"]["release_files"][name] = sha(BASE / name)
    if profile["optimized_d7"].get("target_head", {}).get("mode") in (
        "global256",
        "global512",
    ):
        manifest["runtime"]["release_files"]["radiance_verifyhead_global.py"] = sha(
            BASE / "radiance_verifyhead_global.py"
        )
rocr_path = BASE / "rocr-poll-backoff/runtime.json"
if rocr_path.exists():
    # Keep the already-qualified CPU backoff when refreshing scheduler bindings.
    manifest["runtime"]["rocr_poll_backoff"] = json.loads(rocr_path.read_text())
    manifest["runtime"]["release_files"]["rocr-poll-backoff/runtime.json"] = sha(
        rocr_path
    )
manifest["runtime"]["draft_sampling"] = {
    "installer": "patch_dflash_sampling_rng.py",
    "upstream_pr": "https://github.com/vllm-project/vllm/pull/54282",
    "upstream_commit": "fe755c88995ad468882517b6c4bdd60138d46a3a",
    "contract": (
        "independent proposal and residual Gumbel streams using a 1<<30 proposal "
        "position salt; unchanged greedy sampling, KV computation and snapshot layout"
    ),
}
prefill_math = {
    "implementation": "gdn_bounded_recurrence_extreme_decay_v1",
    "decay_span_threshold": 128,
    "source_sha256": SOURCE_SHA256,
    "binary_sha256": LIBRARY_SHA256,
}
manifest["runtime"]["gdn_prefill_correction"] = {
    **prefill_math,
    "installer": "patch_gdn_extreme_decay.py",
    "source_preimage_sha256": PREIMAGE,
    "host_gpu_synchronization": False,
}
manifest["runtime"]["chat_storage"] = {
    "format": "qwen-chat-cache-v1",
    "tier": "qwen_chat_fs",
    "modules": {
        p.name: sha(p)
        for p in (
            ROOT / "src/qwen_r9700_lab/chat_scheduling.py",
            ROOT / "src/qwen_r9700_lab/radiance_cache.py",
            ROOT / "src/qwen_r9700_lab/radiance_memory.py",
            ROOT / "src/qwen_r9700_lab/radiance_cache_telemetry.py",
            ROOT / "src/qwen_r9700_lab/radiance_request_timeline.py",
            ROOT / "src/qwen_r9700_lab/radiance_prefix_lineage.py",
            ROOT / "src/qwen_r9700_lab/radiance_prefix_runtime.py",
            ROOT / "src/qwen_r9700_lab/radiance_token_continuation.py",
            ROOT / "src/qwen_r9700_lab/radiance_token_continuation_runtime.py",
            ROOT / "src/qwen_r9700_lab/radiance_pinned_memory.py",
            ROOT / "src/qwen_r9700_lab/radiance_kfd_trace.py",
            BASE / "radiance_chat_tier.py",
            BASE / "radiance_fair_scheduler.py",
            BASE / "patch_chat_snapshot.py",
            ROOT / "src/qwen_r9700_lab/radiance_admission.py",
        )
    },
}
manifest["runtime"]["response_end_reuse"] = {
    "schema": "urn:coherence:response-end:v1",
    "scope": "synchronous V2 DFlash; token-only TP1; full/sliding attention and aligned Mamba",
    "contract": (
        "Reuse only the exact processed visible prefix. Pin immutable attention tails; "
        "copy accepted GDN/conv state to a canonical endpoint. Exclude an emitted-but-unprocessed "
        "token and decline an overwritten early-stop state. Persist domain-separated endpoint "
        "keys with complete-prefix dependencies; retain the prior disk head until verification. "
        "Retain at most one earlier reused complete endpoint for a changed response tail, "
        "bounded to cache-group count plus two exclusive pool pages; verify its complete "
        "prefix and release optional pins before admission or under pressure. "
        "Unchanged physical layout, quantization and numerical kernels."
    ),
}
manifest["runtime"]["memory_report"] = {
    "schema": "urn:qwen-r9700:radiance-memory:v1",
    "interval_seconds": 1,
    "directory": "/dev/shm/qwen-radiance-memory-v1",
    "worker_preimage_sha256": profile["source_preimages"][
        "vllm/v1/worker/gpu_worker.py"
    ],
    "contract": (
        "one shared CPU counter sampler; bounded startup/on-request storage inventory; "
        "no GPU work, tensor values, synchronization, cache clearing, or peak resets"
    ),
    "allocation_map": {
        "schema": "urn:qwen-r9700:radiance-allocation-map:v1",
        "request_interval_seconds": 10,
        "contract": (
            "on-request allocator snapshot with include_traces=False; numeric segment/block sizes; "
            "best-effort fixed-root storage owners; no addresses, trace history or tensor values; "
            "separate private/default/unknown pools; bounded analysis and overwritten tmpfs output"
        ),
    },
    "compatible_runtime_abis": [
        # Same numerical/data contract; the predecessor uses strict rendered
        # text equality. Permit existing sessions during the tool-roundtrip
        # repair's graceful restart, without claiming it has the new repair.
        "68c6d626b6f2891f26dc394b20fff70c8ea80cd6885e2352d3c3cf37134fec40",
        # Correct the production text-render boundary; no numerical/state change.
        "a94e7040ce83d8e3567e3cc24d3b74cc782ef987401016c8b7769940083e7411",
        # Same numerical state and compiled kernels; moves authenticated token
        # continuation before full-history encoding, with a pinned BPE boundary.
        "7fc9b5c6083ce353eaf12535bca550579607155cb7c930a961661e3cb1080cb1",
        # Same numerical state; fixes request-local authentication across the
        # pinned renderer executor boundary without changing cache layout.
        "ab9f9a025c2af425aef38fffbffe54e71d043e53444558bbdbecef0f86d2c7e5",
        # Same numerical state ABI; generated-token session adapter is separate
        # from the existing exact processed-prefix snapshot contract.
        "b40251cf18272ca6e89591708f49d32a75580544e006da246855049f8aa3c1e9",
        # Complete checkpoint-file cache advice and numeric memory observation.
        "3b83740b77e6c13a17f97a65e0e81c8ef57821f374c96f8b2d82d96e38d3765a",
        # Releasing redundant durable-file page cache preserves numerical/data ABI.
        "463acc0e77210aca656099864cda189a06d320bb37f9f67fa5d9caebab881c6c",
        # Prefix and prefill diagnostic overlays; unchanged numerical/data contract.
        "d7336c4e9998c8f4b6e4c0b2b7fd698c6acd12c37c33576c5a088e1eca0f402e",
        # Storage-only retention repair; same numerical kernels and data ABI.
        "09a6d7fba175d2189ac6c84fac3d18f236835fe0934cd58dd7242cf7122ad4b0",
        "a0fbc562276e24fcce8ddf48d71634920ec722e27dedeb3b1e78995a3da34832",
        # Candidate-only M1 bootstrap support does not alter the current serving
        # profile. A future M1 deployment changes data_abi and cannot reuse this
        # running predecessor even when its runtime identifier is listed here.
        "2fcc0356f7108572673b38e95c067cfa6c657b0ae0229b3a32ce256f76a6ad01",
    ],
}
manifest["runtime"]["buffered_tool_usage"] = {
    "installer": "patch_chat_snapshot.py",
    "serving_preimage_sha256": profile["source_preimages"][
        "vllm/entrypoints/openai/chat_completion/serving.py"
    ],
    "contract": "continuous per-choice usage during parser buffering; preserve raw-token privacy",
}
manifest["runtime"]["fair_scheduler"] = {
    "class": "qwen_radiance_fair_scheduler.FairScheduler",
    "policy": (
        "uninterrupted responses; least-recently-served waiting chat at completion; "
        "handover overlaps client-side tool execution; reserve selected response through "
        "cache admission until completion or cancellation; swaps alone do not count as service; "
        "2-second grace for completed tool calls; 30-second queue-age override at next boundary; "
        "equal priorities preserve this policy; higher priority 1 reserves the whole answer; "
        "higher priority 2 parks a response at the next safe synchronous step"
    ),
    "maximum_cached_chats": 2,
    "pinned_host_page_policy": (
        "MADV_NOHUGEPAGE on complete anonymous backing mappings after pinned allocation "
        "and before DMA; prevent khugepaged HSA queue invalidation; retain allocator ownership "
        "and existing snapshot data ABI"
    ),
    "runner_state_slots": 2,
    "maximum_dispatched_sequences": 1,
    "answer_priority": {
        "levels": [0, 1, 2],
        "default": 0,
        "lease_seconds": 60,
        "heartbeat_seconds": 10,
        "release": "Pi agent_settled, shutdown, session switch or lease expiry",
        "control": "bounded HTTP request and engine utility IPC; no inference or prompt changes",
        "state": "park without vLLM preemption; retain V2 request slot and bank allocator",
    },
    "tool_handover": {
        "grace_seconds": 2,
        "maximum_deferral_seconds": 30,
        "outcome_acknowledgement_timeout_seconds": 0.25,
        "contract": (
            "parser outcome through local engine IPC; no text; no blocking of client stream"
        ),
        "engine_core_preimage_sha256": (
            profile["source_preimages"]["vllm/v1/engine/core.py"]
        ),
    },
    "handover": (
        "flush pending stores; discard a superseded same-chat generation in place; "
        "otherwise swap packed GPU state; retain V2 request state"
    ),
    "residency_telemetry": (
        "content-free chat and generation hashes, useful and allocated pinned bytes, "
        "and separate allocation and transfer timings"
    ),
    "request_phase_telemetry": {
        "schema": "urn:qwen-r9700:request-phases:v2",
        "counter_interval_seconds": 0.5,
        "transitions": (
            "immediate tmpfs publication; shared inotify/SSH feed; local file notifications"
        ),
        "retention": (
            "last numeric response timings plus cumulative generation-round and "
            "draft/accepted counters per generation; at most 16 generations"
        ),
        "contract": (
            "no token IDs, text, tensors, GPU synchronization, or extra model requests; "
            "round duration is content-free wall time between consecutive generation "
            "updates for one request"
        ),
    },
    "first_output_timeline": {
        "schema": "urn:coherence:cache-job-timings:v1",
        "module": "radiance_request_timeline.py",
        "boundaries": (
            "HTTP arrival and body receipt; template/tokenization; input processing and "
            "engine submission; scheduler admission/queue/handover/cache/prefill; "
            "first worker execute/sample; first engine output; first serialized semantic "
            "content; first HTTP body and request termination"
        ),
        "identity": "hashed HTTP/external/internal request bridges; per-process trace and boot clock identity",
        "attribution": "clipped interval unions; explicit unattributed time and incomplete captures",
        "overhead": "bounded asynchronous numeric records; no new GPU synchronization or model requests",
    },
}
manifest["serving"]["max_num_seqs"] = 2
manifest["runtime"]["prefix_lineage"] = {
    "schema": "urn:coherence:prefix-lineage:v1",
    "modules": ["radiance_prefix_lineage.py", "radiance_prefix_runtime.py"],
    "scope": "Pinned token-only Qwen chat renderer and synchronous TP1 request path",
    "comparisons": [
        "raw_to_reencoded",
        "output_to_message",
        "template_normalization",
        "prompt_prefix",
        "input_processor",
    ],
    "retention": "Last completed response per exact cache salt; 8 chats; 32 MiB bounded process RAM",
    "privacy": "No text, token IDs or content fingerprints emitted; only comparison results and counts",
    "unsupported": "Explicit unavailable status; no cache or model behavior changes",
}
manifest["runtime"]["token_continuation"] = {
    "schema": "urn:coherence:generated-token-continuation:v1",
    "modules": [
        "radiance_token_continuation.py",
        "radiance_token_continuation_runtime.py",
    ],
    "contract": "Unchanged chat turns preserve original generated token IDs; not bit-equivalent to full-history text re-encoding.",
    "gate": "Exact history/configuration identity and authenticated tokenizer/template; tool arguments may differ only in strict JSON serialization. Exact generated-prefix replay additionally binds the completed assistant's structured fields to its raw output and verifies the journaled canonical-prefix fingerprint against the actual current render, including context-dependent template changes. Tokenize only the verified new suffix at the pinned special-token boundary. Normal processed-state validation remains authoritative.",
    "fallback": "Changed or unsupported inputs use full-history rendering/tokenization; older journals without the canonical-prefix witness retain the strict rendered-text equality path. Missing, malformed or ambiguous tool/output correspondence never authorizes raw-prefix replay.",
    "retention": "Latest private journal per cache salt; at most 8 chats and 32 MiB; 253792 IDs per chat; atomic 0600 files in a 0700 directory.",
    "root": "/cache/token-continuation/<snapshot-data-abi>",
    "unsupported": "Canonical rendering on edits, cancellation, concurrency, missing or corrupt journal, unsupported metadata or context limit.",
    "processed_state": "Journal records emitted IDs, not an invented processed-token count; existing KV/GDN/conv/drafter endpoint checks decide reusable state.",
    "privacy": "Raw IDs stay in private journal; telemetry emits fixed reasons and counts only.",
}
manifest["runtime"]["tool_calls"] = {
    "parser": "qwen3_xml",
    "tool_call_format": "xml",
}
manifest["storage"]["secondary_tier"] = "qwen_chat_fs"
manifest["serving"]["effective_chat_template_sha256"] = profile["chat_template_sha256"]
manifest["serving"]["cudagraph_mode"] = "PIECEWISE"
manifest["serving"]["target_verify_head"] = (
    profile["kernel_environment"]["RADIANCE_VERIFY_HEAD"] == "1"
)
manifest["serving"]["draft_rerank"] = 80
manifest["serving"]["r4d_attention_fp8"] = 0
extended_context_path = BASE / "extended-context.json"
if extended_context_path.is_file():
    extended_context = json.loads(extended_context_path.read_text())
    manifest["runtime"]["extended_context"] = extended_context
    for name in (
        "extended-context.json",
        "extended_context_bootstrap.py",
        "extended_context_prefill.py",
        "extended_context_worker.py",
        "host_embedding.py",
    ):
        manifest["runtime"]["release_files"][name] = sha(BASE / name)
    manifest["serving"].update(
        max_model_len=extended_context["max_model_len"],
        kv_cache_memory_bytes=extended_context["kv_cache_memory_bytes"],
        max_num_batched_tokens=4096,
        cudagraph_mode="FULL_AND_PIECEWISE",
    )
# A new vLLM/kernel stack must not reinterpret old binary state. Keep this data
# contract independent of telemetry/installer source hashes for future repairs.
data_contract = {
    "schema": "qwen-radiance-release-data-v1",
    "image_digest": profile["image_digest"],
    "kernel_environment": profile["kernel_environment"],
    "target": manifest["target"],
    "drafter": manifest["drafter"],
    "serving": manifest["serving"],
    "layout": "qwen-chat-cache-v1; complete-window-plus-eagle-page; retained-mamba-pages=3",
}
previous_data_abi = hashlib.sha256(
    json.dumps(data_contract, sort_keys=True).encode()
).hexdigest()
data_contract["prefill_math"] = prefill_math
if "extended_context" in manifest["runtime"]:
    data_contract["extended_context"] = manifest["runtime"]["extended_context"]
if profile.get("optimized_d7"):
    data_contract["optimized_arithmetic"] = profile["optimized_d7"]["arithmetic"]
    from optimized_pi_release import compatible_output_head_contract

    effective_data_contract = data_contract
    data_contract = compatible_output_head_contract(
        prior.get("storage", {}).get("data_contract"), effective_data_contract
    )
    if data_contract != effective_data_contract:
        manifest["storage"]["output_head_compatibility"] = (
            "Retain the prior canonical KV contract: only output-head selection changed; "
            "the backbone, state layout and processed-prefix identity are unchanged. "
            "The effective output head is recorded in runtime.optimized_d7.target_head."
        )
data_abi = hashlib.sha256(
    json.dumps(data_contract, sort_keys=True).encode()
).hexdigest()
manifest["storage"]["data_abi"] = data_abi
manifest["storage"]["data_contract"] = data_contract
if "extended_context" in manifest["runtime"]:
    # Previous runtime aliases were admitted under the original capacity.
    manifest["runtime"]["memory_report"]["compatible_runtime_abis"] = []
# Retain only explicitly reviewed predecessor IDs when the serialized numerical
# contract is unchanged. Refreshing diagnostic/startup code must not silently
# drop the live predecessors; a new arithmetic/data ABI cannot inherit them.
if (
    "extended_context" not in manifest["runtime"]
    and prior.get("storage", {}).get("data_abi") == data_abi
):
    compatible = manifest["runtime"]["memory_report"]["compatible_runtime_abis"]
    for predecessor in (
        prior.get("runtime", {})
        .get("memory_report", {})
        .get("compatible_runtime_abis", [])
    ):
        if not re.fullmatch(r"[0-9a-f]{64}", predecessor):
            raise ValueError("invalid reviewed predecessor runtime ABI")
        if predecessor not in compatible:
            compatible.append(predecessor)
prior_storage = prior.get("storage", {})
manifest["storage"]["previous_data_abi"] = (
    prior_storage.get("previous_data_abi", previous_data_abi)
    if prior_storage.get("data_abi") == data_abi
    else prior_storage.get("data_abi", previous_data_abi)
)
manifest["storage"]["migration"] = (
    "reuse compatible data across runtime commits; retire inactive incompatible chat snapshots; "
    "rebuild resumed chats after numerical or layout changes"
)
manifest["storage"]["recurrent_publication_contract"] = (
    "complete-window-plus-eagle-page; retain-three-prior-aligned-mamba-states-until-offload; "
    "buffer-at-most-15-changing-blocks-in-RAM"
)
manifest["storage"]["recurrent_publication"] = (
    "immutable-full-attention-write-once; 8192-token-interval settled-tail journal"
)
manifest["storage"]["chat_snapshots"] = {
    "isolation": "session identity and compaction generation cache_salt",
    "compression": "lossless Zstd level 1; raw fallback; SHA256 verification",
    "retention": (
        "current context only; previous compatible head only during verified replacement; "
        "retire incompatible data-ABI copies under engine lifetime locks"
    ),
    "failed_publication": (
        "retain previous head; collect abandoned writes; persist failure metadata"
    ),
    "garbage_collection": "durable intent; retry failed deletion; recover on engine startup",
    "compaction": (
        "force old-generation tail flush before commit; activate successor; retain prior complete "
        "generation until successor publication"
    ),
    "tail_journal": (
        "at most 15 changing blocks per chat in system RAM; 8192-token automatic flush; "
        "6-GiB/5-chat bound"
    ),
    "forced_tail_flush": (
        "context shrink or immutable-prefix replacement, RAM eviction, clean backend shutdown, "
        "compaction, and explicit request"
    ),
    "stale_generation": (
        "retain isolated cache salt; bypass durable tier without reactivation or engine failure"
    ),
    "publication_transaction": (
        "previous disk head remains authoritative through tail write and full-head verification"
    ),
    "write_accounting": (
        "persistent per-chat lower-bound counters plus backing-drive SMART telemetry"
    ),
    "legacy": "unlabelled requests bypass the durable snapshot tier",
}
manifest_path = BASE / "snapshot-abi-chat-cache-v1.json"
if profile.get("optimized_d7", {}).get(
    "attention_boundary_qualification"
) and not profile["optimized_d7"].get("m1_arithmetic"):
    manifest["storage"]["attention_boundary_compatibility"] = (
        "Retain the declared corrected M1 arithmetic and existing nine-slot state layout. "
        "The shared M8 attention traversal changes work sharing across page boundaries; "
        "exact sampled operator output and natural Pi output agreement are bound in "
        "runtime.optimized_d7.attention_boundary_qualification. Existing processed-prefix "
        "snapshots remain compatible; this is sampled evidence, not a universal equivalence proof."
    )
manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
abi = sha(manifest_path)
launcher = BASE / "launch_public_clean_snapshot_server.sh"
text = launcher.read_text()
text = re.sub(r"readonly abi_id=[0-9a-f]{64}", f"readonly abi_id={abi}", text)
text = re.sub(r"readonly data_abi=[0-9a-f]{64}", f"readonly data_abi={data_abi}", text)
text = re.sub(
    r"readonly expected_patch_sha256=[0-9a-f]{64}",
    f"readonly expected_patch_sha256={patch_sha}",
    text,
)
launcher.write_text(text)
launch_helper = ROOT / "scripts/pi-radiance-launch-helper"
text = launch_helper.read_text()
for key, value in {
    "SNAPSHOT_ABI": abi,
    "SNAPSHOT_DATA_ABI": data_abi,
    "IMAGE_ID": profile["image_id"],
    "SNAPSHOT_PATCH_SHA256": patch_sha,
    "REMOTE_LAUNCHER_SHA256": sha(launcher),
}.items():
    text = re.sub(rf"readonly {key}=[0-9a-f]{{64}}", f"readonly {key}={value}", text)
launcher_root = re.search(r"^readonly launcher_root=(/\S+)$", launcher.read_text(), re.MULTILINE)
if not launcher_root:
    raise ValueError("missing absolute service directory in the Radiance launcher")
text = re.sub(r"readonly REMOTE_ROOT=\S+", f"readonly REMOTE_ROOT={launcher_root[1]}", text)
launch_helper.write_text(text)
print(abi)
