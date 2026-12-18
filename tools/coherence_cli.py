"""Prepare and run the pinned Coherence payload without importing a GPU runtime."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "llm/qwen3.8"
EXPERIMENTS = ROOT / "experiments/radiance-public"
MODEL = "qwen3.8-27b-uncensored-mxfp4-public-snapshot-candidate"
EXPERIMENTAL_WORKER = "experimental_runtime_worker.py"
HOST_EMBEDDING = "host_embedding.py"
PERFORMANCE_WORKER = "performance_runtime_worker.py"
EXPERIMENT_ROOT = "/coherence-experiments"
PERFORMANCE_SOURCES = {
    "block_verification": (
        "dflash_block_verification.py",
        "dflash_proposal_temperature.py",
    ),
    "cache_buffer_views": ("cache_buffer_views.py", "cache_buffer_view_tier.py"),
    "proposal_temperature": ("dflash_proposal_temperature.py",),
    "prompt_lookup": ("dflash_prompt_lookup.py", "dflash_prompt_lookup_kernels.py"),
    "head_live_rows": ("head_live_rows.py",),
    "gdn_prefill_direct": ("gdn_prefill_direct.py",),
    "mxfp4": ("mxfp4_prefill_candidate.py",),
}
HELP = """NAME
    coherence - pinned inference, persistent sessions and conformance tooling

SYNOPSIS
    tools/coherence doctor
    tools/coherence prepare [--archive PATH] [--state PATH]
    tools/coherence serve --model PATH --draft PATH [--dry-run] [--state PATH]
    tools/coherence serve --model PATH --draft PATH --experimental-host-embedding --state PATH [--dry-run]
    tools/coherence pi [--ssh HOST] [--remote-state PATH] [--state PATH] [-- PI_OPTIONS]
    tools/coherence cache [--state PATH] [-- CACHE_OPTIONS]
    tools/coherence verify-runtime [--state PATH]

DESCRIPTION
    Coherence is a standalone downstream fork of Radiance. Preparation verifies
    the release archive and every payload file. Serving uses the pinned image,
    repaired D7 arithmetic, Global-512 target head, GGZ14 performance backports,
    persistent compressed snapshots and response-boundary scheduling.

OPTIONS
    --state PATH       Private local state (default: $XDG_STATE_HOME/vllm-coherence).
    --archive PATH     Use an already downloaded, checksum-verified release archive.
    --model PATH       Qwen3.8-27B-Uncensored-MXFP4-awq directory.
    --draft PATH       Corresponding Qwen3.8-27B-DFlash2-FP8 directory.
    --experimental-host-embedding
                       Read the input embedding table from pinned host memory.
                       Requires a dedicated, explicit --state directory.
    --experimental-prompt-lookup
                       Propose matching text from earlier in the prompt.
    --experimental-prompt-lookup-skip-draft
                       Predict distant matches from recent hits. A new confirmed
                       hit skips the neural query forward for that round.
                       Requires --experimental-prompt-lookup.
    --experimental-proposal-temperature T
                       Set the DFlash2 proposal temperature for sampled requests.
                       Verification uses the recorded proposal law.
    --experimental-block-verification
                       Use block verification for unconstrained sampled DFlash2.
                       Requires a dedicated, explicit --state directory.
    --experimental-head-live-rows
                       Select and rescore Global-512 candidates only on live rows.
    --experimental-gdn-direct-scan
                       Write the prepared GDN scan into its destination.
    --experimental-gdn-direct-projection
                       Produce tiled FP8 activations for GDN output projection.
    --experimental-cache-buffer-views
                       Skip the intermediate snapshot-block buffer copy.
    --experimental-mxfp4-build BUILD
                       Supply a tested or experimental MXFP4 candidate build.
    --experimental-mxfp4-preprocess
                       Preprocess eligible tiled prefill weights at load.
    --experimental-mxfp4-slab-ahead
                       Load the next slab ahead for preprocessed projections.
                       Requires --experimental-mxfp4-preprocess.
    --engine NAME      podman (the supported container runtime).
    --port PORT        Local API port (default: 8080).
    --head MODE        global512 (default), global256 or full-bf16.
    --experimental-tool-json  Use the experimental tagged JSON tool parser for serve.
    --compact-tool-json  Use the experimental compact JSON tool grammar for serve.
                       Ordinary chats use the native Qwen XML tool parser.
    --dry-run          Print the container command; do not prepare or launch it.
    --ssh HOST         Forward a remote Coherence backend over SSH for Pi.
    --remote-state P   Remote state directory (default: ~/.local/state/vllm-coherence).
    --search-extension PATH  Optional user-selected Pi search extension.
    --help             Show this help.

OPERATION
    Run prepare once, then serve on the GPU host, then pi from each workspace.
    Pi installation is pinned and isolated beneath the state directory.
    Each workspace keeps its own .pi/sessions. Use --session last to resume.
    The default head uses approximate INT2 selection followed by BF16 reranking;
    full-bf16 selects the complete target vocabulary head for numerical controls.

EXAMPLES
    tools/coherence prepare
    tools/coherence serve --model /models/target --draft /models/drafter
    tools/coherence pi -- --thinking xhigh --session last
    tools/coherence pi --ssh gpu-host -- --continue
    tools/coherence cache

FILES
    releases/0.1.0.json             Artifact identity and qualification scope.
    STATE/runtime/                 Verified frozen sources, kernels and receipts.
    STATE/patches/                  Versioned snapshot and serving integration.
    STATE/cache/snapshots/          Private compressed model state.
    STATE/connection.json           Local connection metadata; no credentials.

PATHS
    Model directories are mounted read-only. State defaults to user-local storage.
    Install tools/coherence into ~/.local/bin using a symbolic link if desired.

SECURITY NOTES
    The API binds to loopback. Use SSH forwarding for remote access. Snapshots,
    token fixtures and diagnostic tensors are private data. Never commit them.
    Container GPU access is required only by serve. doctor and prepare use no GPU.

EXIT STATUS
    0 success; 2 invalid configuration, integrity or preparation failure;
    otherwise the launched program's exit status.

AUTHORS
    Terrydaktal and the attributed Radiance, vLLM, libr4d and GGZ14 contributors.
"""


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.is_symlink():
        raise ValueError(f"refusing symlink: {path}")
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex)
    with temporary.open("x") as out:
        os.chmod(temporary, 0o600)
        json.dump(value, out, sort_keys=True, indent=2)
        out.write("\n")
    temporary.replace(path)


def state_path(value=None):
    root = (
        Path(value)
        if value
        else Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local/state"))
        / "vllm-coherence"
    )
    root = root.expanduser().absolute()
    if root.is_symlink():
        raise ValueError("state directory must not be a symlink")
    return root


def private_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = path.lstat()
    if path.is_symlink() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise ValueError(f"directory must be owned and mode 0700: {path}")


@contextlib.contextmanager
def deployment_lock(state):
    """Do not replace integration files underneath a running backend."""
    private_directory(state)
    descriptor = os.open(
        state / "deployment.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(descriptor, "r+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(
                "this state is serving or being prepared; stop its backend before replacing it"
            ) from error
        yield


def verify_payload(root, expected_manifest=None):
    if root.is_symlink() or (root / "optimized-release.json").is_symlink():
        raise ValueError("indirect payload root")
    if (
        expected_manifest
        and digest(root / "optimized-release.json") != expected_manifest
    ):
        raise ValueError("payload manifest checksum mismatch")
    manifest = read_json(root / "optimized-release.json")
    if manifest.get("schema") != "urn:qwen:optimized-pi-release:v1" or not manifest.get(
        "files"
    ):
        raise ValueError("invalid or empty payload manifest")
    for name, expected in manifest["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("payload path escapes root")
        path = root / relative
        if any(
            parent.is_symlink()
            for parent in [path, *path.parents]
            if parent != root.parent
        ):
            raise ValueError(f"indirect payload file: {name}")
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"payload file changed or missing: {name}")
    return manifest


def extract_archive(archive, destination):
    private_directory(destination)
    with tarfile.open(archive, "r:xz") as stream:
        members = stream.getmembers()
        if len(members) > 2000 or sum(m.size for m in members) > 128 * 1024**2:
            raise ValueError("oversized runtime archive")
        names = set()
        for member in members:
            name = Path(member.name)
            if (
                name.is_absolute()
                or ".." in name.parts
                or not name.parts
                or member.name in names
            ):
                raise ValueError("unsafe or duplicate archive path")
            names.add(member.name)
            if not member.isfile():
                raise ValueError("archive must contain only regular files")
        for member in members:
            path = destination / member.name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with stream.extractfile(member) as src, path.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            path.chmod(0o600)


def release():
    return read_json(ROOT / "releases/0.1.0.json")


def verify_runtime(state):
    spec = release()
    root = state / "runtime"
    manifest = verify_payload(root, spec["manifest_sha256"])
    for relative, expected in spec.get("support_files", {}).items():
        path = root / relative
        if path.is_symlink() or path.parent.is_symlink() or digest(path) != expected:
            raise ValueError("support library changed")
    return manifest


def state_connection(state):
    connection = state / "connection.json"
    if connection.is_symlink():
        raise ValueError("state connection must not be a symlink")
    if not connection.exists():
        return None
    value = read_json(connection)
    if not isinstance(value, dict):
        raise TypeError("invalid state connection")
    if any(name.startswith("experimental_") for name in value):
        raise ValueError("this state belongs to an unsupported experimental runtime")
    return value


def host_embedding_enabled(connection):
    experiments = connection.get("memory_experiments", [])
    if experiments == ["host_embedding"]:
        return True
    if experiments == []:
        return False
    raise ValueError("this state belongs to an unsupported memory experiment")


def check_host_embedding_state(state, enabled):
    existing = state_connection(state)
    if existing is not None and host_embedding_enabled(existing) != enabled:
        raise ValueError("use a separate state directory for host embedding")
    if enabled:
        root, default = state.resolve(), state_path().resolve()
        if root.is_relative_to(default) or default.is_relative_to(root):
            raise ValueError(
                "host embedding requires a state directory separate from the default"
            )


def performance_experiments(args):
    bindings = {}
    builds = {}
    proposal = args.experimental_proposal_temperature
    if proposal is not None and (not math.isfinite(proposal) or not 0 < proposal <= 100):
        raise ValueError("proposal temperature must be finite and in (0, 100]")
    mxfp4 = args.experimental_mxfp4_preprocess
    if (
        args.experimental_prompt_lookup_skip_draft
        and not args.experimental_prompt_lookup
    ):
        raise ValueError(
            "--experimental-prompt-lookup-skip-draft requires --experimental-prompt-lookup"
        )
    if args.experimental_head_live_rows and args.head != "global512":
        raise ValueError("--experimental-head-live-rows requires --head global512")
    if args.experimental_mxfp4_slab_ahead and not mxfp4:
        raise ValueError(
            "--experimental-mxfp4-slab-ahead requires --experimental-mxfp4-preprocess"
        )
    if mxfp4 != bool(args.experimental_mxfp4_build):
        raise ValueError(
            "MXFP4 experiments require --experimental-mxfp4-build and --experimental-mxfp4-preprocess"
        )
    for name, enabled, build in (
        ("block_verification", args.experimental_block_verification, None),
        ("cache_buffer_views", args.experimental_cache_buffer_views, None),
        ("prompt_lookup", args.experimental_prompt_lookup, None),
        ("head_live_rows", args.experimental_head_live_rows, None),
        ("proposal_temperature", proposal is not None, None),
        (
            "gdn_prefill_direct",
            args.experimental_gdn_direct_scan
            or args.experimental_gdn_direct_projection,
            None,
        ),
        ("mxfp4", mxfp4, args.experimental_mxfp4_build),
    ):
        if not enabled:
            continue
        binding = {
            "sources": {
                source: digest(EXPERIMENTS / source) for source in PERFORMANCE_SOURCES[name]
            },
        }
        if build:
            path = Path(build).expanduser().resolve()
            if ":" in str(path) or "\n" in str(path):
                raise ValueError("invalid performance build mount path")
            binding["artifact"] = digest(path / "build.json")
            builds[name] = path
        if name == "mxfp4":
            binding["preprocess"] = args.experimental_mxfp4_preprocess
            binding["slab_ahead"] = args.experimental_mxfp4_slab_ahead
        if name == "proposal_temperature":
            binding["temperature"] = proposal
        if name == "prompt_lookup":
            binding["skip_draft"] = args.experimental_prompt_lookup_skip_draft
        if name == "gdn_prefill_direct":
            binding["scan"] = args.experimental_gdn_direct_scan
            binding["projection"] = args.experimental_gdn_direct_projection
        bindings[name] = binding
    if bindings:
        bindings["worker"] = digest(ROOT / "tools" / PERFORMANCE_WORKER)
    return bindings, builds


def check_performance_state(state, bindings):
    existing = state_connection(state)
    if existing is not None and existing.get("performance_experiments", {}) != bindings:
        raise ValueError(
            "use a separate --state directory for each performance experiment configuration"
        )
    if bindings:
        root, default = state.resolve(), state_path().resolve()
        if root.is_relative_to(default) or default.is_relative_to(root):
            raise ValueError(
                "performance experiments require state separate from the default"
            )


def integration_source(name):
    """Resolve serving sources behind the existing released integration keys."""
    # 0.1.0 predates the disk-preview reader in src. Keep its qualified
    # bytes and snapshot identity independent of current development.
    if name == "src/qwen_r9700_lab/radiance_cache.py":
        return ROOT / "releases/0.1.0/radiance_cache.py"
    source = ROOT / name
    if source.is_relative_to(EXPERIMENTS):
        return RUNTIME / source.relative_to(EXPERIMENTS)
    return source


def snapshot_identity(spec, host_embedding=False, performance=None):
    binding = {
        "release": spec["sha256"],
        "integration": {
            n: digest(integration_source(n))
            for n in spec["patch_files"]
            if n not in (
                "runtime/radiance/radiance_compact_json_tool_parser.py",
                "runtime/radiance/radiance_compact_json_reasoning.py",
            )
        },
        "schema": "urn:coherence:snapshot:v1",
    }
    if host_embedding:
        binding["memory_experiments"] = {
            "host_embedding": digest(RUNTIME / HOST_EMBEDDING)
        }
        binding["experimental_runtime_worker"] = digest(
            ROOT / "tools" / EXPERIMENTAL_WORKER
        )
    if performance:
        binding["performance_experiments"] = performance
    return hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()


def prepare(state, archive=None, head="global512"):
    with deployment_lock(state):
        existing = state_connection(state) or {}
        return _prepare(
            state,
            archive,
            head,
            host_embedding_enabled(existing),
            existing.get("performance_experiments"),
        )


def _prepare(
    state, archive=None, head="global512", host_embedding=False, performance=None
):
    private_directory(state)
    spec = release()
    runtime = state / "runtime"
    if not runtime.exists():
        with tempfile.TemporaryDirectory(prefix="prepare-", dir=state) as temporary:
            temporary = Path(temporary)
            if archive:
                download = Path(archive).expanduser().resolve()
            else:
                download = temporary / "runtime.tar.xz"
                with (
                    urllib.request.urlopen(spec["url"], timeout=60) as response,
                    download.open("xb") as out,
                ):
                    remaining = 32 * 1024**2
                    while chunk := response.read(min(1024**2, remaining + 1)):
                        remaining -= len(chunk)
                        if remaining < 0:
                            raise ValueError("oversized runtime download")
                        out.write(chunk)
            if digest(download) != spec["sha256"]:
                raise ValueError("release archive checksum mismatch")
            extracted = temporary / "runtime"
            extract_archive(download, extracted)
            verify_payload(extracted, spec["manifest_sha256"])
            extracted.rename(runtime)
    verify_runtime(state)
    patches = state / "patches"
    private_directory(patches)
    names = spec["patch_files"]
    for relative in names:
        source = integration_source(relative)
        if (
            source.is_symlink()
            or digest(source) != spec["integration_sha256"][relative]
        ):
            raise ValueError(f"release integration changed: {relative}")
        destination = patches / source.name
        if destination.is_symlink():
            raise ValueError("indirect integration file")
        shutil.copyfile(source, destination)
        destination.chmod(0o600)
    profile = read_json(patches / "runtime-radiance-1.0.16.json")
    original = read_json(runtime / "optimized-release.json")
    # Keep the frozen release intact; the selected output head has a separate
    # manifest. An output-head change never claims new backbone qualification.
    manifest = json.loads(json.dumps(original))
    manifest["target_head"] = head
    manifest["environment"]["RADIANCE_VERIFY_HEAD"] = (
        "1" if head in ("global256", "global512") else "0"
    )
    manifest["environment"]["RADIANCE_VERIFY_HEAD_GLOBAL_TOPK"] = (
        head.removeprefix("global") if head.startswith("global") else "512"
    )
    write_json(patches / "optimized-release.json", manifest)
    profile["optimized_d7"]["manifest_sha256"] = digest(
        patches / "optimized-release.json"
    )
    profile["optimized_d7"]["target_head"]["mode"] = head
    profile["optimized_d7"]["target_head"]["candidate_count"] = (
        int(head.removeprefix("global")) if head.startswith("global") else 0
    )
    profile["optimized_d7"]["target_head"]["selection"] = (
        f"full-vocabulary INT2 top-{head.removeprefix('global')} then BF16-weight rerank"
        if head.startswith("global")
        else "complete corrected BF16 head"
    )
    profile["kernel_environment"]["RADIANCE_VERIFY_HEAD"] = manifest["environment"][
        "RADIANCE_VERIFY_HEAD"
    ]
    profile["kernel_environment"]["RADIANCE_VERIFY_HEAD_GLOBAL_TOPK"] = manifest[
        "environment"
    ]["RADIANCE_VERIFY_HEAD_GLOBAL_TOPK"]
    write_json(patches / "runtime-radiance-1.0.16.json", profile)
    # A separate namespace for this exported release; old user cache is never
    # reinterpreted under a new state/arithmetic contract.
    identity = snapshot_identity(spec, host_embedding, performance)
    cache = state / "cache"
    private_directory(cache)
    data = cache / "snapshots" / identity / "data"
    data.mkdir(mode=0o700, parents=True, exist_ok=True)
    abi_manifest = {
        "schema": "urn:coherence:snapshot:v1",
        "storage": {"data_abi": identity},
        "release": spec["sha256"],
    }
    connection = {
        "abi": identity,
        "cache_root": str(cache),
        "state": str(state),
        "port": 8080,
        "model": MODEL,
        "head": head,
    }
    if host_embedding:
        abi_manifest["memory_experiments"] = ["host_embedding"]
        connection["memory_experiments"] = ["host_embedding"]
    if performance:
        abi_manifest["performance_experiments"] = performance
        connection["performance_experiments"] = performance
    write_json(data.parent / "abi.json", abi_manifest)
    existing = state / "connection.json"
    if existing.exists():
        connection["port"] = read_json(existing).get("port", 8080)
    write_json(existing, connection)
    return connection


def serving_command(args, connection):
    tool_parser = args.experimental_tool_parser or "qwen3_xml"
    reasoning_parser = "qwen3"
    parser_plugins = []
    tool_format = "xml"
    if args.experimental_tool_parser:
        tool_format = "json"
        parser_plugins.extend(
            ["--tool-parser-plugin", f"/patches/{tool_parser}_tool_parser.py"]
        )
    if tool_parser == "radiance_compact_json":
        reasoning_parser = "radiance_compact_json"
        parser_plugins.extend(
            ["--reasoning-parser-plugin", "/patches/radiance_compact_json_reasoning.py"]
        )
    state = state_path(args.state)
    profile = read_json(RUNTIME / "runtime-radiance-1.0.16.json")
    abi = connection["abi"]
    model, draft = (
        Path(args.model).expanduser().absolute(),
        Path(args.draft).expanduser().absolute(),
    )
    for path in (state, model, draft):
        if ":" in str(path) or "\n" in str(path):
            raise ValueError("container mount paths cannot contain a colon or newline")
    environment = {
        **profile["kernel_environment"],
        "PYTHONHASHSEED": "0",
        "ROCR_VISIBLE_DEVICES": "0",
        "HIP_VISIBLE_DEVICES": "0",
        "HF_HUB_OFFLINE": "1",
        "QWEN_RADIANCE_CACHE_ABI": abi,
        "QWEN_TOKEN_CONTINUATION_ROOT": f"/cache/token-continuation/{abi}",
        "VLLM_ROCM_USE_AITER": "1",
        "VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION": "1",
        **{
            f"VLLM_ROCM_USE_AITER_{n}": "0"
            for n in ("MHA", "MLA", "MOE", "LINEAR", "FP8BMM", "FP4BMM", "RMSNORM")
        },
        "NCCL_PROTO": "Simple",
        "R4D_ATTN_FP8": "0",
        "RADIANCE_WEIGHT_QUANTIZATION": "auto",
        "RADIANCE_RUN_BWTEST": "0",
        "RADIANCE_BANNER_PLAIN": "1",
        "VLLM_CACHE_ROOT": f"/cache/runtime/{abi}/vllm",
        "TORCHINDUCTOR_CACHE_DIR": f"/cache/runtime/{abi}/inductor",
        "TRITON_CACHE_DIR": f"/cache/runtime/{abi}/triton",
        "AITER_ROOT_DIR": "/cache/aiter",
        "TRITON_CACHE_AUTOTUNING": "1",
        "QWEN_OPTIMIZED_STARTUP_RECEIPT": f"/cache/runtime/{abi}/startup-{uuid.uuid4().hex}.json",
    }
    environment["RADIANCE_VERIFY_HEAD"] = (
        "1" if args.head in ("global256", "global512") else "0"
    )
    environment["RADIANCE_VERIFY_HEAD_GLOBAL_TOPK"] = (
        args.head.removeprefix("global") if args.head.startswith("global") else "512"
    )
    host_embedding = host_embedding_enabled(connection)
    if host_embedding:
        environment["AITER_JIT_DIR"] = f"/cache/runtime/{abi}/aiter-gfx1201"
    performance = connection.get("performance_experiments", {})
    if performance:
        environment["QWEN_PERFORMANCE_EXPERIMENTS"] = json.dumps(
            performance, sort_keys=True
        )
    transfer = {
        "kv_connector": "OffloadingConnector",
        "engine_id": f"coherence-{abi[:16]}",
        "kv_role": "kv_both",
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {
            "spec_name": "TieringOffloadingSpec",
            "cpu_bytes_to_use": 19327352832,
            "offload_prompt_only": False,
            "blocks_per_chunk": 1,
            "eviction_policy": "lru",
            "snapshot_settled_tail_only": True,
            "secondary_tiers": [
                {
                    "type": "qwen_chat_fs",
                    "root_dir": f"/cache/snapshots/{abi}/data",
                    "n_read_threads": 8,
                    "n_write_threads": 8,
                    "tail_flush_tokens": 8192,
                    "tail_ram_max_bytes": 6442450944,
                    "tail_ram_max_chats": 5,
                    "tail_block_limit": 15,
                    "control_directory": "/dev/shm/qwen-radiance-snapshot-control-v1",
                    "tail_status_path": "/dev/shm/qwen-radiance-snapshot-tail.json",
                }
            ],
        },
    }
    if "cache_buffer_views" in performance:
        # The scheduler owns the filesystem tier, independently of the model worker.
        transfer["kv_connector_extra_config"]["secondary_tiers"][0].update(
            type="BufferViewChatFileSystemTierManager",
            module_path="cache_buffer_view_tier",
        )
    fair = {
        "qwen_fair": {
            "policy": "response_boundary",
            "tool_grace_seconds": 2,
            "max_tool_deferral_seconds": 30,
            "max_cached_chats": 3,
            "status_path": "/dev/shm/qwen-radiance-fair-public",
        }
    }
    spec = {
        "method": "dflash",
        "model": "/models/draft",
        "num_speculative_tokens": 7,
        "attention_backend": "TRITON_ATTN",
        "disable_padded_drafter_batch": True,
        "draft_sample_method": "probabilistic",
    }
    command = [
        args.engine,
        "run",
        "--rm",
        "--name",
        "vllm-coherence",
        "--network=host",
        "--stop-timeout",
        "90",
        "--device",
        "/dev/kfd",
        "--device",
        "/dev/dri",
        "--security-opt",
        "seccomp=unconfined",
    ]
    if performance:
        command += ["--ipc=private", "--shm-size=20g"]
    else:
        command.append("--ipc=host")
    if args.engine == "podman":
        command += ["--group-add", "keep-groups"]
    for key, value in environment.items():
        command += ["-e", f"{key}={value}"]
    for host, container in (
        (model, "/models/target:ro"),
        (draft, "/models/draft:ro"),
        (state / "cache", "/cache"),
        (state / "patches", "/patches:ro"),
        (state / "runtime", "/qualification:ro"),
    ):
        command += ["-v", f"{host}:{container}"]
    command += [
        "-v",
        f"{state}/runtime/support/libhsa-runtime64.so.1.21.0:/opt/rocm/core-7.14/lib/libhsa-runtime64.so.1.21.0:ro",
    ]
    if tool_parser == "radiance_compact_json":
        # vLLM imports the plugin by filename. Its sibling base class must be
        # importable after the bootstrap replaces PYTHONPATH and execs vLLM.
        base = state / "patches/radiance_json_tool_parser.py"
        command += ["-v", f"{base}:/opt/vllm/lib/python3.12/site-packages/{base.name}:ro"]
    worker = "optimized_d7_worker.OptimizedWorker"
    if host_embedding:
        worker = "experimental_runtime_worker.ExperimentalRuntimeWorker"
        for source in (ROOT / "tools" / EXPERIMENTAL_WORKER, RUNTIME / HOST_EMBEDDING):
            if ":" in str(source) or "\n" in str(source):
                raise ValueError("invalid host embedding mount path")
            command += [
                "-v",
                f"{source}:/opt/vllm/lib/python3.12/site-packages/{source.name}:ro",
            ]
    if performance:
        worker = "performance_runtime_worker." + (
            "HostEmbeddingPerformanceWorker" if host_embedding else "PerformanceWorker"
        )
        sources = [ROOT / "tools" / PERFORMANCE_WORKER]
        for name in PERFORMANCE_SOURCES.keys() & performance.keys():
            sources.extend(EXPERIMENTS / source for source in PERFORMANCE_SOURCES[name])
        for source in sorted(set(sources)):
            if ":" in str(source) or "\n" in str(source):
                raise ValueError("invalid performance source mount path")
            command += [
                "-v",
                f"{source}:/opt/vllm/lib/python3.12/site-packages/{source.name}:ro",
            ]
        for name, build_path in sorted(args.performance_builds.items()):
            command += ["-v", f"{build_path}:{EXPERIMENT_ROOT}/{name}:ro"]
    command += [
        "--entrypoint",
        "/opt/vllm/bin/python",
        release()["image"],
        "/patches/bootstrap_radiance_release.py",
        "/models/target",
        "--served-model-name",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--kv-cache-dtype",
        "fp8",
        "--tensor-parallel-size",
        "1",
        "--shutdown-timeout",
        "60",
        "--gpu-memory-utilization",
        "0.97",
        "--kv-cache-memory",
        "10000000000",
        "--max-model-len",
        "253792",
        "--max-num-seqs",
        "2",
        "--max-num-batched-tokens",
        str(
            profile["optimized_d7"]
            .get("prefill_alignment", {})
            .get("max_prefill_rows", 2048)
        ),
        "--attention-backend",
        "R4D",
        "--speculative-config",
        json.dumps(spec),
        "--no-async-scheduling",
        "--language-model-only",
        "--skip-mm-profiling",
        "--scheduler-cls",
        "qwen_radiance_fair_scheduler.FairScheduler",
        "--additional-config",
        json.dumps(fair),
        "--worker-cls",
        worker,
        "--kv-transfer-config",
        json.dumps(transfer),
        "--middleware",
        "qwen_radiance_request_guard.require_snapshot_abi",
        "--enable-prefix-caching",
        "--mamba-cache-mode",
        "align",
        "--enable-auto-tool-choice",
        *parser_plugins,
        "--tool-call-parser",
        tool_parser,
        "--reasoning-parser",
        reasoning_parser,
        "--enable-per-request-metrics",
        "--enable-force-include-usage",
        "--enable-prompt-tokens-details",
        "--override-generation-config",
        '{"temperature":1,"top_p":0.95,"top_k":20}',
        "--chat-template",
        "/patches/qwen-fixed-v22.3.jinja",
        "--default-chat-template-kwargs",
        json.dumps({"reasoning_effort": "xhigh", "tool_call_format": tool_format}),
        "--compilation-config",
        '{"cudagraph_mode":"PIECEWISE","cudagraph_capture_sizes":[1,2,4,8]}',
    ]
    return command


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "command",
        choices=("doctor", "prepare", "serve", "verify-runtime", "pi", "cache"),
        nargs="?",
    )
    parser.add_argument("--help", "-h", action="store_true")
    parser.add_argument("--state")
    parser.add_argument("--archive")
    parser.add_argument(
        "--head", choices=("global512", "global256", "full-bf16"), default="global512"
    )
    parser.add_argument("--model")
    parser.add_argument("--draft")
    tool_formats = parser.add_mutually_exclusive_group()
    tool_formats.add_argument(
        "--experimental-tool-json",
        dest="experimental_tool_parser",
        action="store_const",
        const="radiance_json",
    )
    tool_formats.add_argument(
        "--compact-tool-json",
        dest="experimental_tool_parser",
        action="store_const",
        const="radiance_compact_json",
    )
    parser.add_argument("--experimental-host-embedding", action="store_true")
    parser.add_argument("--experimental-prompt-lookup", action="store_true")
    parser.add_argument("--experimental-prompt-lookup-skip-draft", action="store_true")
    parser.add_argument("--experimental-proposal-temperature", type=float)
    parser.add_argument("--experimental-block-verification", action="store_true")
    parser.add_argument("--experimental-head-live-rows", action="store_true")
    parser.add_argument("--experimental-gdn-direct-scan", action="store_true")
    parser.add_argument("--experimental-gdn-direct-projection", action="store_true")
    parser.add_argument("--experimental-cache-buffer-views", action="store_true")
    parser.add_argument("--experimental-mxfp4-build")
    parser.add_argument("--experimental-mxfp4-preprocess", action="store_true")
    parser.add_argument("--experimental-mxfp4-slab-ahead", action="store_true")
    parser.add_argument("--engine", choices=("podman",), default="podman")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ssh")
    parser.add_argument("--remote-state", default="~/.local/state/vllm-coherence")
    parser.add_argument("--search-extension")
    args, remainder = parser.parse_known_args(argv)
    if args.help or not args.command:
        print(HELP)
        return 0
    if remainder and remainder[0] == "--":
        remainder = remainder[1:]
    if remainder and args.command not in ("pi", "cache"):
        parser.error("unexpected arguments: " + shlex.join(remainder))
    try:
        if args.experimental_tool_parser and args.command != "serve":
            raise ValueError("experimental tool parsers require serve")
        state = state_path(args.state)
        host_embedding = args.experimental_host_embedding
        performance, args.performance_builds = performance_experiments(args)
        if (host_embedding or performance) and (
            args.command != "serve" or not args.state
        ):
            raise ValueError(
                "experiments require serve and an explicit --state directory"
            )
        if args.command == "doctor":
            print(
                json.dumps(
                    {
                        "release": release()["version"],
                        "python": sys.version.split()[0],
                        "programs": {
                            n: bool(shutil.which(n))
                            for n in (
                                "podman",
                                "docker",
                                "uv",
                                "node",
                                "npm",
                                "git",
                                "ssh",
                                "jq",
                            )
                        },
                        "kfd_present": Path("/dev/kfd").exists(),
                        "state": str(state),
                        "gpu_opened": False,
                    },
                    indent=2,
                )
            )
        elif args.command == "prepare":
            print(json.dumps(prepare(state, args.archive, args.head), indent=2))
        elif args.command == "verify-runtime":
            manifest = verify_runtime(state)
            print(
                json.dumps(
                    {"verified_files": len(manifest["files"]), "gpu_used": False}
                )
            )
        elif args.command == "serve":
            if not args.model or not args.draft or not 1 <= args.port <= 65535:
                raise ValueError("serve requires --model, --draft and a valid --port")
            check_host_embedding_state(state, host_embedding)
            check_performance_state(state, performance)
            if args.dry_run:
                connection = {"abi": "DRY_RUN_ABI"}
                if host_embedding or performance:
                    connection["abi"] = snapshot_identity(
                        release(), host_embedding, performance
                    )
                if host_embedding:
                    connection["memory_experiments"] = ["host_embedding"]
                if performance:
                    connection["performance_experiments"] = performance
                print(shlex.join(serving_command(args, connection)))
                return 0
            for model in (args.model, args.draft):
                if not (Path(model).expanduser() / "config.json").is_file():
                    raise ValueError(f"model directory has no config.json: {model}")
            if not shutil.which(args.engine):
                raise ValueError(f"{args.engine} is not installed")
            with socket.socket() as check:
                check.bind(("127.0.0.1", args.port))
            # No delete/reuse of a previous process's mmap. Refuse insufficient RAM.
            if shutil.disk_usage("/dev/shm").free < 19327352832:
                raise ValueError(
                    "at least 18 GiB free /dev/shm is required for the RAM tier"
                )
            with deployment_lock(state):
                check_host_embedding_state(state, host_embedding)
                check_performance_state(state, performance)
                existing = subprocess.run(
                    [args.engine, "container", "exists", "vllm-coherence"], check=False
                )
                if existing.returncode != 1:
                    raise ValueError(
                        "cannot start while the Coherence container exists or container inspection fails"
                    )
                connection = _prepare(
                    state, args.archive, args.head, host_embedding, performance
                )
                connection["port"] = args.port
                write_json(state / "connection.json", connection)
                command = serving_command(args, connection)
                return subprocess.call(command)
        elif args.command == "pi":
            from coherence_pi import launch

            return launch(args, remainder)
        elif args.command == "cache":
            connection = read_json(state / "connection.json")
            telemetry = (
                state
                / "telemetry"
                / hashlib.sha256(
                    ("local" + connection["cache_root"]).encode()
                ).hexdigest()[:16]
            )
            private_directory(telemetry)
            private_directory(telemetry / "clients")
            command = [
                sys.executable,
                str(ROOT / "scripts/qwen-radiance-cache"),
                "--host",
                "local",
                "--cache-root",
                connection["cache_root"],
                "--telemetry-state",
                str(telemetry),
                *remainder,
            ]
            return subprocess.call(
                command,
                env={
                    **os.environ,
                    "QWEN_RADIANCE_CONTAINER": "vllm-coherence",
                    "QWEN_RADIANCE_SCHEDULER_HELPER": str(
                        ROOT / "scripts/qwen-radiance-scheduler-status"
                    ),
                    "QWEN_RADIANCE_GPU_TEMPERATURE_HELPER": str(
                        ROOT / "scripts/qwen-radiance-gpu-temperature"
                    ),
                },
            )
        return 0
    except (OSError, ValueError, TypeError, KeyError, tarfile.TarError) as error:
        print(f"coherence: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
