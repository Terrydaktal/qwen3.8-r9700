from __future__ import annotations

import gzip

import ast
import hashlib
import importlib.util
import json
import logging
import os
import shlex
import subprocess
import sys
from enum import Enum
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PATCH_SCRIPT = REPO_ROOT / "runtime/radiance/patch_streaming_snapshot.py"
QUALIFIED_SCHEDULER = REPO_ROOT / "tests/fixtures/vllm_027_scheduler_before_tail_publication.py.gz"

# The two release paths from the pinned MambaManager, with a minimal block pool
# supplied by the test. Preserve these anchors to catch upstream source changes.
MAMBA_RELEASE = """
class MambaManager(Parent):
    def remove_skipped_blocks(self, request_id, processed_computed_tokens, num_prompt_tokens=None):
        super().remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens
        )
        if self.mamba_cache_mode == "align":
            last_state_block_idx = self.last_state_block_idx.get(request_id)
            if (
                last_state_block_idx is not None
                and last_state_block_idx
                < cdiv(processed_computed_tokens, self.block_size) - 1
            ):
                blocks = self.req_to_blocks[request_id]
                if blocks[last_state_block_idx] != self._null_block:
                    self.block_pool.free_blocks([blocks[last_state_block_idx]])
                    blocks[last_state_block_idx] = self._null_block

    def get_num_skipped_tokens(self, num_computed_tokens):
        return num_computed_tokens - 1

    def cache_blocks(self):
        pass
"""


def make_mamba_fixture(root):
    path = root / "vllm/v1/core/single_type_kv_cache_manager.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MAMBA_RELEASE)
    return path


def make_fair_runtime_fixtures(root):
    output = root / "vllm/v1/core/sched/output.py"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "class SchedulerOutput:\n"
        + "\n".join(
            f"    {line}" if line else ""
            for line in (
                "# Dynamic speculative decoding: optimal K chosen by scheduler.\n"
                "# Number of spec tokens to schedule for the next step.\n"
                "num_spec_tokens_to_schedule: int = 0\n"
            ).splitlines()
        )
        + "\n"
    )
    runner = root / "vllm/v1/worker/gpu/model_runner.py"
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text(
        "def execute_model(self, scheduler_output, dummy_run=False):\n"
        "        if not dummy_run:\n"
        "            # Update the request states.\n"
        "            pass\n"
        "        if full_graph:\n"
        "            self.kv_connector.pre_forward(scheduler_output)\n"
        "        else:\n"
        "            with context:\n"
        "                self.kv_connector.pre_forward(scheduler_output)\n"
    )
    return output, runner


def run_patch(target: Path) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["QWEN_SNAPSHOT_SCHEDULER"] = str(target)
    return subprocess.run(
        [sys.executable, str(PATCH_SCRIPT)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )


def test_patch_closes_finished_tail_publication_race(tmp_path: Path) -> None:
    target = tmp_path / "scheduler.py"
    target.write_bytes(gzip.decompress(QUALIFIED_SCHEDULER.read_bytes()))

    first = run_patch(target)
    assert first.returncode == 0, first.stderr

    patched = target.read_text()
    barrier = patched.index("A finished predecessor remains in _req_status")
    clear_groups = patched.index("for group_state in req_status.group_states:", barrier)
    update_keys = patched.index("req_status.update_offload_keys()", clear_groups)
    assert barrier < clear_groups < update_keys
    assert "if self._snapshot_settled_tail_only:" in patched[barrier:clear_groups]
    assert "req_id != request.request_id and status.req.is_finished()" in patched
    assert "return None, False" in patched[barrier:clear_groups]
    assert patched.count("A finished predecessor remains in _req_status") == 1

    second = run_patch(target)
    assert second.returncode == 0, second.stderr
    assert target.read_text() == patched
    assert "already applied" in second.stdout


@pytest.mark.parametrize("aligned,expected_hit", [(False, 0), (True, 70864)])
def test_v028_saved_target_and_draft_states_converge_on_one_prefix(tmp_path, aligned, expected_hit):
    # Execute the upstream lookup itself against the observed 74K snapshot
    # shape. Counting files alone missed this incompatible set of saved states.
    source = tmp_path / "scheduler.py"
    source.write_bytes(gzip.decompress(QUALIFIED_SCHEDULER.read_bytes()))
    if aligned:
        result = run_patch(source)
        assert result.returncode == 0, result.stderr
    methods = {
        node.name: ast.unparse(node)
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.FunctionDef)
        and node.name
        in ("storable_chunks", "_lookup", "_maximal_prefix_lookup", "_sliding_window_lookup")
    }
    lookup_result = Enum("LookupResult", "HIT HIT_PENDING RETRY MISS")
    namespace = {
        "cdiv": lambda a, b: (a + b - 1) // b,
        "round_down": lambda a, b: a // b * b,
        "LookupResult": lookup_result,
        "logger": logging.getLogger(__name__),
    }
    exec("from __future__ import annotations\n" + "\n\n".join(methods.values()), namespace)
    configs = [
        SimpleNamespace(
            tokens_per_chunk=1648,
            sliding_window_size_in_chunks=(1 if group < 6 else 2 if group == 8 else None),
            requires_cow_source=group < 6,
            is_eagle_group=group == 8,
        )
        for group in range(9)
    ]
    states = [
        SimpleNamespace(offload_keys=[(group, i) for i in range(45)], block_ids=list(range(46)))
        for group in range(9)
    ]
    config = SimpleNamespace(kv_group_configs=configs, blocks_per_chunk=1)
    finished = SimpleNamespace(config=config, req=SimpleNamespace(num_prompt_tokens=74303))
    stored = set()
    for group, (cfg, state) in enumerate(zip(configs, states, strict=True)):
        count = namespace["storable_chunks"](finished, cfg, state, 74559)
        tail = 2 if group < 6 else 3 if group == 8 else count
        stored.update(state.offload_keys[max(0, count - tail) : count])
    scheduler = SimpleNamespace(
        config=config,
        _lookup_groups=(6, 7, 0, 1, 2, 3, 4, 5, 8),
        _sliding_window_groups=(0, 1, 2, 3, 4, 5, 8),
        _mamba_align_size=1648,
        _chunks_being_loaded=set(),
        _events_tracker=SimpleNamespace(record_lookup=lambda *args, **kwargs: None),
        manager=SimpleNamespace(
            lookup=lambda key, _: lookup_result.HIT if key in stored else lookup_result.MISS
        ),
    )
    for name in ("_maximal_prefix_lookup", "_sliding_window_lookup"):
        setattr(scheduler, name, MethodType(namespace[name], scheduler))
    request = SimpleNamespace(
        req=SimpleNamespace(num_tokens=74303, request_id="synthetic"),
        num_locally_computed_tokens=0,
        req_context=None,
        group_states=states,
    )
    assert namespace["_lookup"](scheduler, request) == expected_hit


@pytest.mark.parametrize("release", ["0.27", "0.28"])
def test_chat_storage_patch_is_idempotent_and_rejects_unknown_scheduler(
    tmp_path, monkeypatch, release
):
    installer_path = PATCH_SCRIPT.with_name("patch_chat_snapshot.py")
    spec = importlib.util.spec_from_file_location("chat_snapshot_patch", installer_path)
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    serving = tmp_path / "vllm/entrypoints/openai/chat_completion/serving.py"
    serving.parent.mkdir(parents=True)
    fixture = (
        "logger = init_logger(__name__)\nclass Serving:\n"
        "    async def create(self, request):\n"
        + installer.TOOL_HANDOVER_SERVING[0][0]
        + installer.TIMELINE_SERVING[1][0]
        + installer.TIMELINE_SERVING[2][0]
        + "        request_id = (\n"
        + installer.TIMELINE_SERVING[3][0]
        + "    async def stream(self, request):\n"
        + "        for _ in []:\n"
        + "".join("    " * i + "if True:\n" for i in range(3, 6))
    )
    fixture += installer.BUFFERED_USAGE_OLD
    fixture += installer.TOOL_HANDOVER_SERVING[1][0]
    fixture += installer.TIMELINE_SERVING[4][0]
    fixture += installer.TIMELINE_SERVING[6][0] + "                )\n"
    fixture += "    async def complete(self, request):\n        for _ in []:\n"
    fixture += installer.TOOL_HANDOVER_SERVING[2][0]
    fixture += installer.TIMELINE_SERVING[5][0] + "        )\n"
    serving.write_text(fixture)
    monkeypatch.setattr(
        installer, "STREAMING_CHAT_SHA256", hashlib.sha256(fixture.encode()).hexdigest()
    )
    engine = tmp_path / "vllm/v1/engine/core.py"
    engine.parent.mkdir(parents=True)
    engine_fixture = (
        "import queue\nclass Engine:\n"
        + installer.TOOL_HANDOVER_CORE[0][0]
        + "        pass\n    def step(self):\n"
        + installer.TOOL_HANDOVER_CORE[1][0]
    )
    engine.write_text(engine_fixture)
    monkeypatch.setattr(
        installer, "ENGINE_CORE_SHA256", hashlib.sha256(engine_fixture.encode()).hexdigest()
    )
    scheduler = tmp_path / "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
    scheduler.parent.mkdir(parents=True)
    scheduler.write_bytes(gzip.decompress(QUALIFIED_SCHEDULER.read_bytes()))
    if release == "0.28":
        source = (
            scheduler.read_text()
            .replace(
                "        meta = OffloadingConnectorMetadata(\n",
                "        partial_store_jobs = self._build_partial_tail_store_jobs("
                "scheduler_output)\n"
                "        normal_store_jobs = self._build_store_jobs(scheduler_output)\n"
                "        meta = OffloadingConnectorMetadata(\n",
            )
            .replace(
                "store_jobs=self._build_store_jobs(scheduler_output),",
                "store_jobs=partial_store_jobs | normal_store_jobs,",
            )
        )
        scheduler.write_text(source)
    factory = tmp_path / "vllm/v1/kv_offload/tiering/factory.py"
    factory.parent.mkdir(parents=True)
    factory.write_text("# factory fixture\n")
    core = REPO_ROOT / "src/qwen_r9700_lab/radiance_cache.py"
    tier = PATCH_SCRIPT.with_name("radiance_chat_tier.py")
    mamba = make_mamba_fixture(tmp_path)
    output, runner = make_fair_runtime_fixtures(tmp_path)
    worker = tmp_path / "vllm/v1/worker/gpu_worker.py"
    memory_hooks = (
        installer.V028_MEMORY_REPORT_HOOKS if release == "0.28" else installer.MEMORY_REPORT_HOOKS
    )
    worker_fixture = (
        "logger = init_logger(__name__)\nclass Worker:\n"
        '    @instrument(span_name="Warmup (GPU)")\n'
        "    def compile_or_warm_up_model(self):\n"
        + memory_hooks[0][0]
        + "        )\n\n"
        + memory_hooks[1][0]
    )
    worker.write_text(worker_fixture)
    monkeypatch.setattr(
        installer,
        "V028_GPU_WORKER_SHA256" if release == "0.28" else "GPU_WORKER_SHA256",
        hashlib.sha256(worker_fixture.encode()).hexdigest(),
    )
    async_llm = tmp_path / "vllm/v1/engine/async_llm.py"
    async_llm.write_bytes(gzip.decompress(
        (REPO_ROOT / "tests/fixtures/vllm_028_request_timeline_async_llm.py.gz").read_bytes()
    ))
    renderer = tmp_path / "vllm/renderers/hf.py"
    renderer.parent.mkdir(parents=True)
    renderer.write_bytes(gzip.decompress(
        (REPO_ROOT / "tests/fixtures/vllm_028_prefix_lineage_hf.py.gz").read_bytes()
    ))
    installer.install(tmp_path, core, tier)
    first = scheduler.read_bytes()
    first_mamba = mamba.read_bytes()
    first_serving = serving.read_bytes()
    first_output = output.read_bytes()
    first_runner = runner.read_bytes()
    first_engine = engine.read_bytes()
    first_worker = worker.read_bytes()
    installer.install(tmp_path, core, tier)
    assert first == scheduler.read_bytes()
    assert first_mamba == mamba.read_bytes()
    assert first_serving == serving.read_bytes()
    assert first_output == output.read_bytes()
    assert first_runner == runner.read_bytes()
    assert first_engine == engine.read_bytes()
    assert first_worker == worker.read_bytes()
    assert worker.read_text().count("start_memory_report(self.model_runner)") == 1
    assert worker.read_text().count("prepare_handover_pool(self.model_runner)") == 1
    assert worker.read_text().count("stop_memory_report(getattr(self, 'model_runner', None))") == 1
    assert (tmp_path / "qwen_radiance_memory.py").read_bytes() == core.with_name(
        "radiance_memory.py"
    ).read_bytes()
    assert (tmp_path / "qwen_radiance_pinned_memory.py").read_bytes() == core.with_name(
        "radiance_pinned_memory.py"
    ).read_bytes()
    assert (tmp_path / "qwen_radiance_kfd_trace.py").read_bytes() == core.with_name(
        "radiance_kfd_trace.py"
    ).read_bytes()
    assert (tmp_path / "qwen_radiance_cache_telemetry.py").read_bytes() == core.with_name(
        "radiance_cache_telemetry.py"
    ).read_bytes()
    assert engine.read_text().count("def qwen_response_outcome(") == 1
    assert engine.read_text().count("def qwen_answer_priority(") == 1
    assert engine.read_text().count("def qwen_idle_for_handoff(") == 1
    assert engine.read_text().count("input_queue.get(timeout=0.02)") == 1
    assert "getattr(self.scheduler, 'priority_hold', None)" in engine.read_text()
    assert serving.read_text().count("prepare_tool_handover(request)") == 1
    assert serving.read_text().count("report_tool_handover(") == 2
    assert installer.BUFFERED_USAGE_NEW in serving.read_text()
    assert scheduler.read_text().count("request.cache_salt != cache_salt(chat)") == 1
    assert (
        scheduler.read_text().count("tier.set_snapshot_head(req_status, num_offloadable_tokens)")
        == 1
    )
    assert factory.read_text().count("qwen_chat_fs") == 1
    assert output.read_text().count("qwen_fair: dict | None = None") == 1
    assert runner.read_text().count("before_forward(self, scheduler_output)") == 1
    assert runner.read_text().count("after_forward_prepare(self, scheduler_output, batch_desc.cg_mode)") == 2
    assert scheduler.read_text().count("fair.get('barrier')") == 1
    fair_scheduler = scheduler.read_text()
    fair_start = fair_scheduler.index("store_jobs = self._build_store_jobs")
    fair_flush = fair_scheduler.index("fair.get('barrier')", fair_start)
    fair_meta = fair_scheduler.index("store_jobs=", fair_flush)
    if release == "0.28":
        assert "store_jobs=partial_store_jobs | normal_store_jobs," in fair_scheduler
    assert fair_start < fair_flush < fair_meta
    assert (tmp_path / "qwen_radiance_fair_scheduler.py").read_bytes() == (
        PATCH_SCRIPT.with_name("radiance_fair_scheduler.py").read_bytes()
    )
    assert (tmp_path / "qwen_chat_scheduling.py").read_bytes() == core.with_name(
        "chat_scheduling.py"
    ).read_bytes()
    assert (tmp_path / "qwen_radiance_admission.py").read_bytes() == core.with_name(
        "radiance_admission.py"
    ).read_bytes()
    serving.write_text("# unexpected serving source\n")
    with pytest.raises(ValueError, match="serving source differs"):
        installer.install(tmp_path, core, tier)
    assert scheduler.read_bytes() == first
    serving.write_bytes(first_serving)
    scheduler.write_text("# unexpected source\n")

    with pytest.raises(ValueError, match="anchor changed"):
        installer.install(tmp_path, core, tier)
    assert scheduler.read_text() == "# unexpected source\n"


@pytest.mark.parametrize("previous_piecewise_patch", [False, True])
def test_cache_preparation_finishes_before_every_execution_route(
    monkeypatch, previous_piecewise_patch
):
    """Exercise v0.28's differently indented FULL and piecewise/eager branches."""
    from contextlib import nullcontext

    spec = importlib.util.spec_from_file_location(
        "chat_patch_all_graph_routes", PATCH_SCRIPT.with_name("patch_chat_snapshot.py")
    )
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)
    source = '''def execute_model(self, scheduler_output, mode, dummy_run=False):
        batch_desc = SimpleNamespace(cg_mode=mode)
        if not dummy_run:
            # Update the request states.
            pass
        if mode == "FULL":
            self.kv_connector.pre_forward(scheduler_output)
            self.run(mode)
        else:
            with nullcontext():
                self.kv_connector.pre_forward(scheduler_output)
                self.run(mode)
'''
    if previous_piecewise_patch:
        # Reproduce the released partial installation: the old exact string
        # matched only the 16-space call, and then its global guard skipped all
        # further preparation hooks.
        source = source.replace(installer.FAIR_PREPARE_OLD, installer.FAIR_PREPARE_NEW)
    patched = installer.add_fair_runner_hooks(source)
    assert installer.add_fair_runner_hooks(patched) == patched
    calls = []
    pending = [False]

    def prepare(_):
        pending[0] = True
        calls.append("prepare")

    def finish_prepare(runner, output, actual_mode):
        assert pending[0]
        pending[0] = False
        calls.append(("finish_prepare", actual_mode))

    def run(mode):
        assert not pending[0], "GPU execution bypassed cache preparation completion"
        calls.append(mode)

    monkeypatch.setitem(
        sys.modules,
        "qwen_radiance_fair_scheduler",
        SimpleNamespace(
            before_forward=lambda *_: calls.append("before"),
            after_forward_prepare=finish_prepare,
        ),
    )
    namespace = {"nullcontext": nullcontext, "SimpleNamespace": SimpleNamespace}
    # Execute only this test's fixed source after applying the real installer.
    exec(compile(patched, "patched_runner_routes.py", "exec"), namespace)  # noqa: S102
    runner = SimpleNamespace(kv_connector=SimpleNamespace(pre_forward=prepare), run=run)
    for mode in ("FULL", "PIECEWISE", "NONE"):
        calls.clear()
        namespace["execute_model"](runner, SimpleNamespace(), mode)
        assert calls == ["before", "prepare", ("finish_prepare", mode), mode]


def test_chat_storage_abi_authenticates_every_runtime_module_and_launcher():
    base = PATCH_SCRIPT.parent
    path = base / "snapshot-abi-chat-cache-v1.json"
    abi = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads(path.read_text())
    pending = {}
    for candidate_name in (
        "cache-preview-release.json", "tool-cycle-timing-release.json", "decode-path-telemetry-release.json",
        "snapshot-encoder-release.json", "paired-decode-capture-release.json",
        "runtime-kfd-namespace-release.json", "exact-cache-preview-timing-release.json", "tool-batch-timing-release.json",
        "chat-scheduling-release.json", "disk-preview-candidate-release.json",
    ):
        candidate = json.loads((base / candidate_name).read_text())
        if candidate["parent_runtime_abi"] == abi:
            pending.update(candidate["files"])
    assert manifest["storage"]["secondary_tier"] == "qwen_chat_fs"
    assert {
        "radiance_cache.py", "radiance_memory.py", "radiance_cache_telemetry.py",
        "radiance_pinned_memory.py", "radiance_kfd_trace.py", "radiance_request_timeline.py",
    } <= manifest["runtime"]["chat_storage"]["modules"].keys()
    for name, expected in manifest["runtime"].get("release_files", {}).items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == pending.get(name, expected)
    assert manifest["storage"]["data_abi"] != manifest["storage"]["previous_data_abi"]
    assert manifest["runtime"]["memory_report"]["compatible_runtime_abis"] == []
    extended = manifest["runtime"]["extended_context"]
    assert manifest["serving"]["max_model_len"] == extended["max_model_len"]
    assert manifest["storage"]["data_contract"]["extended_context"] == extended
    for name, expected in manifest["runtime"]["chat_storage"]["modules"].items():
        source = REPO_ROOT / "src/qwen_r9700_lab" / name
        if not source.is_file():
            source = base / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == pending.get(name, expected)
    launcher = base / "launch_public_clean_snapshot_server.sh"
    frontend = (REPO_ROOT / "scripts/pi-radiance-launch-helper").read_text()
    assert f"readonly abi_id={abi}" in launcher.read_text()
    assert f"readonly SNAPSHOT_ABI={abi}" in frontend
    data_abi = manifest["storage"]["data_abi"]
    assert f"readonly data_abi={data_abi}" in launcher.read_text()
    assert f"readonly SNAPSHOT_DATA_ABI={data_abi}" in frontend
    assert '--arg cache_abi "$SNAPSHOT_DATA_ABI"' in frontend
    assert 'QWEN_RADIANCE_CACHE_ABI: $cache_abi' in frontend
    assert 'for candidate in "$runtime_abi"' in frontend
    assert "qwen-radiance-public-clean-${candidate:0:16}" in frontend
    controller = (REPO_ROOT / "src/qwen_r9700_lab/radiance_backend.py").read_text()
    assert '"max_tokens": 96' in controller
    assert "Output exactly sixty-four short words separated by spaces" in controller
    assert "JIT compilation during inference" in controller
    assert "|| die 'Radiance startup warmup failed'" in frontend
    assert (
        f"readonly REMOTE_LAUNCHER_SHA256={hashlib.sha256(launcher.read_bytes()).hexdigest()}"
        in frontend
    )
    expected = manifest["runtime"]["bounded_sliding_lookup_and_settled_tail_patch"]["sha256"]
    assert hashlib.sha256(PATCH_SCRIPT.read_bytes()).hexdigest() == expected
    launcher_text = launcher.read_text()
    assert manifest["storage"]["cpu_primary_bytes"] == 18 * 1024**3
    assert "cpu_bytes_to_use: 19327352832" in launcher_text
    assert (
        "offload_mmaps=(/dev/shm/vllm_offload_qwen-radiance-public-clean-*.mmap)" in launcher_text
    )
    assert "((${#offload_mmaps[@]} <= 8))" in launcher_text
    assert "600:$(id -u):1" in launcher_text
    assert "for _ in {1..100}" in launcher_text
    assert "sleep 0.1" in launcher_text


def test_chat_scheduling_overlay_stages_new_policy_with_existing_snapshot_data_abi(tmp_path):
    base = PATCH_SCRIPT.parent
    spec = importlib.util.spec_from_file_location(
        "cache_preview_release", base / "prepare_cache_preview_release.py"
    )
    preparer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preparer)
    parent_path = base / preparer.MANIFEST
    parent = json.loads(parent_path.read_bytes())
    active_abi = hashlib.sha256(parent_path.read_bytes()).hexdigest()
    candidate_path = base / "chat-scheduling-release.json"
    candidate = json.loads(candidate_path.read_bytes())
    if candidate["parent_runtime_abi"] != active_abi:
        # A promoted overlay must still match the deployed module inventory.
        active_modules = parent["runtime"]["chat_storage"]["modules"] | parent["runtime"]["release_files"]
        assert set(candidate["new_chat_modules"]) <= parent["runtime"]["chat_storage"]["modules"].keys()
        for name, digest in candidate["files"].items():
            assert active_modules[name] == digest
        return
    staged = tmp_path / "candidate"

    receipt = preparer.prepare(staged, candidate_path)
    assert receipt["parent_runtime_abi"] == hashlib.sha256(
        parent_path.read_bytes()
    ).hexdigest()
    assert receipt["runtime_abi"] != receipt["parent_runtime_abi"]
    assert receipt["data_abi"] == parent["storage"]["data_abi"]
    staged_manifest = json.loads((staged / preparer.MANIFEST).read_bytes())
    assert staged_manifest["storage"] == parent["storage"]
    runtime_files = (
        staged_manifest["runtime"]["chat_storage"]["modules"]
        | staged_manifest["runtime"]["release_files"]
    )
    assert "radiance_admission.py" in staged_manifest["runtime"]["chat_storage"]["modules"]
    for name, digest in candidate["files"].items():
        assert runtime_files[name] == digest
        source = staged / "radiance-vllm-mxfp4" / name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == digest

    del candidate["new_chat_modules"]
    undeclared = tmp_path / "undeclared.json"
    undeclared.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="unexpected overlay module: chat_scheduling.py"):
        preparer.prepare(tmp_path / "unavailable", undeclared)


@pytest.mark.parametrize("runtime_abi", ["a" * 64, "b" * 64])
def test_container_start_preserves_native_caches_by_runtime_identity(tmp_path, runtime_abi):
    launcher = PATCH_SCRIPT.with_name("launch_public_clean_snapshot_server.sh").read_text()
    command = launcher[launcher.index("exec podman run --rm ") :]
    podman = tmp_path / "podman"
    podman.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    podman.chmod(0o700)
    variables = {
        "abi_id": runtime_abi,
        "data_abi": "d" * 64,
        "container_name": "synthetic-startup",
        "startup_id": "synthetic-lifetime",
        "cache_root": str(tmp_path / "compile cache"),
        "state_root": str(tmp_path / "controller state"),
        "release_root": str(tmp_path / "runtime release"),
        "snapshots": str(tmp_path / "snapshot stores"),
        "launcher_root": "/release",
        "optimized_root": "/optimized",
        "speed_root": "/speed",
        "rocr_library": "/overlay/libhsa.so",
        "image": "pinned-image",
        "model_id": "synthetic-model",
        "port": "8080",
        "fair_config": "{}",
        "kv_transfer_config": "{}",
        "speculative_config": "{}",
        "context_window": "319000",
        "kv_memory": "12200000000",
        "bootstrap": "/patches/extended_context_bootstrap.py",
    }
    script = "set -eu\n" + "\n".join(
        f"{key}={shlex.quote(value)}" for key, value in variables.items()
    )
    result = subprocess.run(
        ["bash", "-c", script + "\nrelease_environment=()\ncontext_mounts=()\n" + command],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
    )
    args = json.loads(result.stdout)
    environment = dict(
        args[i + 1].split("=", 1) for i, arg in enumerate(args) if arg == "-e"
    )
    assert environment["AITER_JIT_DIR"] == f"/cache/runtime/{runtime_abi}/aiter-gfx1201"
    assert "AITER_ROOT_DIR" not in environment
    assert environment["VLLM_CACHE_ROOT"] == f"/cache/runtime/{runtime_abi}/vllm"
    assert environment["TORCHINDUCTOR_CACHE_DIR"] == f"/cache/runtime/{runtime_abi}/inductor"
    assert environment["TRITON_CACHE_DIR"] == f"/cache/runtime/{runtime_abi}/triton"
    mounts = [args[i + 1] for i, arg in enumerate(args) if arg == "-v"]
    assert f"{variables['state_root']}:/cache" in mounts
    assert f"{variables['cache_root']}/runtime:/cache/runtime" in mounts
    assert f"{variables['snapshots']}:/cache/snapshots" in mounts
    assert f"{variables['release_root']}/payload:/cache/payload:ro" in mounts
    assert "--rm" in args
    assert args[args.index("--max-model-len") + 1] == "319000"
    assert args[args.index("--kv-cache-memory") + 1] == "12200000000"
    assert args[args.index("--tool-call-parser") + 1] == "qwen3_xml"
    assert args[args.index("--reasoning-parser") + 1] == "qwen3"
    assert "--tool-parser-plugin" not in args
    kwargs = json.loads(args[args.index("--default-chat-template-kwargs") + 1])
    assert kwargs["tool_call_format"] == "xml"


def test_snapshot_states_survive_both_mamba_release_paths_without_accumulating():
    spec = importlib.util.spec_from_file_location(
        "chat_patch", PATCH_SCRIPT.with_name("patch_chat_snapshot.py")
    )
    installer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(installer)

    class Parent:
        def remove_skipped_blocks(self, request_id, processed_computed_tokens, _):
            count = self.get_num_skipped_tokens(processed_computed_tokens) // self.block_size
            for idx in range(max(0, count)):
                self.req_to_blocks[request_id][idx] = None

    scope = {"Parent": Parent, "cdiv": lambda a, b: (a + b - 1) // b}
    exec(installer.retain_settled_mamba_tail(MAMBA_RELEASE), scope)
    manager = scope["MambaManager"]()
    manager.block_size = 1648
    manager.mamba_cache_mode = "align"
    manager._null_block = None
    manager.block_pool = SimpleNamespace(free_blocks=lambda _: None)
    manager.req_to_blocks = {"cold": []}
    manager.last_state_block_idx = {}
    for chunk in range(129):
        blocks = manager.req_to_blocks["cold"]
        blocks.append(chunk + 1)
        # The direct CoW release must not free a state still inside the tail.
        manager.last_state_block_idx["cold"] = max(0, chunk - 2)
        manager.remove_skipped_blocks("cold", chunk * 1648 + 100)
        assert len([block for block in blocks if block is not None]) <= 4
        if chunk >= 3:
            assert blocks[chunk - 3] is not None
            assert blocks[chunk - 2] is not None
    manager.mamba_cache_mode = "all"
    assert manager.get_num_skipped_tokens(211152) == 211151
    manager.mamba_cache_mode = "align"
    assert manager.get_num_skipped_tokens(211152) == 211151
