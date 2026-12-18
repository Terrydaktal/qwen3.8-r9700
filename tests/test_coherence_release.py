import io
import json
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import coherence_cli as cli


def test_help_and_doctor_are_cpu_only(tmp_path):
    for args in (("--help",), ("doctor",)):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/coherence"),
                *args,
                "--state",
                str(tmp_path / "new"),
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert not (tmp_path / "new").exists()
    report = json.loads(result.stdout)
    assert report["gpu_opened"] is False


@pytest.mark.parametrize("head", [None, "global256", "global512", "full-bf16"])
def test_dry_run_keeps_compiled_profile_and_correct_mounts(tmp_path, head):
    state = tmp_path / "untouched"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/coherence"),
            "serve",
            "--dry-run",
            "--state",
            str(state),
            "--model",
            "/models/a space/target",
            "--draft",
            "/models/draft",
            *(["--head", head] if head else []),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert "--enforce-eager" not in command
    assert (
        command[command.index("--worker-cls") + 1]
        == "optimized_d7_worker.OptimizedWorker"
    )
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert "TORCHINDUCTOR_EMULATE_PRECISION_CASTS=1" in command
    assert f"RADIANCE_VERIFY_HEAD={0 if head == 'full-bf16' else 1}" in command
    assert (
        f"RADIANCE_VERIFY_HEAD_GLOBAL_TOPK={256 if head == 'global256' else 512}"
        in command
    )
    assert "/models/a space/target:/models/target:ro" in command
    assert "--privileged" not in command
    assert not state.exists()
    assert json.loads(command[command.index("--compilation-config") + 1])[
        "cudagraph_capture_sizes"
    ] == [1, 2, 4, 8]
    assert (
        json.loads(command[command.index("--additional-config") + 1])["qwen_fair"][
            "tool_grace_seconds"
        ]
        == 2
    )
    assert (
        json.loads(command[command.index("--additional-config") + 1])["qwen_fair"][
            "max_cached_chats"
        ]
        == 3
    )


@pytest.mark.parametrize(
    ("flags", "tool_parser", "reasoning_parser", "tool_format"),
    [
        ([], "qwen3_xml", "qwen3", "xml"),
        (["--experimental-tool-json"], "radiance_json", "qwen3", "json"),
        (
            ["--compact-tool-json"],
            "radiance_compact_json",
            "radiance_compact_json",
            "json",
        ),
    ],
)
def test_serving_tool_parser_matches_template(
    flags, tool_parser, reasoning_parser, tool_format, capsys
):
    args = ["serve", "--dry-run", "--model", "/target", "--draft", "/draft", *flags]
    assert cli.main(args) == 0
    command = shlex.split(capsys.readouterr().out)
    assert command[command.index("--tool-call-parser") + 1] == tool_parser
    assert command[command.index("--reasoning-parser") + 1] == reasoning_parser
    assert json.loads(command[command.index("--default-chat-template-kwargs") + 1]) == {
        "reasoning_effort": "xhigh",
        "tool_call_format": tool_format,
    }
    if flags:
        plugin = command[command.index("--tool-parser-plugin") + 1]
        assert plugin == f"/patches/{tool_parser}_tool_parser.py"
        assert f"runtime/radiance/{Path(plugin).name}" in cli.release()["patch_files"]
    else:
        assert "--tool-parser-plugin" not in command
    if reasoning_parser == "radiance_compact_json":
        plugin = command[command.index("--reasoning-parser-plugin") + 1]
        assert plugin == "/patches/radiance_compact_json_reasoning.py"
        assert f"runtime/radiance/{Path(plugin).name}" in cli.release()["patch_files"]
        assert any(
            mount.endswith(":/opt/vllm/lib/python3.12/site-packages/radiance_json_tool_parser.py:ro")
            for mount in command
        )
    else:
        assert "--reasoning-parser-plugin" not in command


def test_host_embedding_uses_its_own_worker_cache_and_state(
    tmp_path, capsys, monkeypatch
):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg"))
    state = tmp_path / "candidate"
    args = [
        "serve",
        "--dry-run",
        "--model",
        "/models/target",
        "--draft",
        "/models/draft",
    ]
    flag = "--experimental-host-embedding"
    assert cli.main([*args, flag]) == 2
    assert "explicit --state" in capsys.readouterr().err
    assert cli.main([*args, flag, "--state", str(cli.state_path())]) == 2
    assert "separate from the default" in capsys.readouterr().err

    args.extend(["--state", str(state)])
    assert cli.main([*args, flag]) == 0
    command = shlex.split(capsys.readouterr().out)
    assert command[command.index("--worker-cls") + 1] == (
        "experimental_runtime_worker.ExperimentalRuntimeWorker"
    )
    assert command[command.index("--max-num-seqs") + 1] == "2"
    for source in (
        ROOT / "tools" / cli.EXPERIMENTAL_WORKER,
        cli.RUNTIME / cli.HOST_EMBEDDING,
    ):
        assert (
            f"{source}:/opt/vllm/lib/python3.12/site-packages/{source.name}:ro"
            in command
        )

    release = cli.release()
    abi = cli.snapshot_identity(release, host_embedding=True)
    assert abi != cli.snapshot_identity(release)
    assert f"QWEN_RADIANCE_CACHE_ABI={abi}" in command
    assert f"TRITON_CACHE_DIR=/cache/runtime/{abi}/triton" in command
    assert f"AITER_JIT_DIR=/cache/runtime/{abi}/aiter-gfx1201" in command
    assert not state.exists()

    state.mkdir()
    cli.write_json(
        state / "connection.json", {"memory_experiments": ["host_embedding"]}
    )
    assert cli.main(args) == 2
    assert "separate state directory" in capsys.readouterr().err
    assert cli.main([*args, flag]) == 0


def test_prompt_lookup_keeps_probabilistic_verifier_and_binds_its_own_state(
    tmp_path, capsys
):
    state = tmp_path / "prompt-lookup"
    args = [
        "serve",
        "--dry-run",
        "--model",
        "/models/target",
        "--draft",
        "/models/draft",
    ]
    flag = "--experimental-prompt-lookup"
    assert cli.main([*args, flag]) == 2
    assert "explicit --state" in capsys.readouterr().err
    assert cli.main([*args, flag, "--state", str(state)]) == 0
    command = shlex.split(capsys.readouterr().out)
    assert (
        command[command.index("--worker-cls") + 1]
        == "performance_runtime_worker.PerformanceWorker"
    )
    assert "--ipc=private" in command
    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
    (tier,) = transfer["kv_connector_extra_config"]["secondary_tiers"]
    assert tier["type"] == "qwen_chat_fs"
    assert "module_path" not in tier
    spec = json.loads(command[command.index("--speculative-config") + 1])
    assert spec["draft_sample_method"] == "probabilistic"
    assert spec["num_speculative_tokens"] == 7
    experiments = json.loads(
        next(
            entry.split("=", 1)[1]
            for entry in command
            if entry.startswith("QWEN_PERFORMANCE_EXPERIMENTS=")
        )
    )
    abi = cli.snapshot_identity(cli.release(), performance=experiments)
    assert abi != cli.snapshot_identity(cli.release())
    assert f"QWEN_RADIANCE_CACHE_ABI={abi}" in command
    state.mkdir()
    cli.write_json(state / "connection.json", {"performance_experiments": experiments})
    assert cli.main([*args, "--state", str(state)]) == 2
    assert "separate --state" in capsys.readouterr().err


def test_followup_performance_flags_bind_to_isolated_worker(tmp_path, capsys):
    state = tmp_path / "experiments"
    args = [
        "serve",
        "--dry-run",
        "--model",
        "/models/target",
        "--draft",
        "/models/draft",
        "--state",
        str(state),
    ]
    assert cli.main([*args, "--experimental-prompt-lookup-skip-draft"]) == 2
    assert "requires --experimental-prompt-lookup" in capsys.readouterr().err
    assert (
        cli.main([*args, "--head", "full-bf16", "--experimental-head-live-rows"]) == 2
    )
    assert "requires --head global512" in capsys.readouterr().err

    assert (
        cli.main(
            [
                *args,
                "--experimental-proposal-temperature",
                "0.55",
                "--experimental-prompt-lookup",
                "--experimental-prompt-lookup-skip-draft",
                "--experimental-head-live-rows",
                "--experimental-gdn-direct-scan",
                "--experimental-gdn-direct-projection",
                "--experimental-cache-buffer-views",
            ]
        )
        == 0
    )
    command = shlex.split(capsys.readouterr().out)
    assert command[command.index("--max-num-seqs") + 1] == "2"
    config = next(
        arg for arg in command if arg.startswith("QWEN_PERFORMANCE_EXPERIMENTS=")
    )
    experiments = json.loads(config.split("=", 1)[1])
    assert set(experiments) == {
        "worker",
        "prompt_lookup",
        "proposal_temperature",
        "head_live_rows",
        "gdn_prefill_direct",
        "cache_buffer_views",
    }
    assert experiments["proposal_temperature"]["temperature"] == 0.55
    assert experiments["prompt_lookup"]["skip_draft"]
    assert experiments["gdn_prefill_direct"]["scan"]
    assert experiments["gdn_prefill_direct"]["projection"]
    transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
    (tier,) = transfer["kv_connector_extra_config"]["secondary_tiers"]
    assert tier["type"] == "BufferViewChatFileSystemTierManager"
    assert tier["module_path"] == "cache_buffer_view_tier"
    for binding in experiments.values():
        if isinstance(binding, dict):
            for source in binding["sources"]:
                assert (
                    f"{cli.EXPERIMENTS / source}:/opt/vllm/lib/python3.12/site-packages/{source}:ro"
                    in command
                )
    assert not state.exists()


def test_mxfp4_slab_ahead_requires_preprocessing(tmp_path, capsys):
    build = tmp_path / "mx-build"
    build.mkdir()
    (build / "build.json").write_text("{}")
    args = [
        "serve",
        "--dry-run",
        "--model",
        "/models/target",
        "--draft",
        "/models/draft",
        "--state",
        str(tmp_path / "state"),
        "--experimental-mxfp4-build",
        str(build),
    ]
    slab = "--experimental-mxfp4-slab-ahead"
    preprocess = "--experimental-mxfp4-preprocess"
    assert cli.main([*args, slab]) == 2
    assert f"requires {preprocess}" in capsys.readouterr().err
    for flags in ([preprocess], [preprocess, slab]):
        assert cli.main([*args, *flags]) == 0
        command = shlex.split(capsys.readouterr().out)
        env = next(
            item for item in command if item.startswith("QWEN_PERFORMANCE_EXPERIMENTS=")
        )
        binding = json.loads(env.split("=", 1)[1])["mxfp4"]
        assert binding["preprocess"] is True
        assert binding["slab_ahead"] == (slab in flags)
        assert f"{build}:/coherence-experiments/mxfp4:ro" in command


@pytest.mark.parametrize(
    "name,kind",
    [
        ("../escape", "file"),
        ("/tmp/escape", "file"),
        ("link", "symlink"),
        ("hard", "hardlink"),
    ],
)
def test_release_archive_rejects_path_and_link_attacks(tmp_path, name, kind):
    archive = tmp_path / "bad.tar.xz"
    with tarfile.open(archive, "w:xz") as out:
        member = tarfile.TarInfo(name)
        if kind == "symlink":
            member.type = tarfile.SYMTYPE
        if kind == "hardlink":
            member.type = tarfile.LNKTYPE
        member.linkname = "/etc/passwd"
        out.addfile(member, io.BytesIO())
    with pytest.raises(ValueError):
        cli.extract_archive(archive, tmp_path / "out")
    assert not (tmp_path / "escape").exists()


def test_payload_tampering_and_empty_evidence_are_rejected(tmp_path):
    file = tmp_path / "kernel.py"
    file.write_text("correct = True\n")
    manifest = {
        "schema": "urn:qwen:optimized-pi-release:v1",
        "files": {"kernel.py": cli.digest(file)},
    }
    path = tmp_path / "optimized-release.json"
    path.write_text(json.dumps(manifest))
    assert cli.verify_payload(tmp_path) == manifest
    file.write_text("correct = False\n")
    with pytest.raises(ValueError, match="changed"):
        cli.verify_payload(tmp_path)
    manifest["files"] = {}
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="empty"):
        cli.verify_payload(tmp_path)


def test_symlink_ancestor_cannot_substitute_runtime(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    (real / "kernel.py").write_text("ok\n")
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    manifest = {
        "schema": "urn:qwen:optimized-pi-release:v1",
        "files": {"link/kernel.py": cli.digest(real / "kernel.py")},
    }
    (tmp_path / "optimized-release.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="indirect"):
        cli.verify_payload(tmp_path)


def test_remote_command_quotes_state_and_rejects_option_injection(monkeypatch):
    import coherence_pi as pi

    with pytest.raises(ValueError):
        pi.remote_connection("-ProxyCommand=anything", "state")
    seen = []

    def run(command, **kwargs):
        seen.append(command)
        return SimpleNamespace(stdout='{"port":8080}')

    monkeypatch.setattr(pi.subprocess, "run", run)
    value = pi.remote_connection("gpu-host", "~/a folder/$(echo bad)")
    assert value["port"] == 8080
    import shlex

    assert shlex.split(seen[0][-1])[-1] == "~/a folder/$(echo bad)"


def test_port_locks_allocate_distinct_ports_and_release(tmp_path):
    import coherence_pi as pi

    p1, l1 = pi.reserve_port(tmp_path)
    try:
        p2, l2 = pi.reserve_port(tmp_path)
        try:
            assert p1 != p2
        finally:
            l2.close()
    finally:
        l1.close()
    p3, l3 = pi.reserve_port(tmp_path)
    try:
        assert p3 == p1
    finally:
        l3.close()


def test_preparation_cannot_replace_a_live_state(tmp_path):
    state = tmp_path / "deployment"
    with cli.deployment_lock(state):
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/coherence"),
                "prepare",
                "--state",
                str(state),
                "--archive",
                str(tmp_path / "absent.tar.xz"),
            ],
            capture_output=True,
            check=False,
            text=True,
        )
        assert result.returncode == 2
        assert "serving or being prepared" in result.stderr
        assert not (state / "patches").exists()
        assert not (state / "runtime").exists()
    with cli.deployment_lock(state):
        pass


def test_full_head_dry_run_disables_approximate_target_selection(tmp_path):
    import shlex

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/coherence"),
            "serve",
            "--dry-run",
            "--head",
            "full-bf16",
            "--state",
            str(tmp_path / "unused"),
            "--model",
            "/m",
            "--draft",
            "/d",
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    command = shlex.split(result.stdout)
    assert "RADIANCE_VERIFY_HEAD=0" in command
    assert "RADIANCE_VERIFY_HEAD=1" not in command


def test_serving_sources_move_without_changing_portable_snapshot_identity(monkeypatch):
    release = cli.release()
    serving_names = [name for name in release["patch_files"] if name.startswith("experiments/")]
    assert serving_names
    for name in serving_names:
        source = cli.integration_source(name)
        assert source.is_relative_to(cli.RUNTIME)
        assert source.is_file() and not source.is_symlink()
        assert (ROOT / name).resolve() == source
    moved_identity = cli.snapshot_identity(release)
    installed = cli.integration_source
    monkeypatch.setattr(
        cli, "integration_source", lambda name: ROOT / name if name in serving_names else installed(name)
    )
    assert cli.snapshot_identity(release) == moved_identity


def test_release_integration_manifest_covers_current_source():
    spec = cli.release()
    assert set(spec["patch_files"]) == set(spec["integration_sha256"])
    assert all(
        cli.digest(cli.integration_source(name)) == expected
        for name, expected in spec["integration_sha256"].items()
    )


def test_support_library_integrity_is_checked_on_reuse(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    (runtime / "support").mkdir(parents=True)
    library = runtime / "support/cpu.so"
    library.write_bytes(b"expected")
    expected = cli.digest(library)
    monkeypatch.setattr(cli, "verify_payload", lambda *_: {"files": {"code.py": "x"}})
    monkeypatch.setattr(
        cli,
        "release",
        lambda: {
            "manifest_sha256": "manifest",
            "support_files": {"support/cpu.so": expected},
        },
    )
    assert cli.verify_runtime(tmp_path)["files"]
    library.write_bytes(b"changed")
    with pytest.raises(ValueError, match="support library changed"):
        cli.verify_runtime(tmp_path)
