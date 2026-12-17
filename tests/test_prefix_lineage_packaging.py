from __future__ import annotations

import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from pi_client_paths import pi_client_root

ROOT = Path(__file__).resolve().parents[1]
BACKEND_MODULES = {
    "radiance_prefix_lineage.py", "radiance_prefix_runtime.py",
    "radiance_token_continuation.py", "radiance_token_continuation_runtime.py",
}


def test_runtime_export_binds_both_backend_prefix_modules(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import package_runtime as package

    source = tmp_path / "source"
    source.mkdir()
    (source / "sample.bin").write_bytes(b"synthetic serving payload")
    (source / "optimized-release.json").write_text("{}")
    support = source / "support/libhsa-runtime64.so.1.21.0"
    support.parent.mkdir()
    support.write_bytes(b"synthetic support library")
    backoff = json.loads(
        (
            ROOT / "experiments/radiance-public/rocr-poll-backoff/runtime.json"
        ).read_text()
    )
    original_digest = package.digest
    monkeypatch.setattr(
        package,
        "verify_payload",
        lambda root: {"files": {"sample.bin": original_digest(root / "sample.bin")}},
    )
    monkeypatch.setattr(
        package,
        "digest",
        lambda path: (
            backoff["library_sha256"] if path == support else original_digest(path)
        ),
    )
    output = tmp_path / "runtime.tar.xz"
    result = package.package(source, output)
    for name in BACKEND_MODULES:
        relative = "src/qwen_r9700_lab/" + name
        assert relative in result["patch_files"]
        assert (
            result["integration_sha256"][relative]
            == hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
        )
    with tarfile.open(output) as archive:
        assert set(archive.getnames()) == {
            "sample.bin",
            "optimized-release.json",
            "support/libhsa-runtime64.so.1.21.0",
        }
    # Pi is installed separately on the client, not placed in the GPU payload.
    assert not any(
        name.endswith("qwen-prefix-lineage.mjs") for name in result["patch_files"]
    )


def test_backend_install_and_source_inventory_include_prefix_modules():
    patcher = (ROOT / "experiments/radiance-public/patch_chat_snapshot.py").read_text()
    updater = (
        ROOT / "experiments/radiance-public/update_chat_snapshot_bindings.py"
    ).read_text()
    manifest = json.loads(
        (
            ROOT / "experiments/radiance-public/snapshot-abi-chat-cache-v1.json"
        ).read_text()
    )
    for name in BACKEND_MODULES:
        assert name in updater
        assert name in manifest["runtime"]["chat_storage"]["modules"]
        assert "qwen_" + name in patcher
    assert 'packages = ["src/qwen_r9700_lab"]' in (ROOT / "pyproject.toml").read_text()


@pytest.mark.parametrize(
    ("source_build", "already_installed", "build_current"),
    [
        (False, False, False),
        (False, True, False),
        (False, True, True),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ],
    ids=["legacy-fresh", "legacy-stale", "legacy-current", "source-fresh", "source-edited", "source-current"],
)
def test_portable_pi_verifies_its_runtime_before_launch(
    tmp_path, monkeypatch, source_build, already_installed, build_current
):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import coherence_pi as pi

    original_client = pi_client_root()
    client_root = tmp_path / "client"
    manifest_path = "integrations/pi/client-manifest.json"
    legacy_patchers = ["streaming-usage", "tool-call-integrity", "streaming-render"]
    sources = [manifest_path, "scripts/pi_client_restart.py", "scripts/pi_client_manifest.py"]
    if not source_build:
        sources.extend(f"scripts/patch-pi-{name}" for name in legacy_patchers)
    for name in sources:
        target = client_root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original_client / name, target)
    fixture_manifest = client_root / manifest_path
    client = json.loads(fixture_manifest.read_text())
    if source_build:
        assert client["sdk"]["patchers"] == []
        assert client["patchHelpers"] == []
        (client_root / "scripts/pi-build-from-source").touch(mode=0o755)
    else:
        client["sdk"]["patchers"] = legacy_patchers
        fixture_manifest.write_text(json.dumps(client))
    monkeypatch.setenv("COHERENCE_PI_CLIENT_ROOT", str(client_root))
    monkeypatch.chdir(tmp_path)
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    connection = {
        "abi": "a" * 64,
        "model": pi.MODEL,
        "port": 8080,
        "cache_root": "/synthetic-cache",
        "head": "global512",
    }
    (state / "connection.json").write_text(json.dumps(connection))
    pin = client["sdk"]
    installed_runtime = state / "pi" / pin["version"]
    if already_installed:
        binary = state / "bin/pi"
        binary.parent.mkdir()
        if source_build:
            entry = installed_runtime / "node_modules" / pin["package"] / pin.get("entryPoint", "dist/cli.js")
            entry.parent.mkdir(parents=True)
            entry.write_text("synthetic binary")
            entry.chmod(0o755)
            binary.symlink_to(entry)
        else:
            binary.write_text("synthetic binary")
    calls = []
    launches = []

    def run(command, **kwargs):
        calls.append(command)
        probe = not kwargs["check"]
        return SimpleNamespace(returncode=2 if probe and not build_current else 0)

    def launch(command, *, env):
        launches.append((command, env))
        return 0

    monkeypatch.setattr(pi.subprocess, "run", run)
    monkeypatch.setattr(pi.subprocess, "call", launch)
    monkeypatch.setattr(
        pi.urllib.request,
        "urlopen",
        lambda *args, **kwargs: io.StringIO(json.dumps({"data": [{"id": pi.MODEL}]})),
    )
    args = SimpleNamespace(state=state, ssh=None, search_extension=None)
    assert pi.launch(args, ["--continue"]) == 0
    extension = "/home/lewis/Dev/pi-session-search/session-search/index.mjs"
    ((command, environment),) = launches
    assert command.count(extension) == 1
    assert command[command.index(extension) - 1] == "--extension"
    settings = json.loads((state / "agents/8080/settings.json").read_text())
    assert "pi_session_search" in settings["defaultTools"]
    assert "session_search" not in settings["defaultTools"]
    names = str(client_root / "integrations/pi/qwen-tool-names.ts")
    assert command.count(names) == 1
    assert command[command.index(names) - 1] == "--extension"
    assert command.index(names) > command.index(extension)
    assert command[command.index("--exclude-tools") + 1] == "read,bash,edit,write,grep,find,ls,powershell"
    assert environment["COHERENCE_PI_CLIENT_ROOT"] == str(client_root)
    for name, path in {
        "QWEN_RADIANCE_CACHE_HELPER": "scripts/qwen-radiance-cache",
        "QWEN_RADIANCE_BACKEND_HELPER": "src/qwen_r9700_lab/radiance_backend.py",
        "QWEN_RADIANCE_ERROR_REPORT_HELPER": "src/qwen_r9700_lab/radiance_error_report.py",
        "QWEN_PI_BACKEND_LIFECYCLE": "integrations/pi/backend-lifecycle.json",
    }.items():
        assert environment[name] == str(ROOT / path)
    installers = [
        call for call in calls if Path(call[0]).name == "install-pi-coding-agent"
    ]
    assert bool(installers) is not build_current
    if source_build:
        verifier = [
            str(client_root / "scripts/pi-build-manifest"),
            "--source",
            "--check",
            "--runtime",
            str(installed_runtime),
            "--patch-root",
            str(client_root),
        ]
        assert (verifier in calls) is already_installed
        assert not any(Path(call[0]).name.startswith("patch-pi-") for call in calls)
    else:
        for name in legacy_patchers:
            assert [
                str(client_root / "scripts" / f"patch-pi-{name}"),
                "--check",
                str(installed_runtime),
            ] in calls
    installer_source = (ROOT / "scripts/install-pi-coding-agent").read_text()
    assert 'run_runtime_patches --apply "$stage_path"' in installer_source
    assert 'run_runtime_patches --apply "$runtime"' in installer_source
