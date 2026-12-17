"""Stage a Radiance runtime overlay without changing the deployed release pins."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPO = BASE.parent.parent
RUNTIME = REPO / "runtime/radiance"
MANIFEST = "snapshot-abi-chat-cache-v1.json"
LAUNCHER = "launch_public_clean_snapshot_server.sh"
FRONTEND = "pi-radiance-launch-helper"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(output, candidate_path=BASE / "cache-preview-release.json"):
    parent_bytes = (RUNTIME / MANIFEST).read_bytes()
    parent = digest(parent_bytes)
    manifest = json.loads(parent_bytes)
    candidate = json.loads(candidate_path.read_bytes())
    if candidate["parent_runtime_abi"] != parent:
        raise ValueError("overlay candidate is bound to a different runtime")
    runtime = manifest["runtime"]
    chat_modules = runtime["chat_storage"]["modules"]
    release_modules = runtime["release_files"]
    new_chat_modules = set(candidate.get("new_chat_modules", ()))
    if new_chat_modules & (chat_modules.keys() | release_modules.keys()) or (
        new_chat_modules - candidate["files"].keys()
    ):
        raise ValueError("invalid new chat storage module inventory")
    files = {}
    for name, expected in candidate["files"].items():
        is_chat_module = name in chat_modules or name in new_chat_modules
        if Path(name).name != name or not (is_chat_module or name in release_modules):
            raise ValueError(f"unexpected overlay module: {name}")
        source = REPO / "src/qwen_r9700_lab" / name
        if not source.is_file():
            source = RUNTIME / name
        if source.is_symlink() or digest(source.read_bytes()) != expected:
            raise ValueError(f"overlay module differs from candidate: {name}")
        files[name] = source
        inventory = chat_modules if is_chat_module else release_modules
        inventory[name] = expected
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode()
    abi = digest(manifest_bytes)
    old_launcher = (RUNTIME / LAUNCHER).read_bytes()
    old_frontend = (REPO / "scripts" / FRONTEND).read_text()
    old_launcher_pin = digest(old_launcher)
    launcher = old_launcher.decode().replace(
        f"readonly abi_id={parent}\n", f"readonly abi_id={abi}\n"
    )
    frontend = old_frontend.replace(
        f"readonly SNAPSHOT_ABI={parent}\n", f"readonly SNAPSHOT_ABI={abi}\n"
    )
    frontend = frontend.replace(
        f"readonly REMOTE_LAUNCHER_SHA256={old_launcher_pin}\n",
        f"readonly REMOTE_LAUNCHER_SHA256={digest(launcher.encode())}\n",
    )
    if (
        f"readonly abi_id={abi}\n" not in launcher
        or f"readonly SNAPSHOT_ABI={abi}\n" not in frontend
    ):
        raise ValueError("deployment launchers do not match the base release")
    if f"readonly REMOTE_LAUNCHER_SHA256={digest(launcher.encode())}\n" not in frontend:
        raise ValueError("deployment launcher hash does not match the base release")

    output.mkdir(mode=0o700)
    modules = output / "radiance-vllm-mxfp4"
    modules.mkdir()
    for name, source in files.items():
        shutil.copyfile(source, modules / name)
    for name, value, mode in (
        (MANIFEST, manifest_bytes, 0o600),
        (LAUNCHER, launcher.encode(), 0o700),
        (FRONTEND, frontend.encode(), 0o700),
    ):
        target = output / name
        target.write_bytes(value)
        target.chmod(mode)
    return {
        "parent_runtime_abi": parent,
        "runtime_abi": abi,
        "data_abi": manifest["storage"]["data_abi"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--candidate", type=Path, default=BASE / "cache-preview-release.json")
    args = parser.parse_args()
    print(json.dumps(prepare(args.output, args.candidate), indent=2))
