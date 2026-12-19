"""Compare a candidate and installed reader on copies of production blocks."""

import argparse
import hashlib
import importlib.util
import json
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def qualify(installed, candidate, snapshots):
    baseline = module("installed", installed)
    variant = module("candidate", candidate)
    with tempfile.TemporaryDirectory() as temp:
        chat = {"id": "a" * 64, "generation": "b" * 64}
        original = baseline.ChatStore(temp, chat)
        original.activate()
        keys = []
        for path in snapshots.rglob("*.qkv"):
            if path.is_symlink() or not path.is_file():
                continue
            with path.open("rb") as f:
                header = f.read(baseline.HEADER.size)
            if len(header) != baseline.HEADER.size:
                continue
            _, n, _ = baseline.HEADER.unpack(header)
            if n != 27000832 or path.stat().st_size > n + len(header):
                continue
            key = f"g0-{len(keys):064x}.qkv"
            shutil.copyfile(path, original.path(key))
            keys.append(key)
            if len(keys) == 8:
                break
        if len(keys) != 8:
            raise ValueError("Need eight production blocks")
        expected = None
        for mod in (baseline, variant):
            reads, checks = [], []
            for _ in range(5):
                store = mod.ChatStore(temp, chat)
                start = time.perf_counter()
                result = store.prepare_publication(keys, n)
                checks.append(time.perf_counter() - start)
                if (
                    sorted(result["verified"]) != keys
                    or result["invalid"]
                    or result["missing"]
                ):
                    raise ValueError("Incomplete block verification")
                start = time.perf_counter()
                hashes = [hashlib.sha256(b).digest() for b in store.read_many(keys, n)]
                reads.append(time.perf_counter() - start)
                if len(hashes) != len(keys) or (expected and expected != hashes):
                    raise ValueError("Restored block mismatch")
                expected = hashes
            print(
                json.dumps(
                    dict(
                        reader=mod.__name__,
                        blocks=len(keys),
                        verify_ms=round(statistics.median(checks) * 1000, 2),
                        read_and_digest_ms=round(statistics.median(reads) * 1000, 2),
                    )
                )
            )
        original.path(keys[0]).write_bytes(b"damaged")
        original.path(keys[-1]).unlink()
        result = variant.ChatStore(temp, chat).prepare_publication(keys, n)
        if result["invalid"] != [keys[0]] or result["missing"] != [keys[-1]]:
            raise ValueError("Failed corruption and loss checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("installed", "candidate", "snapshots"):
        parser.add_argument(key, type=Path)
    qualify(**vars(parser.parse_args()))
