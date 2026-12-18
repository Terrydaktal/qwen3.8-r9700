"""Time verified snapshot writes, prepares, restores and native prefix comparisons."""

import json, os, statistics, tempfile, time
from array import array
from pathlib import Path
from qwen_r9700_lab import radiance_cache as c, radiance_prefix_lineage as lineage
from snapshot_cpu_candidates import fast_comparison
from materialize_snapshot_candidates import build
import importlib.util
import sys
from cache_buffer_views import reader_variant


def timed(f):
    t = time.perf_counter()
    v = f()
    return (time.perf_counter() - t) * 1000, v


def alternating(functions):
    result = {key: [] for key in functions}
    for repeat in range(5):
        for key in functions if repeat % 2 == 0 else reversed(functions):
            ms, _ = timed(functions[key])
            result[key].append(ms)
    return {key: statistics.median(times) for key, times in result.items()}


def run():
    result = {}
    fast = fast_comparison(lineage.compare_sequences)
    for n in (60000, 200000, 320000):
        a = array("i", range(n))
        b = array("i", a)
        b.append(123)
        for diff in (None, 0, n // 2, n - 1):
            if diff is not None:
                b[diff] = -1
            assert fast(a, b, prefix=True) == lineage.compare_sequences(
                a, b, prefix=True
            )
            if diff is not None:
                b[diff] = a[diff]
        result[f"prefix_{n}"] = alternating(
            {
                name: lambda f=f: f(a, b, prefix=True)
                for name, f in (
                    ("reference", lineage.compare_sequences),
                    ("candidate", fast),
                )
            }
        )
    n = 27000832
    keys = [f"g0-{i:064x}.qkv" for i in range(8)]
    reader = reader_variant(c.ChatStore.read_many)
    def read3(store,keys,size):
        return reader(store,keys,size,workers=3)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "build"
        build(Path(c.__file__).parent, directory)
        spec = importlib.util.spec_from_file_location(
            "benchmark_snapshot_variant", directory / "radiance_cache.py"
        )
        candidate = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = candidate
        spec.loader.exec_module(candidate)
        read4 = candidate.ChatStore.read_many
        verifier = candidate.ChatStore.prepare_publication
        promoted = hasattr(c,"_BUFFER_POOL")
        writer = candidate.ChatStore.write_many
        store = c.ChatStore(tmp, {"id": "a" * 64, "generation": "b" * 64})
        store.activate()
        for raw in (False, True):
            data = os.urandom(n if raw else n // 2).ljust(n, b"\0")
            for name, f in (("base", c.ChatStore.write_many), ("candidate", writer)):

                def write(f=f):
                    for k in keys:
                        store.path(k).unlink(missing_ok=True)
                    assert f(store, ((k, memoryview(data)) for k in keys))

                if name == "base":
                    funcs = {"base": write}
                else:
                    funcs[name] = write
            if promoted:
                funcs={"current":funcs["base"]}
            result[f"write_raw={raw}"] = alternating(funcs)
            assert store.path(keys[0]).read_bytes() == c.encode_block(data)

            def verify(f):
                store._verified.clear()
                r = f(store, keys, n)
                assert not r["invalid"] and len(r["verified"]) == len(keys)

            result[f"verify_raw={raw}"] = alternating({"current":lambda:verify(verifier)} if promoted else
                {
                    k: lambda f=f: verify(f)
                    for k, f in (
                        ("base", c.ChatStore.prepare_publication),
                        ("candidate", verifier),
                    )
                }
            )
            dest = bytearray(n)

            def read(f):
                for chunk in f(store, keys, n):
                    dest[:] = chunk
                assert dest == data

            result[f"read_raw={raw}"] = alternating(
                {k: lambda f=f: read(f) for k, f in (("three", read3), ("four", read4))}
            )
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2), flush=True)
