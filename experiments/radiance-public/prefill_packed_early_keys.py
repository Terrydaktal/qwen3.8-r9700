"""Experiment: start next FP8 K loads at the end of QK on packed deep prefill.

The existing packed kernel stages K for the next tile after V is published.
Issue that tile's global reads earlier and retain its original LDS store/barrier
position. Short context and BF16 keep the qualified scheduling.
"""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from prefill_attention_alignment import digest, replace

from qwen_r9700_lab.diagnostic_contract import authenticate, seal


def transform(source):
    short, deep = source.split("namespace coherence_packed {")
    deep = replace(
        deep,
        "    auto stageK = [&](int k0, const int* blk) {",
        """
    static_assert(TILE == 16 && HEAD_DIM == 256 && MT == 1);
    constexpr int KWORDS = TILE * (HEAD_DIM / 8), KREGS = (KWORDS + NTHR - 1) / NTHR;
    uint2 kreg[KREGS];
    auto fetchNextK = [&](int k0, const int* blk) {
        #pragma unroll
        for (int r = 0; r < KREGS; ++r) {
            const int i = tid + r * NTHR;
            if (i < KWORDS) {
                const int key = i / (HEAD_DIM / 8), ch = i % (HEAD_DIM / 8);
                const int kk = min(k0 + key, ctx - 1);
                const int kb = BTS ? blk[(kk - k0) / BS] : bt[kk / BS];
                const size_t o = (size_t)kb * a.kv_block_stride
                               + (size_t)kvh * a.kv_head_stride + (size_t)(kk % BS) * (2 * HEAD_DIM);
                kreg[r] = *(const uint2*)((const uint8_t*)a.kv + o + ch * 8);
            }
        }
    };
    auto storeNextK = [&]() {
        #pragma unroll
        for (int r = 0; r < KREGS; ++r) {
            const int i = tid + r * NTHR;
            if (i < KWORDS) {
                const int key = i / (HEAD_DIM / 8), ch = i % (HEAD_DIM / 8);
                uint16_t* kd = &sK[key * KSTR + ch * 8];
                uint32_t w4[4];
                fp8x8_to_16x4w<QD>(kreg[r], w4);
                *(uint2*)kd = make_uint2(w4[0], w4[1]);
                *(uint2*)(kd+4) = make_uint2(w4[2], w4[3]);
            }
        }
    };
    auto stageK = [&](int k0, const int* blk) {""",
    )
    deep = replace(
        deep,
        "            float sc[8];",
        """            if constexpr (!KVP) {
                if (ti + 1 < t_hi) fetchNextK(k0 + TILE, blkn);
            }
            float sc[8];""",
    )
    deep = replace(
        deep,
        "        if (ti + 1 < t_hi) stageK(k0 + TILE, blkn);",
        """        if (ti + 1 < t_hi) {
            if constexpr (KVP) stageK(k0 + TILE, blkn);
            else storeNextK();
        }""",
    )
    return short + "namespace coherence_packed {" + deep


def build(parent, output):
    receipt = json.loads((parent / "build.json").read_text())
    authenticate(receipt)
    if not receipt.get("key_staged_during_values") or receipt["adaptive_context"] != 16384:
        raise ValueError("expected the qualified hybrid packed parent")
    for name, checksum in receipt["files"].items():
        if Path(name).name != name or digest(parent / name) != checksum:
            raise ValueError("parent build identity changed")
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in receipt["files"]:
        if name.endswith(".h"):
            shutil.copyfile(parent / name, output / name)
    src = output / "aligned-prefill.hip"
    src.write_text(transform((parent / src.name).read_text()))
    command = [
        "/opt/rocm/bin/hipcc",
        "-O3",
        "-std=c++17",
        "--offload-arch=gfx1201",
        "-shared",
        "-fPIC",
        "-ffp-contract=off",
        "-cuid=coherence_prefill_" + digest(src),
        str(src),
        "-o",
        str(output / "candidate.so"),
    ]
    subprocess.run(command, check=True)
    shutil.copyfile(__file__, output / "generator.py")
    receipt["parent_build_sha256"] = receipt.pop("sha256")
    receipt.update(
        command=command,
        early_register_k=True,
        generator_sha256=digest(__file__),
        files={
            name: digest(output / name)
            for name in (
                *[n for n in receipt["files"] if n.endswith(".h")],
                src.name,
                "candidate.so",
                "generator.py",
            )
        },
    )
    (output / "build.json").write_text(json.dumps(seal(receipt), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    build(args.parent, args.output)
