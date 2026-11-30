"""Build standalone operator candidates from the exact qualified sources, without a GPU."""

import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"qualified source changed at {old!r}")
    return text.replace(old, new)


def norm_source(src):
    # Only change the destination address and zero-fill fragment padding.
    src = replace(
        src,
        "long sx, long sr, float eps) {",
        "long sx, long sr, float eps, int rows) {",
    )
    src = replace(
        src,
        "  __shared__ float partial[THREADS];\n  __shared__ float inverse;",
        """  const int tile = (row / 16) * (16 * WIDTH) + (row % 16) * 8;
  if (row >= rows) {
    for (int col = tid; col < WIDTH; col += THREADS)
      q[tile + (col / 16) * 256 + ((col / 8) % 2) * 128 + col % 8] = 0;
    return;
  }
  __shared__ float partial[THREADS];
  __shared__ float inverse;""",
    )
    src = replace(
        src,
        "q[row * WIDTH + vector * 4 + j]",
        "q[tile + (vector / 4) * 256 + ((vector / 2) % 2) * 128 + (vector % 2) * 4 + j]",
    )
    src = replace(src, "qwen_stock_fp8_norm(", "qwen_prefill_tiled_norm(")
    for res in ("true", "false"):
        src = replace(
            src,
            f"norm_quant<{res}, T>), dim3(rows)",
            f"norm_quant<{res}, T>), dim3((rows + 15) / 16 * 16)",
        )
    for carry in ("(uint16_t*)carry", "nullptr"):
        src = replace(src, f"{carry}, sx, sr, eps)", f"{carry}, sx, sr, eps, rows)")
    return src


def bank_kernel(source):
    node = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "prepared_scan"
    )
    kernel = "\n".join(
        source.splitlines()[node.decorator_list[0].lineno - 1 : node.end_lineno]
    )
    kernel = replace(kernel, "def prepared_scan(", "def indexed_scan(")
    kernel = replace(
        kernel,
        "    states,\n",
        "    slots,\n    resumed,\n    stride_bank: tl.constexpr,\n    num_slots: tl.constexpr,\n",
    )
    kernel = replace(
        kernel,
        "state = tl.load(initial + offsets).to(tl.float32)",
        """slot = tl.load(slots).to(tl.int64)
    valid = (slot >= 0) & (slot < num_slots)
    tl.device_assert(valid, "GDN prefill index outside state bank")
    if not valid:
        return
    start = tl.load(resumed) != 0
    address = initial + slot * stride_bank + offsets
    state = tl.load(address, mask=start, other=0.0).to(tl.float32)""",
    )
    kernel = replace(
        kernel, "tl.store(states + offsets, state)", "tl.store(address, state)"
    )
    return "from vllm.triton_utils import tl, triton\n\n\n" + kernel + "\n"


def build(source, output):
    output.mkdir(exist_ok=True, parents=True)
    norm = source / "stock_fp8_epilogue.hip"
    scan = source / "prepared_prefill_scan.py"
    hip = output / "prefill_tiled_norm.hip"
    hip.write_text(norm_source(norm.read_text()))
    indexed = output / "prefill_indexed_kernel.py"
    indexed.write_text(bank_kernel(scan.read_text()))
    so = output / "prefill_tiled_norm.so"
    subprocess.run(
        [
            "/opt/rocm/bin/hipcc",
            "-O3",
            "-std=c++17",
            "--offload-arch=gfx1201",
            "-shared",
            "-fPIC",
            "-ffp-contract=off",
            "-mcumode",
            "-cuid=prefill_tiled_norm",
            str(hip),
            "-o",
            str(so),
        ],
        check=True,
    )
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (norm, scan, hip, indexed, so)
    }
    (output / "prefill-build.json").write_text(json.dumps(hashes, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.output)
