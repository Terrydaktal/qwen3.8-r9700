import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "drafter_operator_candidates", ROOT / "experiments/radiance-public/drafter_operator_candidates.py"
)
candidates = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(candidates)


def test_only_requested_decode_shape_is_routed():
    def original(m, n, k):
        return {"BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "NUM_KSPLIT": 1, "num_warps": 4}

    kernels = SimpleNamespace(_ps_cfg=original)
    candidates.install_gemm_configs(kernels, {(8, 34816, 5120): "bn64_w2"})
    assert kernels._ps_cfg(8, 34816, 5120) == {**original(8, 34816, 5120), "BLOCK_SIZE_N": 64, "num_warps": 2}
    for m, n, k in ((7, 34816, 5120), (8, 5120, 17408), (64, 34816, 5120)):
        assert kernels._ps_cfg(m, n, k) == original(m, n, k)
    with pytest.raises(ValueError):
        candidates.install_gemm_configs(kernels, {})


def test_other_drafter_head_consumers_retain_dense_kernel_default(tmp_path):
    source = ROOT / "radiance_drafthead.py"
    generated = tmp_path / "variant.py"
    candidates.write_draft_head(source, generated)
    tree = ast.parse(generated.read_text())
    functions = {item.name: item for item in ast.walk(tree) if isinstance(item, ast.FunctionDef)}
    kernel = functions["_draft_head_int2"]
    assert kernel.args.args[-1].arg == "STORE_DENSE"
    assert ast.literal_eval(kernel.args.defaults[-1]) is True
    unchanged = {item.name: item for item in ast.walk(ast.parse(source.read_text())) if isinstance(item, ast.FunctionDef)}
    for name in ("_emit", "_rerank_exact", "_quantize_head_now"):
        assert ast.dump(functions[name]) == ast.dump(unchanged[name])
    with pytest.raises(ValueError):
        candidates.write_draft_head(source, source)
    with pytest.raises(ValueError):
        candidates.draft_head_source(generated.read_text())
