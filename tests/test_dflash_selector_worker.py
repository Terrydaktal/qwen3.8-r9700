import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save


@pytest.fixture
def worker(monkeypatch):
    base = ModuleType("dflash_acceptance_worker")
    base.Worker = object
    monkeypatch.setitem(sys.modules, base.__name__, base)
    path = (
        Path(__file__).resolve().parents[1]
        / "experiments/radiance-public/dflash_selector_worker.py"
    )
    spec = importlib.util.spec_from_file_location("dflash_selector_worker", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def artifact(worker, tmp_path, *, wrong_baseline=False, repeated_ids=False):
    original = torch.arange(8, dtype=torch.bfloat16).reshape(2, 4)
    projection = original + 1
    tables = SimpleNamespace(
        predecessor_codebook=torch.arange(6, dtype=torch.bfloat16).reshape(3, 2),
        successor_codebook=torch.arange(8, dtype=torch.bfloat16).reshape(4, 2),
    )
    metadata = {
        "format": worker.FULL_FORMAT,
        "baseline_weight_sha256": worker.digest_weight(original),
        "projection_weight_sha256": worker.digest_weight(projection),
    }
    tensors = {worker.WEIGHT_KEY: projection}
    for name in worker.CODEBOOKS:
        ids = torch.tensor([0, 0 if repeated_ids else 2])
        native = getattr(tables, f"{name}_codebook")[ids]
        tensors[f"{name}_ids"] = ids
        tensors[f"{name}_codebook"] = native + 1
        metadata[f"baseline_{name}_rows_sha256"] = (
            "0" * 64 if wrong_baseline else worker.digest_weight(native)
        )
    data = save(tensors, metadata)
    path = tmp_path / "full.safetensors"
    path.write_bytes(data)
    return path, hashlib.sha256(data).hexdigest(), original, tables


def test_switch_changes_both_codebooks_and_restores_storage(worker, tmp_path):
    path, digest, baseline, tables = artifact(worker, tmp_path)
    initial = [getattr(tables, f"{name}_codebook").clone() for name in worker.CODEBOOKS]
    weights, patches = worker.load_selector(path, digest, baseline, tables)
    instance = worker.Worker()
    instance._selector_weight = baseline.clone()
    instance._active_selector_arm = "control"
    instance._selector_arms = {
        "control": (baseline, None, ()),
        digest: (weights, None, patches),
    }
    pointers = [item[0].data_ptr() for item in patches]
    instance._use_selector_arm(digest)
    assert torch.equal(instance._selector_weight, weights)
    for table, ids, old, new in patches:
        assert torch.equal(table[ids], new)
        assert not torch.equal(old, new)
    instance._use_selector_arm("control")
    assert torch.equal(instance._selector_weight, baseline)
    assert [item[0].data_ptr() for item in patches] == pointers
    assert all(
        torch.equal(item[0], before)
        for item, before in zip(patches, initial, strict=True)
    )


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"wrong_baseline": True}, "different baseline"),
        ({"repeated_ids": True}, "invalid predecessor"),
    ],
)
def test_selector_patch_rejects_wrong_sources_and_repeated_ids(
    worker, tmp_path, options, message
):
    path, digest, baseline, tables = artifact(worker, tmp_path, **options)
    with pytest.raises(ValueError, match=message):
        worker.load_selector(path, digest, baseline, tables)
