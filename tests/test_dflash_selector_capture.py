"""Check that sampled selector traces bind native rows to the verified prefix."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def modules():
    def load(name):
        path = (
            Path(__file__).resolve().parents[1]
            / f"experiments/radiance-public/{name}.py"
        )
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load("dflash_selector_capture"), load("dflash_acceptance_diagnostics")


def setup_capture(modules):
    capture_module, diagnostic_module = modules
    codebook = torch.tensor(
        [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], dtype=torch.bfloat16
    )
    selector = torch.nn.Module()
    selector.predecessor_codebook = codebook
    selector.successor_codebook = codebook + 10
    selector.hidden_projection = torch.nn.Linear(4, 2, bias=False, dtype=torch.bfloat16)
    spec = SimpleNamespace(
        model=SimpleNamespace(model=SimpleNamespace(candidate_selector=selector)),
        num_speculative_steps=3,
        selector_top_k=2,
        input_buffers=SimpleNamespace(input_ids=torch.tensor([2, 0, 0, 0])),
        _anchor_indices=torch.tensor([0, 3]),
        sample_idx_mapping=torch.tensor([1, 1, 1, -1, -1, -1]),
        sample_pos=torch.tensor([81, 82, 83, 0, 0, 0]),
    )
    diagnostics = diagnostic_module.Diagnostics(3, 2)
    capture = capture_module.SelectorCapture(spec)
    diagnostics.training_capture = capture
    diagnostics.configure(True)
    capture.configure(1, 0.55)
    ids = torch.tensor([[1, 0]] * 3)
    hidden = torch.arange(24, dtype=torch.bfloat16).view(6, 4)
    unary = torch.tensor([[0.75, 0.25]] * 6, dtype=torch.bfloat16)
    capture.stage_inputs(hidden, torch.cat((ids, ids + 2)), unary)
    staged_scores = torch.tensor(
        [
            [
                [[1.0, 2.0], [1.0, 2.0]],
                [[2.0, 1.0], [3.0, 4.0]],
                [[1.0, 2.0], [1.0, 2.0]],
            ]
        ],
        dtype=torch.bfloat16,
    )
    capture.stage_edges(torch.cat((staged_scores, torch.zeros_like(staged_scores))))
    target = torch.tensor([[0.5, 0.3, 0.2, 0.0]] * 3).log()
    base = torch.tensor([[2.0, 1.0], [4.0, 3.0], [2.0, 1.0]]) * (0.30 / 0.55)
    draft = torch.cat((base, torch.full_like(base, -torch.inf)), dim=1)
    values = (
        target,
        draft,
        ids,
        torch.tensor([0, 1, -1], dtype=torch.int32),
        torch.tensor(2),
        0.3,
    )
    return capture, diagnostics, values


def test_saves_two_matched_rows_with_the_actual_predecessor(modules, tmp_path):
    safetensors = pytest.importorskip("safetensors")
    capture, diagnostics, values = setup_capture(modules)
    diagnostics.record(
        *values, verify_context=(1, torch.tensor(2), torch.tensor([81, 82, 83]))
    )
    diagnostics.record(
        *values, verify_context=(1, torch.tensor(2), torch.tensor([81, 82, 83]))
    )
    out = tmp_path / "samples"
    out.mkdir(mode=0o700)
    receipt = capture.write(out, "reasoning.safetensors")
    assert receipt["rounds"] == 1
    assert receipt["rows"] == 2
    path = Path(receipt["path"])
    assert path.stat().st_mode & 0o777 == 0o600
    with safetensors.safe_open(path, framework="pt", device="cpu") as shard:
        assert shard.metadata()["format"] == modules[0].FORMAT
        assert shard.get_tensor("projection_weight").dtype == torch.bfloat16
        assert shard.get_tensor("hidden_states").tolist() == [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
        ]
        assert shard.get_tensor("baseline_logits").tolist() == [[1, 2], [3, 4]]
        predecessor_ids = shard.get_tensor("predecessor_ids")
        candidate_ids = shard.get_tensor("candidate_ids")
        assert predecessor_ids.dtype == candidate_ids.dtype == torch.int64
        assert predecessor_ids.tolist() == [2, 0]
        assert candidate_ids.tolist() == [[1, 0], [1, 0]]
        assert shard.get_tensor("predecessor_codes").tolist() == [[4, 5], [0, 1]]
        assert shard.get_tensor("successor_codes").tolist() == [
            [[12, 13], [10, 11]],
            [[12, 13], [10, 11]],
        ]
        assert shard.get_tensor("target_probability")[0].tolist() == pytest.approx(
            [0.3, 0.5]
        )
        assert shard.get_tensor("candidate_mask").tolist() == [
            [True, True],
            [True, True],
        ]
        assert shard.get_tensor("position").tolist() == [0, 1]
        assert shard.get_tensor("round").tolist() == [0, 0]
    with pytest.raises(FileExistsError):
        capture.write(out, "reasoning.safetensors")


def test_rejects_wrong_alignment_and_wrong_law(modules):
    capture, diagnostics, values = setup_capture(modules)
    with pytest.raises(RuntimeError, match="do not match the verified draft"):
        diagnostics.record(
            *values, verify_context=(1, torch.tensor(2), torch.tensor([83, 84, 85]))
        )
    capture.configure(1, 0.75)
    with pytest.raises(RuntimeError, match="scores do not match the proposal law"):
        diagnostics.record(
            *values, verify_context=(1, torch.tensor(2), torch.tensor([81, 82, 83]))
        )
    assert not capture.records


def test_packed_projection_requires_bound_source(modules, tmp_path):
    safetensors = pytest.importorskip("safetensors")
    capture, diagnostics, values = setup_capture(modules)
    diagnostics.record(
        *values, verify_context=(1, torch.tensor(2), torch.tensor([81, 82, 83]))
    )
    projection = capture.selector.hidden_projection
    source = projection.weight.detach().clone()
    projection.weight = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16))
    projection.quant_method = SimpleNamespace()
    out = tmp_path / "samples"
    out.mkdir(mode=0o700)
    with pytest.raises(RuntimeError, match="pinned BF16 source projection"):
        capture.write(out, "packed.safetensors")
    capture.projection_provider = lambda: source
    receipt = capture.write(out, "packed.safetensors")
    assert receipt["projection_storage"] == "provided_source_bf16"
    assert receipt["live_projection_method"] == "SimpleNamespace"
    with safetensors.safe_open(
        receipt["path"], framework="pt", device="cpu"
    ) as archive:
        assert torch.equal(archive.get_tensor("projection_weight"), source)
