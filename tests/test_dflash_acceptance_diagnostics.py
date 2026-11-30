"""Verify reached-prefix accounting and isolation of sampled diagnostics."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def diagnostics():
    path = (
        Path(__file__).resolve().parents[1]
        / "experiments/radiance-public/dflash_acceptance_diagnostics.py"
    )
    spec = importlib.util.spec_from_file_location("dflash_acceptance_diagnostics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    # The target logits already have all sampling filters and target temperature.
    target = torch.tensor([[0.5, 0.3, 0.2, 0.0]] * 3).log()
    draft = torch.tensor([[0.2, 0.8, 0.0, 0.0]] * 3).log() * 0.3
    ids = torch.tensor([[1, 0]] * 3)
    chosen = torch.tensor([0, 1, 0])
    return target, draft, ids, chosen, torch.tensor(2), 0.3


def test_measures_post_filter_target_overlap_on_the_reached_prefix(diagnostics):
    stats = diagnostics.Diagnostics(3, 2)
    stats.configure(True, proposal_temperature=0.55, sample_limit=1)
    stats.record_shadow_candidates("bf16", torch.tensor([[0, 2]] * 3 + [[0, 3]] * 3))
    stats.record(*fixture())
    stats.record(*fixture())
    receipt = stats.snapshot()
    counts = [(row["reached"], row["accepted"]) for row in receipt["positions"]]
    assert counts == [(2, 2), (2, 0), (0, 0)]
    first = receipt["positions"][0]
    assert first["target_shortlist_mass"] == pytest.approx(0.8)
    assert first["overlap"] == pytest.approx(0.5)
    assert first["missing_mass"] == pytest.approx(0.2)
    assert first["selector_loss"] == pytest.approx(0.3)
    shadow = receipt["shadow_positions"]["bf16"][0]
    assert shadow["target_shortlist_mass"] == pytest.approx(0.7)
    assert len(receipt["rounds"]) == 1
    assert receipt["rounds"][0]["accepted"] == 1
    row = receipt["rounds"][0]["positions"][0]
    assert row["logits"] == pytest.approx(
        (torch.tensor([0.8, 0.2]).log() * 0.55).tolist()
    )
    assert row["target_probability"] == pytest.approx([0.3, 0.5])
    assert row["candidate_ranks"] == [0, 1]
    assert row["proposal_index"] == 1
    assert receipt["rounds"][0]["positions"][1]["proposal_index"] == 0
    assert json.loads(json.dumps(receipt, allow_nan=False)) == receipt


def test_lookup_point_mass_and_invalid_placeholder(diagnostics):
    stats = diagnostics.Diagnostics(3, 2)
    stats.configure(True, sample_limit=2)
    target, _, _, _, _, temperature = fixture()
    point_mass = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * 3).log()
    # Include a duplicate index and a cached ID whose logit is cleared.
    ids = torch.tensor([[2, 2], [2, 1], [0, 1]])
    stats.record(target, point_mass, ids, torch.tensor([2, 2, -1]), 3, temperature)
    receipt = stats.snapshot()
    assert receipt["positions"][0]["reached"] == 0
    assert receipt["point_mass_positions"][0]["target_shortlist_mass"] == pytest.approx(
        0.2
    )
    assert receipt["point_mass_positions"][1]["overlap"] == pytest.approx(0.2)
    assert receipt["point_mass_positions"][2]["reached"] == 0
    assert receipt["rounds"] == []


def test_untracked_probability_mass_detected(diagnostics):
    stats = diagnostics.Diagnostics(3, 2)
    stats.configure(True)
    target, draft, ids, proposed, emitted, temperature = fixture()
    draft[0, 2] = 0.0
    stats.record(target, draft, ids, proposed, emitted, temperature)
    with pytest.raises(RuntimeError, match="1 reached draft positions"):
        stats.snapshot()


def test_hook_uses_verifier_return_value_and_supports_reconfiguration(diagnostics):
    target, draft, ids, proposed, emitted, temperature = fixture()
    placeholder = torch.zeros(1, target.shape[-1])
    target = torch.cat((target, placeholder))
    draft = torch.stack((torch.zeros_like(draft), draft))
    ids = torch.stack((torch.zeros_like(ids), ids))
    expected = (target, torch.tensor([[1, 2]]), emitted.unsqueeze(0))

    def verify(*args):
        assert args[0] is placeholder
        return expected

    rejection = SimpleNamespace(
        _verify=verify,
        synthetic_conditional_rates=None,
        use_block_verification=False,
        sampler=SimpleNamespace(
            sampling_states=SimpleNamespace(
                temperature=SimpleNamespace(np=[0.0, temperature])
            )
        ),
    )
    runner = SimpleNamespace(
        speculator=SimpleNamespace(
            _cached_candidate_ids=ids,
            draft_logits=draft,
            num_speculative_steps=3,
            selector_top_k=2,
        ),
        rejection_sampler=rejection,
        adaptive_verification=None,
    )
    # Only shape metadata is used from the input logits. Use intentionally
    # unrelated values to distinguish the hook from pre-filter estimation.
    placeholder = torch.ones_like(target)
    args = (
        placeholder,
        draft,
        torch.cat((torch.tensor([0]), proposed)),
        None,
        None,
        None,
        np.array([1]),
        None,
        None,
    )
    stats = diagnostics.install(runner)
    assert rejection._verify(*args) is expected
    assert stats.snapshot()["positions"][0]["reached"] == 0
    stats.configure(True)
    assert rejection._verify(*args) is expected
    assert stats.snapshot()["positions"][0]["overlap"] == pytest.approx(0.5)
    rejection.use_block_verification = True
    with pytest.raises(RuntimeError, match="dense token-level"):
        rejection._verify(*args)
    stats.configure(False)
    assert rejection._verify(*args) is expected
    assert stats.snapshot()["positions"][0]["reached"] == 0
