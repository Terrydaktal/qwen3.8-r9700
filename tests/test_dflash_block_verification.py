"""CPU checks for pinned block-verifier dispatch and fallback."""

import hashlib
import importlib.util
import inspect
import json
import shlex
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC_DECODE = "vllm.v1.worker.gpu.spec_decode"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def block():
    return load(
        "dflash_block_verification",
        "experiments/radiance-public/dflash_block_verification.py",
    )


def rejection_sample(*args, use_block_verification):
    assert not use_block_verification
    return "stock"


def test_selector_dispatch_is_scoped_to_eligible_batches(monkeypatch, block):
    class RejectionSampler:
        num_speculative_steps = 7
        synthetic_conditional_rates = None
        use_block_verification = False
        sampler = SimpleNamespace(
            sampling_states=SimpleNamespace(any_greedy=lambda slots: 0 in slots)
        )

        def _verify(self):
            return rejection_sample(use_block_verification=self.use_block_verification)

    class DFlash2Speculator:
        draft_logits = object()

    sampler = RejectionSampler()

    def sample(hidden_states, input_batch, grammar_output):
        result = sampler._verify()
        if hidden_states == "fail":
            raise RuntimeError(result)
        return result

    dispatch = ModuleType(SPEC_DECODE)
    dispatch.rejection_sampler = SimpleNamespace(
        RejectionSampler=RejectionSampler, __file__="sampler"
    )
    drafter = ModuleType(f"{SPEC_DECODE}.dflash2")
    drafter.speculator = SimpleNamespace(
        DFlash2Speculator=DFlash2Speculator, __file__="draft"
    )
    monkeypatch.setitem(sys.modules, SPEC_DECODE, dispatch)
    monkeypatch.setitem(sys.modules, drafter.__name__, drafter)
    monkeypatch.setattr(block, "verified_source", lambda path, digest: "")

    def block_sampler(*args, use_block_verification):
        assert use_block_verification
        return "block"

    monkeypatch.setattr(block, "load_block_sampler", lambda: block_sampler)
    runner = SimpleNamespace(
        rejection_sampler=sampler, speculator=DFlash2Speculator(), sample=sample
    )
    set_enabled = block.install(runner)
    sampled = SimpleNamespace(num_draft_tokens=7, idx_mapping_np=[1])
    greedy = SimpleNamespace(num_draft_tokens=7, idx_mapping_np=[0])
    prefill = SimpleNamespace(num_draft_tokens=0, idx_mapping_np=[1])
    assert runner.sample(None, sampled, None) == "block"
    assert runner.sample(None, sampled, object()) == "stock"
    assert runner.sample(None, greedy, None) == "stock"
    assert runner.sample(None, prefill, None) == "stock"
    with pytest.raises(RuntimeError, match="block"):
        runner.sample("fail", sampled, None)
    assert sampler._verify() == "stock"
    assert set_enabled(False) is False
    assert runner.sample(None, sampled, None) == "stock"
    assert set_enabled(True) is True
    assert runner.sample(None, sampled, None) == "block"


def test_rng_backport_inspectable_without_modifying_upstream(
    tmp_path, monkeypatch, block
):
    original = tmp_path / "rejection_sampler_utils.py"
    source = "def rejection_sample(seed, pos, i):\n    if True:\n        if True:\n"
    source += block.OLD_RNG + "            return u\n"
    source += "\ndef residual():\n" + block.OLD_LOOKAHEAD + "        return\n"
    original.write_text(source)
    upstream = ModuleType(SPEC_DECODE)
    upstream.rejection_sampler_utils = SimpleNamespace(
        __file__=str(original), __name__=f"{SPEC_DECODE}.rejection_sampler_utils"
    )
    monkeypatch.setitem(sys.modules, SPEC_DECODE, upstream)
    with pytest.raises(ValueError, match="unexpected installed DFlash2 source"):
        block.load_block_sampler()
    monkeypatch.setattr(
        block, "UTILS_SHA256", hashlib.sha256(source.encode()).hexdigest()
    )
    patched = block.load_block_sampler()
    assert "seed ^ (tl.cast(i, tl.int64) << 32)" in inspect.getsource(patched)
    residual = inspect.getsource(patched.__globals__["residual"])
    assert "if logit_idx + 1 >= tl.num_programs(0):" in residual
    assert original.read_text() == source


def test_cli_binds_experiment_only_with_explicit_state(tmp_path, capsys):
    cli = load("coherence_cli", "tools/coherence_cli.py")
    args = ["serve", "--dry-run", "--model", "/target", "--draft", "/draft"]
    opt_in = "--experimental-block-verification"
    assert cli.main([*args, opt_in]) == 2
    assert "state" in capsys.readouterr().err
    state = tmp_path / "block"
    assert cli.main([*args, "--state", str(state), opt_in]) == 0
    command = shlex.split(capsys.readouterr().out)
    config = next(x for x in command if x.startswith("QWEN_PERFORMANCE_EXPERIMENTS="))
    bindings = json.loads(config.split("=", 1)[1])
    assert set(bindings) == {"worker", "block_verification"}
    assert set(bindings["block_verification"]["sources"]) == {
        "dflash_block_verification.py",
        "dflash_proposal_temperature.py",
    }
    assert not state.exists()
