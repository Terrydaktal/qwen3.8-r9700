"""Opt-in DFlash2 block verification on the pinned Model Runner V2."""

import hashlib
import linecache
from contextvars import ContextVar
from pathlib import Path
from types import FunctionType, MethodType

UTILS_SHA256 = "68b60488866ab87857197560bd42ba26c2a89da70d539e9ab56f18667da8998c"
SAMPLER_SHA256 = "308d4171f892f27231655289ceb03cd4566533c7d26b8f98bd62ef0a34f986f0"
DRAFT_SHA256 = "54e5c70b389a9e3d067fdf21fc28f615ee083fc0374d266bfd486eadbc36fe35"
OLD_RNG = "            u = tl_rand32(seed, pos, includes_zero=False)\n"
NEW_RNG = """            # vLLM #61161: a revisited absolute position has a different
            # speculative step. Give its block-acceptance draw fresh noise.
            step_seed = seed ^ (tl.cast(i, tl.int64) << 32)
            u = tl_rand32(step_seed, pos, includes_zero=False)
"""
OLD_LOOKAHEAD = """    logit_idx = tl.program_id(0).to(tl.int64)
    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)
    if draft_step_idx == 0 or draft_step_idx >= num_speculative_steps:
"""
NEW_LOOKAHEAD = """    logit_idx = tl.program_id(0).to(tl.int64)
    # vLLM #60945: a batch may end before the configured draft width.
    if logit_idx + 1 >= tl.num_programs(0):
        return
    draft_step_idx = tl.load(expanded_local_pos_ptr + logit_idx)
    if draft_step_idx == 0 or draft_step_idx >= num_speculative_steps:
"""


def verified_source(path, expected):
    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"unexpected installed DFlash2 source: {path}")
    return source.decode("utf-8")


def load_block_sampler():
    """Load the installed block verifier with its upstream correctness repairs."""
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as upstream

    source = verified_source(upstream.__file__, UTILS_SHA256)
    for old, new in ((OLD_RNG, NEW_RNG), (OLD_LOOKAHEAD, NEW_LOOKAHEAD)):
        if source.count(old) != 1:
            raise ValueError("DFlash2 rejection sampler anchor is ambiguous")
        source = source.replace(old, new)
    # The synthetic source must remain inspectable by Triton's JIT. The
    # installed module stays intact for ordinary rejection sampling.
    filename = f"<{upstream.__file__}:coherence-block-verification>"
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    namespace = {"__name__": upstream.__name__}
    exec(compile(source, filename, "exec"), namespace)  # noqa: S102
    return namespace["rejection_sample"]


def block_eligible(enabled, input_batch, grammar_output, sampling_states):
    return (
        enabled
        and grammar_output is None
        and input_batch.num_draft_tokens > 0
        and not sampling_states.any_greedy(input_batch.idx_mapping_np)
    )


def install(runner):
    """Enable block verification and return a setter for paired measurements.

    The caller must install the DFlash2 proposal walk with fresh_round_rng=True
    before the first graph capture. Both arms then use the same proposal law and
    RNG, so only the rejection method changes when this setting is toggled.
    """
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as upstream
    from vllm.v1.worker.gpu.spec_decode.dflash2 import speculator as draft

    verified_source(upstream.__file__, SAMPLER_SHA256)
    verified_source(draft.__file__, DRAFT_SHA256)
    sampler = runner.rejection_sampler
    speculator = runner.speculator
    if (
        type(sampler) is not upstream.RejectionSampler
        or type(speculator) is not draft.DFlash2Speculator
        or sampler.num_speculative_steps != 7
        or speculator.draft_logits is None
        or sampler.synthetic_conditional_rates is not None
        or sampler.use_block_verification
        or "_verify" in vars(sampler)
    ):
        raise ValueError(
            "block verification requires standard probabilistic DFlash2 D7"
        )

    block_rejection = load_block_sampler()

    def block_sample(*args, **kwargs):
        kwargs["use_block_verification"] = True
        return block_rejection(*args, **kwargs)

    stock_verify = sampler._verify.__func__
    block_verify = FunctionType(
        stock_verify.__code__,
        {**stock_verify.__globals__, "rejection_sample": block_sample},
        stock_verify.__name__,
    )
    in_block_batch = ContextVar("coherence_block_verification", default=False)

    def verify(self, *args, **kwargs):
        verifier = block_verify if in_block_batch.get() else stock_verify
        return verifier(self, *args, **kwargs)

    original_sample = runner.sample
    sampling_states = sampler.sampler.sampling_states
    enabled = True

    def sample(self, hidden_states, input_batch, grammar_output):
        # Scope the experiment to unconstrained sampled batches. Keep
        # structured output and greedy sampling on stock vLLM.
        mode = in_block_batch.set(
            block_eligible(enabled, input_batch, grammar_output, sampling_states)
        )
        try:
            return original_sample(hidden_states, input_batch, grammar_output)
        finally:
            in_block_batch.reset(mode)

    def set_enabled(value):
        nonlocal enabled
        if type(value) is not bool:
            raise TypeError("block verification setting must be boolean")
        enabled = value
        return enabled

    sampler._verify = MethodType(verify, sampler)
    runner.sample = MethodType(sample, runner)
    return set_enabled
