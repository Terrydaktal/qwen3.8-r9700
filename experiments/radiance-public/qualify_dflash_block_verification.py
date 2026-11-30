"""Synthetic multi-round D7 sampling-law check in an isolated GPU worker."""

import argparse
import json

import torch
from dflash_block_verification import load_block_sampler
from dflash_proposal_temperature import _walk
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

STEPS = 7
VOCAB = 3
OUTPUT = 12


def check_frequency(observed, expected, trials):
    deviation = (expected * (1 - expected) / trials).sqrt()
    if ((observed - expected).abs() > 7 * deviation + 1 / trials).any() or (
        (expected == 0) & (observed != 0)
    ).any():
        raise AssertionError(
            f"target-law check failed: {observed.tolist()} vs {expected.tolist()}"
        )


def check(sampler, block, trials, temperature, proposal_temperature, sparse, steps):
    device = "cuda"
    target = torch.tensor(
        [[0.06, 0.75, 0.19], [0.4, 0.11, 0.49], [0.52, 0.32, 0.16]],
        device=device,
    )
    if sparse:
        target = torch.tensor(
            [[0.0, 1.0, 0.0], [0.34, 0.0, 0.66], [0.6, 0.4, 0.0]],
            device=device,
        )
    q_logits = torch.tensor(
        [[0.64, 0.24, 0.12], [0.11, 0.69, 0.2], [0.18, 0.47, 0.35]], device=device
    ).log()
    q_effective = (q_logits / (proposal_temperature or temperature)).softmax(-1)
    target_logits = target.log()
    width = steps + 1
    cols = torch.arange(width, device=device)
    candidate_ids = torch.arange(VOCAB, device=device)
    seeds = torch.arange(trials, device=device) + 1_777_217
    setting = torch.tensor([proposal_temperature], device=device)
    lengths = torch.zeros(trials, dtype=torch.int64, device=device)
    sequence = torch.full((trials, OUTPUT + STEPS + 1), -1, device=device)
    sequence[:, 0] = 0
    emitted = 0
    rounds = 0
    draft_first_counts = None
    while (lengths < OUTPUT).any():
        active = (lengths < OUTPUT).nonzero().flatten()
        batch = active.numel()
        committed = lengths[active]
        anchor = sequence[active, committed]
        positions = 86_243 + committed[:, None] + cols
        mapping = torch.arange(batch, dtype=torch.int32, device=device)
        temp = torch.full((batch,), temperature, device=device)
        cached_q = torch.empty((batch, steps, VOCAB), device=device)
        proposed = torch.empty((batch, steps), dtype=torch.int64, device=device)
        scores = q_logits.expand(batch, steps, VOCAB, VOCAB).contiguous()
        scores[:, 0, 0] = q_logits[anchor]
        _walk[(batch,)](
            scores,
            candidate_ids.expand(batch, steps, VOCAB).contiguous(),
            (positions[:, :-1] + 1).contiguous(),
            mapping.repeat_interleave(steps),
            temp,
            seeds[active],
            proposed,
            cached_q,
            setting,
            steps,
            VOCAB,
            4,
            False,
            FRESH_ROUND_RNG=True,
            num_warps=1,
        )
        torch.testing.assert_close(
            (cached_q[:, 0] / temperature).softmax(-1), q_effective[anchor]
        )
        # The first proposal in the first round is independent across trials.
        # Check it separately from target-law verification.
        if rounds == 0:
            draft_first_counts = proposed[:, 0].bincount(minlength=VOCAB)
        if steps < STEPS:
            # The configured D7 worker keeps its full-width proposal cache
            # even when the batch actually verifies fewer draft tokens.
            padded_q = torch.full((batch, STEPS, VOCAB), float("-inf"), device=device)
            padded_q[:, :steps] = cached_q
            cached_q = padded_q
        input_ids = torch.cat((anchor[:, None], proposed), dim=1)
        sampled, counts = sampler(
            target_logits[input_ids].reshape(-1, VOCAB),
            cached_q,
            input_ids.flatten(),
            torch.arange(batch + 1, dtype=torch.int32, device=device) * width,
            positions.flatten(),
            mapping,
            mapping.repeat_interleave(width),
            cols.to(torch.int32).repeat(batch),
            temp,
            seeds[active],
            STEPS,
            None,
            use_fp64=False,
            use_block_verification=block,
        )
        for column in range(width):
            valid = counts > column
            sequence[active[valid], committed[valid] + column + 1] = sampled[
                valid, column
            ]
        lengths[active] += counts
        emitted += int(counts.sum())
        rounds += batch
    previous = torch.tensor([1.0, 0.0, 0.0], device=device)
    largest_error = 0.0
    for position in range(OUTPUT):
        pairs = sequence[:, position] * VOCAB + sequence[:, position + 1]
        observed = pairs.bincount(minlength=VOCAB * VOCAB).reshape(VOCAB, VOCAB)
        observed = observed / trials
        expected = previous[:, None] * target
        check_frequency(observed, expected, trials)
        largest_error = max(largest_error, float((observed - expected).abs().max()))
        previous = expected.sum(0)
    check_frequency(draft_first_counts / trials, q_effective[0], trials)
    if not rounds < emitted < rounds * width:
        raise AssertionError("qualification did not exercise acceptance and rejection")
    return {
        "block": block,
        "trials": trials,
        "temperature": temperature,
        "proposal_temperature": proposal_temperature,
        "sparse_target_support": sparse,
        "verified_steps": steps,
        "tokens_per_round": emitted / rounds,
        "largest_joint_probability_error": largest_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=32_768)
    args = parser.parse_args()
    if args.trials < 1024:
        parser.error("--trials must be at least 1024")
    block_sampler = load_block_sampler()
    reports = []
    for temperature, proposal, sparse, steps in (
        (1.0, 0.0, False, STEPS),
        (1.0, 0.55, False, STEPS),
        (0.7, 0.55, False, STEPS),
        (1.0, 0.55, True, STEPS),
        (1.0, 0.55, True, 2),
    ):
        for block, sampler in ((False, rejection_sample), (True, block_sampler)):
            reports.append(
                check(sampler, block, args.trials, temperature, proposal, sparse, steps)
            )
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
