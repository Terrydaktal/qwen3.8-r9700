"""Check realized DFlash2 Q logits and target sampling after rejection at four temperatures."""

import argparse
import json

import torch
from dflash_proposal_temperature import _walk
from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample


def check(n=65536):
    device = "cuda"
    ids = torch.arange(n, device=device, dtype=torch.int32)
    seeds = ids.long() + 1234567
    pos = torch.full_like(seeds, 86243)
    q = torch.tensor([0.5, 0.3, 0.2], device=device)
    target = torch.tensor([0.1, 0.5, 0.4], device=device)
    logits = q.log().expand(n, 3, 3).contiguous()
    cids = torch.arange(3, device=device).expand(n, 3).contiguous()
    tokens = torch.empty_like(seeds)
    realized = torch.empty((n, 1, 3), device=device)
    cu = torch.arange(n + 1, device=device, dtype=torch.int32) * 2
    expanded = ids.repeat_interleave(2)
    local = torch.tensor([0, 1], dtype=torch.int32, device=device).repeat(n)
    targetpos = torch.stack((pos - 1, pos), dim=1).flatten()
    report = []
    for t in (0.7, 1.0):
        temps = torch.full((n,), t, device=device)
        for temperature in (0.0, 0.55, 0.7, 0.85, 1.0):
            setting = torch.tensor([temperature], device=device)
            _walk[(n,)](
                logits,
                cids,
                pos,
                ids,
                temps,
                seeds,
                tokens,
                realized,
                setting,
                1,
                3,
                4,
                False,
                num_warps=1,
            )
            q_effective = realized[0, 0] / t
            expected_q = (q.log() / (temperature or t)).softmax(0)
            torch.testing.assert_close(q_effective.softmax(0), expected_q)
            out, _ = rejection_sample(
                target.log().expand(2 * n, 3).contiguous(),
                realized,
                torch.stack((ids.long() * 0, tokens), dim=1).flatten(),
                cu,
                targetpos,
                ids,
                expanded,
                local,
                temps,
                seeds,
                1,
                None,
                use_fp64=False,
                use_block_verification=False,
            )
            q_freq = tokens.bincount(minlength=3) / n
            p_freq = out[:, 0].bincount(minlength=3) / n
            # A conservative binomial finite-sample gate (six standard deviations).
            for empirical, expected in ((q_freq, expected_q), (p_freq, target)):
                if (
                    (empirical - expected).abs()
                    > 6 * (expected * (1 - expected) / n).sqrt() + 1 / n
                ).any():
                    raise AssertionError(
                        (
                            t,
                            temperature,
                            empirical.cpu().tolist(),
                            expected.cpu().tolist(),
                        )
                    )
            report.append(
                {
                    "t": t,
                    "q": temperature,
                    "n": n,
                    "p_observed": p_freq.tolist(),
                    "q_observed": q_freq.tolist(),
                }
            )
    return report


def check_per_position(n):
    """Check the actual GPU sampler and verifier on a known seven-step law."""
    device = "cuda"
    steps = 7
    vocab = 3
    target = torch.tensor([0.61, 0.29, 0.10], device=device)
    optimum = (0.35, 0.95, 0.72, 0.79, 0.31, 0.86, 0.41)
    nominal = torch.tensor(optimum, device=device)
    logits = (
        (target.log()[None, :] * nominal[:, None])[None, :, None, :]
        .expand(n, steps, vocab, vocab)
        .contiguous()
    )
    candidates = torch.arange(vocab, device=device).expand(n, steps, vocab).contiguous()
    ids = torch.arange(n, device=device, dtype=torch.int32)
    seeds = ids.long() + 1234567
    temperature = torch.ones(n, device=device)
    positions = torch.arange(86243, 86243 + steps + 1, device=device).expand(n, -1)
    realized = torch.empty((n, steps, vocab), device=device)
    tokens = torch.empty((n, steps), device=device, dtype=torch.int64)
    cu = torch.arange(n + 1, device=device, dtype=torch.int32) * (steps + 1)
    expanded = ids.repeat_interleave(steps + 1)
    local = torch.arange(steps + 1, device=device, dtype=torch.int32).repeat(n)
    draft_positions = positions[:, 1:].contiguous()
    draft_mapping = ids.repeat_interleave(steps)
    target_positions = positions.contiguous().flatten()
    target_logits = target.log().expand(n * (steps + 1), vocab).contiguous()
    anchor = torch.zeros((n, 1), dtype=torch.int64, device=device)
    report = []
    for name, schedule, vector in (
        ("scalar", (0.55,), False),
        ("constant_vector", (0.55,) * steps, True),
        ("position_vector", optimum, True),
    ):
        settings = torch.tensor(schedule, device=device)
        _walk[(n,)](
            logits,
            candidates,
            draft_positions,
            draft_mapping,
            temperature,
            seeds,
            tokens,
            realized,
            settings,
            steps,
            vocab,
            4,
            False,
            PER_POSITION=vector,
            num_warps=1,
        )
        predicted_q = (target.log()[None, :] * (nominal / settings)[:, None]).softmax(
            -1
        )
        torch.testing.assert_close(realized[0].softmax(-1), predicted_q)
        outputs, emitted = rejection_sample(
            target_logits,
            realized,
            torch.cat((anchor, tokens), dim=1).flatten(),
            cu,
            target_positions,
            ids,
            expanded,
            local,
            temperature,
            seeds,
            steps,
            None,
            use_fp64=False,
            use_block_verification=False,
        )
        observed = outputs[:, 0].bincount(minlength=vocab) / n
        tolerance = 6 * (target * (1 - target) / n).sqrt() + 1 / n
        if ((observed - target).abs() > tolerance).any():
            raise AssertionError((name, observed.tolist(), target.tolist()))
        if name == "scalar":
            scalar = (
                tokens.clone(),
                realized.clone(),
                outputs.clone(),
                emitted.clone(),
            )
        elif name == "constant_vector":
            for before, after in zip(
                scalar, (tokens, realized, outputs, emitted), strict=True
            ):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
        report.append(
            {
                "arm": name,
                "temperatures": schedule,
                "requests": n,
                "mean_emitted": emitted.float().mean().item(),
                "target_first_token_frequencies": observed.tolist(),
            }
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, default=65536)
    parser.add_argument("--per-position", action="store_true")
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")
    print(
        json.dumps(
            (check_per_position if args.per_position else check)(args.requests),
            indent=2,
        )
    )
