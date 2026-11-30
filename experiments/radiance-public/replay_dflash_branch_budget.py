"""Estimate one alternative branch at a fixed seven-node verification budget."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from fit_dflash_acceptance import position_scores, proposal_probabilities, read_cases


def extra_branch_probability(target, proposal):
    """Probability of rejecting the first draw and accepting a distinct second draw."""
    residual = [max(p - q, 0.0) for p, q in zip(target, proposal, strict=True)]
    # Target probability outside the shortlist survives the first rejection.
    outside = max(0.0, 1.0 - math.fsum(target))
    residual_total = outside + math.fsum(residual)
    if residual_total <= 1e-15:
        return 0.0

    gain = 0.0
    for index, (p, q) in enumerate(zip(target, proposal, strict=True)):
        first_rejection = max(q - p, 0.0)
        remaining_proposal = math.fsum(
            mass for i, mass in enumerate(proposal) if i != index
        )
        if first_rejection == 0 or remaining_proposal <= 1e-15:
            continue
        second_acceptance = math.fsum(
            min(residual[i] / residual_total, mass / remaining_proposal)
            for i, mass in enumerate(proposal)
            if i != index
        )
        gain += first_rejection * second_acceptance
    return gain


def replay(records, temperature):
    fit = []
    heldout = []
    for record in records:
        split = record["split"]
        if split not in ("fit", "heldout"):
            raise ValueError(f"invalid split {split}")
        for observed in record["diagnostics"]["rounds"]:
            start = position_scores(observed["positions"][0], temperature)
            q = proposal_probabilities(start.logits, temperature, 0.0)
            alternative = extra_branch_probability(start.target, q)
            # Spend the seventh chain node on a sibling at position one. A
            # verified sibling yields a next-token logit for one extra token.
            # The removed tail would only have mattered on a full acceptance.
            lost_tail = observed["accepted"] == 7
            (fit if split == "fit" else heldout).append(
                (start.entropy, alternative, lost_tail)
            )

    def estimate(rounds, threshold):
        chosen = [
            (gain, loss) for entropy, gain, loss in rounds if entropy >= threshold
        ]
        return {
            "rounds": len(rounds),
            "branched": len(chosen),
            "extra_root_acceptance_per_round": math.fsum(g for g, _ in chosen)
            / len(rounds),
            "removed_tail_acceptance_per_round": sum(loss for _, loss in chosen)
            / len(rounds),
            "estimated_token_delta_per_round": math.fsum(g - loss for g, loss in chosen)
            / len(rounds),
        }

    if not fit or not heldout:
        raise ValueError("independent fit and held-out captures are required")
    threshold = max(
        (0.0, 0.2, 0.4, 0.6, 0.8, math.inf),
        key=lambda value: (
            estimate(fit, value)["estimated_token_delta_per_round"],
            value,
        ),
    )
    return {
        "entropy_threshold": threshold if math.isfinite(threshold) else None,
        "baseline_draft_tokens_per_heldout_round": fmean(
            observed["accepted"]
            for record in records
            if record["split"] == "heldout"
            for observed in record["diagnostics"]["rounds"]
        ),
        "fit_policy": estimate(fit, threshold),
        "heldout_policy": estimate(heldout, threshold),
        "heldout_always_branch": estimate(heldout, 0.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--draft-temperature", type=float, default=0.55)
    args = parser.parse_args()
    if not math.isfinite(args.draft_temperature) or args.draft_temperature <= 0:
        parser.error("draft temperature must be positive and finite")
    records = read_cases(args.capture)
    if any(record["draft_temperature"] != args.draft_temperature for record in records):
        parser.error("capture uses a different draft temperature")
    results = {
        workload: replay(
            [row for row in records if row["workload"] == workload],
            args.draft_temperature,
        )
        for workload in sorted({row["workload"] for row in records})
    }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
