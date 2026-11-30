"""Check grammar-aware draft policies against a finite target distribution."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction

POLICIES = ("unmasked", "masked", "masked_and_forced")


def allowed_tokens(sequences, prefix):
    """Find legal token IDs in the grammar state after the given prefix."""
    return {
        sequence[len(prefix)]
        for sequence in sequences
        if len(sequence) > len(prefix) and sequence[: len(prefix)] == prefix
    }


def normalize(weights):
    mass = sum(weights.values(), Fraction(0))
    return {
        token: Fraction(weight) / mass for token, weight in weights.items() if weight
    }


def proposal_distribution(raw, allowed, policy):
    """Express the distribution actually used for the next speculative draw."""
    if policy not in POLICIES:
        raise ValueError("unknown grammar draft policy")
    if policy == "unmasked":
        return normalize(raw)
    if len(allowed) == 1 and policy == "masked_and_forced":
        return {next(iter(allowed)): Fraction(1)}
    return normalize(
        {token: weight for token, weight in raw.items() if token in allowed}
    )


def forced_prefix(sequences, prefix, width):
    """Propose only a run of uniquely legal token IDs before the first branch."""
    forced = ()
    for _ in range(width):
        allowed = allowed_tokens(sequences, prefix + forced)
        if len(allowed) != 1:
            break
        forced += (next(iter(allowed)),)
    return forced


def _complete(target, prefix, mass, outcomes):
    probabilities = target(prefix)
    if not probabilities:
        outcomes[prefix] += mass
        return
    for token, probability in probabilities.items():
        _complete(target, (*prefix, token), mass * probability, outcomes)


def enumerate_round(target, proposal, width):
    """Verify one speculative round, then enumerate ordinary target completion."""
    outcomes = defaultdict(Fraction)
    rejected_at = defaultdict(Fraction)
    expected_accepted = Fraction(0)
    no_proposal = Fraction(0)

    def verify(prefix, mass):
        nonlocal expected_accepted, no_proposal
        p = target(prefix)
        if not p or len(prefix) == width:
            expected_accepted += mass * len(prefix)
            _complete(target, prefix, mass, outcomes)
            return
        q = proposal(prefix)
        if not q:
            expected_accepted += mass * len(prefix)
            no_proposal += mass
            _complete(target, prefix, mass, outcomes)
            return

        # Enumerate actual proposal draws and token-level acceptance. On
        # failure, the target samples its residual at the rejected slot.
        # Grammar state follows the replacement token from this prefix.
        rejected_mass = Fraction(0)
        for token, probability in q.items():
            accept_mass = min(probability, p.get(token, Fraction(0)))
            rejected_mass += probability - accept_mass
            if accept_mass:
                verify((*prefix, token), mass * accept_mass)
        if rejected_mass:
            rejected_at[len(prefix) + 1] += mass * rejected_mass
            expected_accepted += mass * rejected_mass * len(prefix)
            residual = {
                token: max(Fraction(0), probability - q.get(token, Fraction(0)))
                for token, probability in p.items()
            }
            if sum(residual.values()) != rejected_mass:
                raise AssertionError("proposal and target residual mass disagree")
            for token, probability in normalize(residual).items():
                _complete(
                    target,
                    (*prefix, token),
                    mass * rejected_mass * probability,
                    outcomes,
                )

    verify((), Fraction(1))
    return outcomes, rejected_at, expected_accepted, no_proposal


# 11 and 12 followed by 13 are two ways to tokenize the same grammar literal.
# Both encodings can then continue to values 14/15 and stop token 19.
FIXTURE = (
    (10, 11, 14, 19),
    (10, 11, 15, 19),
    (10, 12, 13, 14, 19),
    (10, 12, 13, 15, 19),
)


def compare_policies():
    def target(prefix):
        return normalize(
            {token: 1 + token % 5 for token in allowed_tokens(FIXTURE, prefix)}
        )

    def draft(prefix):
        if not prefix:
            return {10: 1, 90: 5}
        if prefix == (10,):
            return {11: 5, 12: 1, 90: 4}
        if prefix[-1] == 12:
            return {90: 1}
        if prefix[-1] in (11, 13):
            return {14: 1, 15: 5, 90: 2}
        return {90: 1}

    expected = defaultdict(Fraction)
    _complete(target, (), Fraction(1), expected)
    results = {}
    for policy in POLICIES:

        def proposal(prefix, policy=policy):
            return proposal_distribution(
                draft(prefix), allowed_tokens(FIXTURE, prefix), policy
            )

        outputs, rejected_at, accepted, no_proposal = enumerate_round(
            target, proposal, 5
        )
        if outputs != expected:
            raise AssertionError(
                f"{policy} changed the exact target token distribution"
            )
        results[policy] = {
            "verified_trajectories": len(outputs),
            "mean_accepted_draft_tokens": float(accepted),
            "proposal_exhaustion_probability": float(no_proposal),
            "first_rejection": {
                index: float(mass) for index, mass in sorted(rejected_at.items())
            },
        }
    return {
        "scope": "CPU-only synthetic grammar and exact rational target distribution",
        "forced_leading_length": len(forced_prefix(FIXTURE, (), 5)),
        "policies": results,
    }


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(compare_policies(), indent=2))


if __name__ == "__main__":
    main()
