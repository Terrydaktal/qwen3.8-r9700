"""Replay same-chat suffix routing and its proposal law on synthetic token IDs."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from dflash_prompt_lookup import ENTER, MATCH_MAX, STEPS, lookup_source


def suffix_matches(history, window, minimum=ENTER):
    """Return the equally longest committed matches outside the neural window."""
    if not 1 <= minimum <= MATCH_MAX or window < 1:
        raise ValueError("expected positive window and valid minimum suffix length")
    length = len(history)
    best = minimum
    matches = []
    # Require at least one committed continuation token. The legacy baseline
    # requires all seven, which rules out partial matches near the window edge.
    for end in range(minimum, min(length - window, length - 1) + 1):
        if history[end - minimum : end] != history[-minimum:]:
            continue
        size = minimum
        while (
            size < min(end, MATCH_MAX)
            and history[end - size - 1] == history[length - size - 1]
        ):
            size += 1
        if size < best:
            continue
        if size > best:
            matches.clear()
            best = size
        matches.append(tuple(history[end : end + STEPS]))
    return tuple(matches)


def continuation_policy(matches, prefix, *, quorum=Fraction(2, 3), probabilistic=False):
    """Return exact conditional proposal probabilities, or signal neural fallback.

    The committed suffix and earlier proposals determine routing before this
    row's draw. Keep exhausted matches in the quorum denominator, since they
    provide no evidence for a longer continuation.
    """
    if not Fraction(1, 2) < quorum <= 1:
        raise ValueError("expected a strict-majority quorum")
    supporting = [match for match in matches if match[: len(prefix)] == prefix]
    choices = [match[len(prefix)] for match in supporting if len(match) > len(prefix)]
    if not choices:
        return None
    counts = Counter(choices)
    winner, count = counts.most_common(1)[0]
    if count < quorum * len(supporting):
        return None
    if not probabilistic:
        return {winner: Fraction(1)}
    return {token: Fraction(count, len(choices)) for token, count in counts.items()}


def greedy_route(history, window, neural, quorum=Fraction(2, 3)):
    """Use deterministic lookup until it loses its quorum, then use neural."""
    matches = suffix_matches(history, window)
    proposed = ()
    for _ in range(STEPS):
        proposal = continuation_policy(matches, proposed, quorum=quorum)
        if proposal is None:
            break
        proposed += (next(iter(proposal)),)
    return finish_with_neural(proposed, neural), len(proposed)


def finish_with_neural(proposed, neural):
    while len(proposed) < STEPS:
        proposed += (neural(proposed),)
    return proposed


def accepted_prefix(proposed, expected):
    for depth, (draft, target) in enumerate(zip(proposed, expected, strict=True)):
        if draft != target:
            return depth
    return len(proposed)


def compare_repetition_fixtures():
    anchor = tuple(range(10, 18))
    old = (30, 31, 32, 33, 34, 35, 36)
    edited = (40, 41, 42, 43, 44, 45, 46)
    common = old[:4]
    error = common + edited[4:]
    fence = (99,) * 40
    fixtures = [
        (
            "repeated_edit",
            (*anchor, *old, *anchor, *old, *anchor, *edited, *fence, *anchor),
            old,
        ),
        (
            "recent_change",
            (*anchor, *old, *anchor, *old, *anchor, *edited, *fence, *anchor),
            edited,
        ),
        ("tool_prefix", (*anchor, *old, *anchor, *error, *fence, *anchor), old),
        ("fresh_prose", (*anchor, *edited, *fence, *range(120, 128)), old),
    ]
    results = []
    for name, history, expected in fixtures:

        def neural(prefix, expected=expected, name=name):
            # A fixed synthetic neural stand-in. Tool syntax and fresh prose
            # are correct here, but no prediction for the other cases is baked
            # into the retrieval-only comparison.
            return (
                expected[len(prefix)] if name in {"tool_prefix", "fresh_prose"} else 90
            )

        match, source = lookup_source(history, 24)
        baseline = (
            history[source : source + STEPS]
            if match
            else finish_with_neural((), neural)
        )
        ranked, copied = greedy_route(history, 24, neural)
        results.append(
            {
                "fixture": name,
                "legacy_copied": STEPS if match else 0,
                "legacy_accepted": accepted_prefix(baseline, expected),
                "ranked_copied": copied,
                "ranked_accepted": accepted_prefix(ranked, expected),
            }
        )
    return results


def _complete_law(target, prefix, mass, horizon, outcomes):
    if len(prefix) == horizon:
        outcomes[prefix] += mass
        return
    for token, probability in target(prefix).items():
        _complete_law(target, (*prefix, token), mass * probability, horizon, outcomes)


def _verify_law(target, draft, prefix, mass, width, outcomes):
    if len(prefix) == width:
        _complete_law(target, prefix, mass, width + 1, outcomes)
        return
    p = target(prefix)
    q = draft(prefix)
    # The unconditional mass of accepting a token is min(p, q). At the
    # first rejection the residual draw contributes max(p - q, 0).
    for token, probability in p.items():
        accepted = min(probability, q.get(token, Fraction(0)))
        if accepted:
            _verify_law(
                target, draft, (*prefix, token), mass * accepted, width, outcomes
            )
        if accepted < probability:
            _complete_law(
                target,
                (*prefix, token),
                mass * (probability - accepted),
                width + 1,
                outcomes,
            )


def check_proposal_law():
    """Exhaustively compare fixed-length sampled trajectories using exact fractions."""
    matches = ((0, 0, 1), (0, 1), (0,), (1, 0, 1))
    width = 3

    def target(prefix):
        probability = Fraction(2, 5) if prefix and prefix[-1] == 0 else Fraction(4, 7)
        return {0: probability, 1: 1 - probability}

    reference = defaultdict(Fraction)
    _complete_law(target, (), Fraction(1), width + 1, reference)
    verified = {}
    for route, probabilistic in (("point_mass", False), ("frequency_sample", True)):

        def draft(prefix, probabilistic=probabilistic):
            fallback = {0: Fraction(1, 4), 1: Fraction(3, 4)}
            # Once a row falls back to the neural route, all later rows in
            # this block use its conditional law as well.
            for depth in range(len(prefix) + 1):
                proposal = continuation_policy(
                    matches, prefix[:depth], probabilistic=probabilistic
                )
                if proposal is None:
                    return fallback
            return proposal

        outcomes = defaultdict(Fraction)
        _verify_law(target, draft, (), Fraction(1), width, outcomes)
        if outcomes != reference:
            raise AssertionError(f"incorrect sampled trajectory law for {route}")
        verified[route] = len(outcomes)
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {
        "scope": "CPU-only synthetic suffix fixture replay and exact rational law check",
        "repetition": compare_repetition_fixtures(),
        "verified_trajectories": check_proposal_law(),
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        with args.output.open("x") as output:
            output.write(encoded)


if __name__ == "__main__":
    main()
