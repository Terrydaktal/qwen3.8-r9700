"""Fit draft probabilities on sampled DFlash2 diagnostics from public fixtures.

Each JSON or JSONL record supplies workload, fixture, seed, split (fit or
heldout), target_temperature, and a diagnostics snapshot. The snapshot has
rounds with reached positions containing raw selector logits and aligned
target_probability values. Target probabilities can sum to less than one.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import NamedTuple

BASELINE_TEMPERATURE = 0.55
DEFAULT_TEMPERATURES = (0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0)
PROBABILITY_TOLERANCE = 1e-5


class Position(NamedTuple):
    logits: tuple
    target: tuple
    proposal_index: int | None
    entropy: float


class CapturedRound(NamedTuple):
    positions: tuple
    accepted: int | None


class Calibration(NamedTuple):
    temperature: float
    top_margin: float = 0.0
    entropy_scale: float = 0.0

    def probabilities(self, row):
        temperature = self.temperature * math.exp(
            self.entropy_scale * (2 * row.entropy - 1)
        )
        return proposal_probabilities(row.logits, temperature, self.top_margin)


def read_cases(path):
    """Read a JSON array, a single record, or JSONL."""
    data = path.read_text()
    try:
        records = json.loads(data)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in data.splitlines() if line.strip()]
    if isinstance(records, dict):
        return [records]
    if not isinstance(records, list):
        raise TypeError(f"expected records in {path}")
    return records


def proposal_probabilities(logits, temperature, top_margin):
    winner = max(range(len(logits)), key=logits.__getitem__)
    largest = logits[winner]
    weights = [
        math.exp((logit - largest) / temperature + (top_margin if i == winner else 0))
        for i, logit in enumerate(logits)
    ]
    normalizer = sum(weights)
    return [weight / normalizer for weight in weights]


def proposal_overlap(row, temperature, top_margin=0.0):
    """Compute the prospective token acceptance at one fixed prefix."""
    return calibrated_overlap(row, Calibration(temperature, top_margin))


def calibrated_overlap(row, calibration):
    q = calibration.probabilities(row)
    return sum(
        min(p, probability) for p, probability in zip(row.target, q, strict=True)
    )


def position_scores(sample, baseline=BASELINE_TEMPERATURE):
    logits = sample["logits"]
    target = sample["target_probability"]
    if len(logits) != len(target) or not logits:
        raise ValueError(
            "expected aligned, nonempty selector logits and target probabilities"
        )
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in target):
        raise ValueError("invalid target probability")
    if sum(target) > 1 + PROBABILITY_TOLERANCE:
        raise ValueError("target probabilities exceed unit mass")

    # A null/-inf logit denotes a candidate masked in the sampler. Its target
    # mass is outside proposal support and cannot be recovered by calibration.
    supported = [
        i for i, logit in enumerate(logits) if logit is not None and logit != -math.inf
    ]
    if not supported or any(not math.isfinite(logits[i]) for i in supported):
        raise ValueError("expected finite logits on the proposal support")
    proposal = sample.get("proposal_index")
    if proposal is not None:
        if type(proposal) is not int or proposal not in supported:
            raise ValueError("observed proposal outside its support")
        proposal = supported.index(proposal)
    scores = tuple(logits[i] for i in supported)
    q = proposal_probabilities(scores, baseline, 0.0)
    entropy = -math.fsum(p * math.log(p) for p in q if p)
    normalized = entropy / math.log(len(q)) if len(q) > 1 else 0.0
    return Position(scores, tuple(target[i] for i in supported), proposal, normalized)


def collect_cases(records, baseline=BASELINE_TEMPERATURE):
    groups = defaultdict(
        lambda: {"fit": defaultdict(list), "heldout": defaultdict(list)}
    )
    fixture_splits = {}
    trials = set()
    for record in records:
        workload = record["workload"]
        fixture = record["fixture"]
        seed = record["seed"]
        split = record["split"]
        target_temperature = record["target_temperature"]
        if not isinstance(workload, str) or not workload:
            raise ValueError("workload must name a public fixture class")
        if not isinstance(fixture, str) or not fixture:
            raise ValueError("fixture must identify the public prompt")
        if split not in ("fit", "heldout"):
            raise ValueError("split must be 'fit' or 'heldout'")
        if fixture_splits.setdefault(fixture, split) != split:
            raise ValueError(f"fixture appears in both splits: {fixture}")
        if not math.isfinite(target_temperature) or target_temperature <= 0:
            raise ValueError("target sampling temperature must be positive")
        if record.get("draft_temperature", baseline) != baseline:
            raise ValueError(
                "capture uses a different draft temperature than the baseline"
            )
        group = (workload, target_temperature)
        identity = (*group, fixture, seed)
        if identity in trials:
            raise ValueError(f"duplicate fixture/seed trial: {identity}")
        trials.add(identity)

        by_round = record["diagnostics"]["rounds"]
        if not by_round or any(not item["positions"] for item in by_round):
            raise ValueError(f"fixture {fixture} has no complete diagnostic samples")
        samples = []
        for entry in by_round:
            positions = tuple(
                position_scores(item, baseline) for item in entry["positions"]
            )
            accepted = entry.get("accepted")
            if accepted is not None and (
                type(accepted) is not int
                or accepted not in (len(positions), len(positions) - 1)
            ):
                raise ValueError(
                    "round must contain all accepted positions and its reached rejection"
                )
            samples.append(CapturedRound(positions, accepted))
        groups[group][split][fixture].append(samples)
    if not groups:
        raise ValueError("no public fixture samples")
    return groups


def score(fixtures, calibration):
    # Mean over prompts, then seeds, then reached positions. A long prompt's
    # larger diagnostic count must not dominate the workload fit.
    return fmean(score_fixture(seeds, calibration) for seeds in fixtures.values())


def score_fixture(seeds, calibration):
    return fmean(
        fmean(
            calibrated_overlap(row, calibration)
            for entry in seed
            for row in entry.positions
        )
        for seed in seeds
    )


def prefix_survival(rounds, baseline, fitted):
    """Reweight accepted paths at recorded round starts using token rejection sampling."""
    if any(
        entry.accepted is None
        or any(row.proposal_index is None for row in entry.positions)
        for entry in rounds
    ):
        return None

    path_weights = defaultdict(list)
    for entry in rounds:
        weight = 1.0
        for index, row in enumerate(entry.positions[: entry.accepted], 1):
            token = row.proposal_index
            target_probability = row.target[token]
            observed_mass = min(target_probability, baseline.probabilities(row)[token])
            if not observed_mass > 0:
                raise ValueError("observed acceptance has zero baseline probability")
            # The probability of proposing and accepting a specific token is
            # q(token) * min(1, p(token) / q(token)) = min(p(token), q(token)).
            weight *= (
                min(target_probability, fitted.probabilities(row)[token])
                / observed_mass
            )
            path_weights[index].append(weight)

    positions = {}
    for index, weights in sorted(path_weights.items()):
        total_weight = math.fsum(weights)
        squared_weights = math.fsum(weight**2 for weight in weights)
        positions[index] = {
            "baseline_survival": len(weights) / len(rounds),
            "fitted_survival_estimate": total_weight / len(rounds),
            "effective_sample_size": total_weight**2 / squared_weights
            if squared_weights
            else 0.0,
        }
    return {
        "rounds": len(rounds),
        "baseline_output_tokens_per_round": 1
        + sum(entry.accepted for entry in rounds) / len(rounds),
        "fitted_output_tokens_per_round_estimate": 1
        + math.fsum(
            position["fitted_survival_estimate"] for position in positions.values()
        ),
        "positions": positions,
    }


def split_report(fixtures, baseline, fitted, *, replay=False):
    rounds = [
        entry for seeds in fixtures.values() for sample in seeds for entry in sample
    ]
    by_position = defaultdict(list)
    for entry in rounds:
        for index, row in enumerate(entry.positions, 1):
            by_position[index].append(row)

    def describe(rows):
        support = fmean(sum(row.target) for row in rows)
        base = fmean(calibrated_overlap(row, baseline) for row in rows)
        improved = fmean(calibrated_overlap(row, fitted) for row in rows)
        return {
            "reached": len(rows),
            "target_mass_on_support": support,
            "missing_target_mass": 1 - support,
            "baseline_overlap": base,
            "fitted_overlap": improved,
            "baseline_loss_within_support": support - base,
            "fitted_loss_within_support": support - improved,
        }

    return {
        "fixtures": sorted(fixtures),
        "trials": sum(len(seeds) for seeds in fixtures.values()),
        "rounds": sum(len(seed) for seeds in fixtures.values() for seed in seeds),
        "prompt_weighted_baseline_overlap": score(fixtures, baseline),
        "prompt_weighted_fitted_overlap": score(fixtures, fitted),
        "fixture_overlap": {
            fixture: {
                "baseline": score_fixture(seeds, baseline),
                "fitted": score_fixture(seeds, fitted),
            }
            for fixture, seeds in sorted(fixtures.items())
        },
        "positions": {
            index: describe(rows) for index, rows in sorted(by_position.items())
        },
        "captured_round_start_prefix_replay": prefix_survival(rounds, baseline, fitted)
        if replay
        else None,
    }


def fit_cases(
    records,
    temperatures=DEFAULT_TEMPERATURES,
    baseline=BASELINE_TEMPERATURE,
    top_margins=(0.0,),
    entropy_scales=(0.0,),
    *,
    replay=False,
):
    temperatures = sorted({baseline, *temperatures})
    top_margins = sorted({0.0, *top_margins})
    entropy_scales = sorted({0.0, *entropy_scales})
    if any(not math.isfinite(value) or value <= 0 for value in temperatures):
        raise ValueError("proposal temperatures must be positive and finite")
    if any(not math.isfinite(value) or abs(value) > 20 for value in top_margins):
        raise ValueError("top-candidate margins must be finite and between -20 and 20")
    if any(not math.isfinite(value) or abs(value) > 2 for value in entropy_scales):
        raise ValueError("entropy scales must be finite and between -2 and 2")
    report = []
    base = Calibration(baseline)
    for (workload, target_t), splits in sorted(
        collect_cases(records, baseline).items()
    ):
        training = splits["fit"]
        heldout = splits["heldout"]
        if not training or not heldout:
            raise ValueError(
                f"{workload} at target T={target_t:g} requires distinct fit and heldout fixtures"
            )
        candidates = [
            Calibration(temperature, margin, scale)
            for temperature in temperatures
            for margin in top_margins
            for scale in entropy_scales
        ]

        def objective(candidate, training=training):
            return (
                score(training, candidate),
                -abs(candidate.top_margin) - abs(candidate.entropy_scale),
                -abs(candidate.temperature - baseline),
            )

        trials = sorted(candidates, key=objective, reverse=True)
        fitted = trials[0]
        scalar = next(
            candidate
            for candidate in trials
            if not (candidate.top_margin or candidate.entropy_scale)
        )
        report.append(
            {
                "workload": workload,
                "target_temperature": target_t,
                "baseline_temperature": baseline,
                "fitted_temperature": fitted.temperature,
                "fitted_top_candidate_margin": fitted.top_margin,
                "fitted_entropy_scale": fitted.entropy_scale,
                "fitted_scalar_temperature": scalar.temperature,
                "heldout_scalar_overlap": score(heldout, scalar),
                "fit": split_report(training, base, fitted, replay=replay),
                "heldout": split_report(heldout, base, fitted, replay=replay),
            }
        )
    return {
        "metric": "conditional single-position proposal/target overlap on captured prefixes",
        "weighting": "equal by fixture and seed for fitting, pooled samples in position reports",
        "prefix_replay_scope": "importance-weighted at captured round starts assuming token rejection with fresh draws",
        "groups": report,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, nargs="+")
    parser.add_argument("--baseline", type=float, default=BASELINE_TEMPERATURE)
    parser.add_argument(
        "--temperatures", type=float, nargs="+", default=DEFAULT_TEMPERATURES
    )
    parser.add_argument("--top-margins", type=float, nargs="+", default=(0.0,))
    parser.add_argument("--entropy-scales", type=float, nargs="+", default=(0.0,))
    parser.add_argument(
        "--prefix-replay",
        action="store_true",
        help="estimate accepted path length for a capture using independent token rejection draws",
    )
    args = parser.parse_args()
    try:
        records = [record for path in args.capture for record in read_cases(path)]
        result = fit_cases(
            records,
            args.temperatures,
            args.baseline,
            args.top_margins,
            args.entropy_scales,
            replay=args.prefix_replay,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
