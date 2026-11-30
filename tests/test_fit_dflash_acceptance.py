"""Check acceptance calculations and fixture separation for calibration."""

import importlib.util
import json
import math
from pathlib import Path

import pytest


@pytest.fixture
def fitter():
    source = (
        Path(__file__).resolve().parents[1]
        / "experiments/radiance-public/fit_dflash_acceptance.py"
    )
    module_spec = importlib.util.spec_from_file_location(
        "fit_dflash_acceptance", source
    )
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def fixture(prompt, split, p, temperature=1.0, seed=17):
    return {
        "workload": "reasoning",
        "fixture": prompt,
        "seed": seed,
        "split": split,
        "target_temperature": temperature,
        "diagnostics": {
            "rounds": [
                {
                    "accepted": 0,
                    "positions": [
                        {
                            "logits": [math.log(4), 0.0],
                            "target_probability": [p, 1 - p],
                        }
                    ],
                }
            ],
        },
    }


def test_counts_masked_candidates_as_missing_mass(fitter):
    row = fitter.position_scores(
        {
            "logits": [0.0, 0.0, None],
            "target_probability": [0.60, 0.15, 0.20],
        }
    )
    assert sum(row.target) == pytest.approx(0.75)
    assert fitter.proposal_overlap(row, 0.55) == pytest.approx(0.65)
    assert fitter.proposal_overlap(row, 0.55, math.log(4)) == pytest.approx(0.75)


def test_fits_on_distinct_prompts_and_reports_heldout_loss(fitter):
    result = fitter.fit_cases(
        [fixture("train", "fit", 0.80), fixture("validation", "heldout", 16 / 17)],
        temperatures=[0.5, 1.0],
        baseline=0.5,
    )["groups"][0]
    assert result["fitted_scalar_temperature"] == 1.0
    assert result["fit"]["prompt_weighted_fitted_overlap"] == pytest.approx(1.0)
    assert result["heldout"]["prompt_weighted_baseline_overlap"] == pytest.approx(1.0)
    assert result["heldout"]["prompt_weighted_fitted_overlap"] < 1.0
    assert result["heldout"]["positions"][1]["reached"] == 1


def test_rejects_seed_split_leakage_and_duplicate_trials(fitter):
    fit = fixture("same", "fit", 0.8)
    with pytest.raises(ValueError, match="both splits"):
        fitter.collect_cases([fit, fixture("same", "heldout", 0.8, seed=43)])
    with pytest.raises(ValueError, match="duplicate"):
        fitter.collect_cases([fit, fit])


def test_keeps_checkpoint_temperature_separate(fitter):
    cases = [
        fixture("code-fit", "fit", 0.80),
        fixture("code-heldout", "heldout", 0.80),
        fixture("checkpoint-fit", "fit", 16 / 17, temperature=0.3),
        fixture("checkpoint-heldout", "heldout", 16 / 17, temperature=0.3),
    ]
    groups = fitter.fit_cases(cases, temperatures=[0.5, 1.0], baseline=0.5)["groups"]
    assert [(g["target_temperature"], g["fitted_temperature"]) for g in groups] == [
        (0.3, 0.5),
        (1.0, 1.0),
    ]


def test_reads_single_json_and_jsonl(fitter, tmp_path):
    a = fixture("train", "fit", 0.8)
    b = fixture("test", "heldout", 0.8)
    capture = tmp_path / "capture.jsonl"
    capture.write_text(json.dumps(a))
    assert fitter.read_cases(capture) == [a]
    capture.write_text(json.dumps(a) + "\n\n" + json.dumps(b) + "\n")
    assert fitter.read_cases(capture) == [a, b]


def test_fits_entropy_conditioning_and_keeps_scalar_control(fitter):
    baseline = fitter.Calibration(0.55)
    conditional = fitter.Calibration(0.55, entropy_scale=0.6)
    row = fitter.position_scores(
        {"logits": [math.log(4), 0.0], "target_probability": [0.5, 0.5]}
    )
    p = conditional.probabilities(row)[0]
    assert p > baseline.probabilities(row)[0]
    result = fitter.fit_cases(
        [fixture("train", "fit", p), fixture("heldout", "heldout", p)],
        temperatures=[0.55],
        entropy_scales=[-0.6, 0.6],
    )["groups"][0]
    assert result["fitted_entropy_scale"] == 0.6
    assert result["fitted_scalar_temperature"] == 0.55
    assert result["heldout"]["prompt_weighted_fitted_overlap"] == pytest.approx(1.0)
    assert result["heldout_scalar_overlap"] < 1.0


def test_prefix_reweighting_uses_joint_propose_and_accept_mass(fitter):
    base = fitter.Calibration(0.5)
    fitted = fitter.Calibration(1.0)
    row = {
        "logits": [math.log(4), 0.0],
        "target_probability": [0.8, 0.2],
    }
    winner = fitter.position_scores({**row, "proposal_index": 0})
    tail = fitter.position_scores({**row, "proposal_index": 1})
    rounds = (
        [fitter.CapturedRound((winner,), 1)] * 68
        + [fitter.CapturedRound((tail,), 1)] * 5
        + [fitter.CapturedRound((winner,), 0)] * 12
    )
    control = fitter.prefix_survival(rounds, base, base)
    report = fitter.prefix_survival(rounds, base, fitted)
    assert control["fitted_output_tokens_per_round_estimate"] == pytest.approx(
        1 + 73 / 85
    )
    assert report["fitted_output_tokens_per_round_estimate"] == pytest.approx(2.0)
    assert report["positions"][1]["effective_sample_size"] < 73
