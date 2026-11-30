import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/radiance-public")
)
from benchmark_dflash_ranked_suffix import (
    check_proposal_law,
    compare_repetition_fixtures,
    continuation_policy,
    greedy_route,
    suffix_matches,
)


def test_ranked_suffix_requires_committed_out_of_window_history():
    history = (10, 11, 12) * 4
    assert suffix_matches(history, 3) == ((10, 11, 12),)
    assert suffix_matches(history, 4) == ()
    assert suffix_matches(history, 12) == ()
    with pytest.raises(ValueError, match="minimum"):
        suffix_matches(history, 3, minimum=0)


def test_ranked_suffix_passes_the_actual_prefix_into_neural_fallback():
    observations = []

    def neural(prefix):
        observations.append(prefix)
        return 90

    assert greedy_route((10, 11, 12) * 4, 3, neural) == (
        (10, 11, 12, 90, 90, 90, 90),
        3,
    )
    assert observations[0] == (10, 11, 12)
    assert observations[-1] == (10, 11, 12, 90, 90, 90)


def test_suffix_probabilities_match_conditioned_frequency_and_abstention():
    matches = ((1, 2), (1, 2), (1, 3), (1,), (4, 5))
    assert continuation_policy(matches, ()) == {1: Fraction(1)}
    assert continuation_policy(matches, (), probabilistic=True) == {
        1: Fraction(4, 5),
        4: Fraction(1, 5),
    }
    assert continuation_policy(matches, (1,)) is None
    assert continuation_policy(matches, (4,)) == {5: Fraction(1)}


def test_synthetic_retrieval_replay_records_positive_and_negative_controls():
    actual = {
        item["fixture"]: (item["legacy_accepted"], item["ranked_accepted"])
        for item in compare_repetition_fixtures()
    }
    assert actual == {
        "repeated_edit": (0, 7),
        "recent_change": (7, 0),
        "tool_prefix": (4, 7),
        "fresh_prose": (7, 7),
    }
    assert check_proposal_law() == {"point_mass": 16, "frequency_sample": 16}
