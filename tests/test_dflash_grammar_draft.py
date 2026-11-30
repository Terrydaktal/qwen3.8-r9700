from fractions import Fraction
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "experiments/radiance-public/benchmark_dflash_grammar_draft.py"
)
SPEC = spec_from_file_location("benchmark_dflash_grammar_draft", SOURCE)
grammar = module_from_spec(SPEC)
SPEC.loader.exec_module(grammar)


def test_uniquely_legal_token_prefix_ends_before_alternate_tokenizations():
    assert grammar.forced_prefix(grammar.FIXTURE, (), 7) == (10,)
    assert grammar.allowed_tokens(grammar.FIXTURE, (10,)) == {11, 12}
    assert grammar.forced_prefix(grammar.FIXTURE, (10, 12), 7) == (13,)


def test_mask_renormalizes_and_forced_token_can_repair_empty_draft_support():
    assert grammar.proposal_distribution({7: 3, 8: 1, 9: 9}, {7, 8}, "masked") == {
        7: Fraction(3, 4),
        8: Fraction(1, 4),
    }
    assert grammar.proposal_distribution({9: 8}, {13}, "masked") == {}
    assert grammar.proposal_distribution({9: 8}, {13}, "masked_and_forced") == {
        13: Fraction(1),
    }
    assert grammar.proposal_distribution({9: 8}, {13, 14}, "masked_and_forced") == {}


def test_first_rejected_slot_uses_residual_then_replacement_grammar_state():
    sequences = ((0, 1, 3), (0, 2, 4))

    def target(prefix):
        return grammar.normalize(
            {token: 1 for token in grammar.allowed_tokens(sequences, prefix)}
        )

    def draft(prefix):
        if prefix == (0,):
            return {1: Fraction(1)}
        return target(prefix)

    outputs, rejected_at, accepted, exhausted = grammar.enumerate_round(
        target, draft, 3
    )
    assert outputs == {(0, 1, 3): Fraction(1, 2), (0, 2, 4): Fraction(1, 2)}
    assert rejected_at == {2: Fraction(1, 2)}
    assert accepted == 2
    assert exhausted == 0


def test_exhaustive_fixture_preserves_all_target_trajectories():
    policies = grammar.compare_policies()["policies"]
    assert all(policy["verified_trajectories"] == 4 for policy in policies.values())
    baseline = policies["unmasked"]
    masked = policies["masked"]
    forced = policies["masked_and_forced"]
    assert baseline["first_rejection"][1] > 0
    assert 1 not in masked["first_rejection"]
    assert 1 not in forced["first_rejection"]
    assert masked["proposal_exhaustion_probability"] > 0
    assert forced["proposal_exhaustion_probability"] == 0
    assert baseline["mean_accepted_draft_tokens"] < masked["mean_accepted_draft_tokens"]
    assert masked["mean_accepted_draft_tokens"] < forced["mean_accepted_draft_tokens"]
