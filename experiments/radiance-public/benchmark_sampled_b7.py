"""Check sampled fixed-width tree verification using known target probabilities."""

import argparse
import json
import math
import random
from collections import Counter
from itertools import product

from qwen_r9700_lab.dflash_trained_tree import verify_greedy_tree
from qwen_r9700_lab.tree_attention_contract import (
    TreeAttentionMetadata,
    validate_tree_metadata,
)


def verify_sampled_tree(tree: TreeAttentionMetadata, sampled_tokens):
    """Walk once along target draws made from the corresponding branch rows.

    Each draw uses the target's filtered distribution given that row's ancestry.
    Reaching a row must depend only on earlier draws. Unique sibling tokens
    guarantee the existing matching kernel follows a single path, without
    choosing one of several identical prefixes based on later sampled output.
    """
    if len(set(zip(tree.parent, tree.tokens, strict=True))) != tree.node_count:
        raise ValueError("sampled verification requires unique sibling tokens")
    return verify_greedy_tree(tree, sampled_tokens)


def expected_yield(tree, distributions):
    """Each accepted node contributes the target probability of its path."""
    mass = []
    for token, parent in zip(tree.tokens, tree.parent, strict=True):
        probability = distributions[parent + 1][token]
        mass.append(probability if parent == -1 else probability * mass[parent])
    return 1 + sum(mass)


def check_gpu(tree, examples):
    import torch

    from qwen_r9700_lab.dflash_b7_gpu_runtime import (
        B7VerifierOutputs,
        verify_best_first_b7_out,
    )

    device = torch.device("cuda")
    outputs = B7VerifierOutputs.allocate(torch, device)
    token_rows = torch.tensor((0, *tree.tokens), device=device, dtype=torch.int64)
    parents = torch.tensor(tree.parent, device=device, dtype=torch.int32)
    sampled = torch.empty((1, 8), device=device, dtype=torch.int64)
    count = torch.empty((1,), device=device, dtype=torch.int32)
    cases = 0
    for draws, reference in examples:
        target = torch.tensor(draws, device=device, dtype=torch.int64)
        for capacity in range(1, 9):
            verify_best_first_b7_out(
                torch,
                target_argmax=target,
                transition_tokens=token_rows,
                parent=parents,
                sampled=sampled,
                num_sampled=count,
                outputs=outputs,
                commit_capacity=capacity,
            )
            expected = reference.output_tokens[:capacity]
            nodes = reference.accepted_node_indices[: capacity - 1]
            assert count.item() == len(expected)
            assert tuple(sampled[0, : len(expected)].tolist()) == expected
            assert outputs.accepted_count.item() == len(nodes)
            assert tuple(outputs.accepted_nodes[: len(nodes)].tolist()) == nodes
            assert outputs.accepted_leaf_physical_row.item() == (
                nodes[-1] + 1 if nodes else 0
            )
            cases += 1
    return cases


def run(samples=65536, gpu=False):
    # Tokens are artificial. The third successor is masked in several rows,
    # and branches with the same depth have different target probabilities.
    distributions = (
        (0.53, 0.36, 0.11),
        (0.50, 0.30, 0.20),
        (0.86, 0.14, 0.00),
        (0.11, 0.76, 0.13),
        (0.64, 0.36, 0.00),
        (0.46, 0.00, 0.54),
        (0.26, 0.61, 0.13),
        (0.35, 0.00, 0.65),
    )
    tree = validate_tree_metadata(
        {
            "tokens": [0, 1, 0, 1, 0, 1, 0],
            "parent": [-1, -1, 0, 0, 1, 2, 4],
            "depth": [0, 0, 1, 1, 1, 2, 2],
            "ancestor_mask": [0, 0, 1, 1, 2, 5, 18],
            "primary_path": [0, 2, 5],
        }
    )
    children = {
        key: node for node, key in enumerate(zip(tree.parent, tree.tokens, strict=True))
    }
    exact_counts = Counter()
    examples = {}
    frequency = Counter()
    rng = random.Random(17029)
    for draws in product(range(3), repeat=tree.node_count + 1):
        probability = math.prod(
            row[token] for row, token in zip(distributions, draws, strict=True)
        )
        if probability:
            verified = verify_sampled_tree(tree, draws)
            exact_counts[verified.output_tokens] += probability
            examples.setdefault(verified.output_tokens, (draws, verified))
            first_row = -1
            for node in verified.accepted_node_indices:
                assert tree.parent[node] == first_row
                first_row = node
            assert verified.accepted_replay_rows()[-1] == first_row + 1
    for output, probability in exact_counts.items():
        ancestor = -1
        direct = 1.0
        for token in output:
            direct *= distributions[ancestor + 1][token]
            ancestor = children.get((ancestor, token), -1)
        assert math.isclose(probability, direct, rel_tol=1e-12, abs_tol=1e-12)
        assert ancestor == -1
    assert math.isclose(sum(exact_counts.values()), 1.0, rel_tol=1e-12)
    expected = expected_yield(tree, distributions)
    enumerated = sum(len(tokens) * mass for tokens, mass in exact_counts.items())
    assert math.isclose(enumerated, expected, rel_tol=1e-12)
    for _ in range(samples):
        draws = [rng.choices(range(3), weights=row)[0] for row in distributions]
        result = verify_sampled_tree(tree, draws)
        frequency[result.output_tokens[0]] += 1
    observed = [frequency[token] / samples for token in range(3)]
    for actual, target in zip(observed, distributions[0], strict=True):
        assert abs(actual - target) <= 6 * math.sqrt(target * (1 - target) / samples)
    return {
        "scope": "synthetic target rows, CPU reference, fixed seven-node tree",
        "sampled_rounds": samples,
        "output_trajectories_verified": len(exact_counts),
        "expected_emitted_tokens_per_round": expected,
        "target_first_token_probabilities": distributions[0],
        "sampled_first_token_frequencies": observed,
        "gpu_verifier_cases": check_gpu(tree, examples.values()) if gpu else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    print(json.dumps(run(gpu=parser.parse_args().gpu), indent=2))
