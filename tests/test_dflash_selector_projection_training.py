import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/radiance-public")
)

import train_dflash_selector_projection as selector


def rows(count=8):
    return {
        "hidden_states": torch.tensor([[5.0, 0.0]] * count, dtype=torch.bfloat16),
        "predecessor_codes": torch.ones(count, 1, dtype=torch.bfloat16),
        "successor_codes": torch.tensor(
            [[[5.0], [-5.0], [0.0]]] * count, dtype=torch.bfloat16
        ),
        "unary_logits": torch.zeros(count, 3, dtype=torch.bfloat16),
        "baseline_logits": torch.zeros(count, 3),
        "target_probability": torch.tensor([[0.7, 0.2, 0.0]] * count),
        "candidate_mask": torch.tensor([[True, True, False]] * count),
        "position": torch.arange(count) % 7,
        "draft_temperature": torch.full((count,), 0.55),
    }


def manifest(tmp_path, entries):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"shards": entries}))
    return path


def capture(tmp_path, split, fixture):
    name = f"{split}.safetensors"
    data = {**rows(), "projection_weight": torch.zeros(1, 2, dtype=torch.bfloat16)}
    save_file(data, tmp_path / name, metadata={"format": selector.CAPTURE_FORMAT})
    return {
        "path": name,
        "fixture": fixture,
        "workload": "reasoning",
        "split": split,
        "seed": 17,
    }


def test_native_arithmetic_matches_serving_equation():
    inputs = rows(2)
    weight = torch.tensor([[0.21, 0.33]], dtype=torch.bfloat16)
    project = F.linear(inputs["hidden_states"], weight)
    edge = torch.einsum(
        "br,bkr->bk", project * inputs["predecessor_codes"], inputs["successor_codes"]
    )
    expected = inputs["unary_logits"] + edge
    assert torch.equal(selector.native_logits(inputs, weight), expected.float())


def test_w4_matches_native_clip_search_and_keeps_training_gradient():
    generator = torch.Generator().manual_seed(13)
    source = torch.randn(2, 256, generator=generator).bfloat16().float()
    source[0, :128].zero_()
    learned = source.requires_grad_()
    working = source.detach().reshape(2, 2, 128)
    amax = working.abs().amax(-1, keepdim=True)
    choices = torch.arange(20)[:, None, None, None]
    scales = (amax * (1 - 0.5 * choices / 20) / 7).clamp_min(1e-12).half().float()
    q = (working / torch.where(scales == 0, 1, scales)).round().clamp(-8, 7)
    dequantized = q * scales
    best = (dequantized - working).square().sum(-1).argmin(0, keepdim=True)
    expected = dequantized.gather(0, best[..., None].expand(-1, -1, -1, 128))[
        0
    ].reshape(2, 256)
    quantized, multiplier = selector.w4_clip_search(learned)
    assert torch.equal(quantized, expected.half().float())
    effective = selector.w4_train_weights(learned, multiplier)
    assert torch.equal(effective, quantized)
    effective.sum().backward()
    assert torch.equal(learned.grad, torch.ones_like(learned))


def test_training_exports_only_native_projection(tmp_path, monkeypatch):
    train = capture(tmp_path, "train", "train-01")
    validation = capture(tmp_path, "validation", "validation-01")
    path = manifest(tmp_path, [train, validation])
    output = tmp_path / "projection.safetensors"
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "trainer",
            str(path),
            "--output",
            str(output),
            "--report",
            str(report_path),
            "--learning-rates",
            "0.01",
            "--epochs",
            "2",
            "--threads",
            "1",
        ],
    )
    old_threads = torch.get_num_threads()
    try:
        selector.main()
    finally:
        torch.set_num_threads(old_threads)
    report = json.loads(report_path.read_text())
    assert (
        report["validation_selected"]["weighted_overlap"]
        > report["validation_baseline"]["weighted_overlap"]
    )
    assert (
        report["validation_baseline"]["cpu_native_baseline_probability_overlap"] == 1.0
    )
    assert "heldout_selected" not in report
    with safe_open(output, framework="pt") as artifact:
        assert artifact.keys() == [selector.PROJECTION_KEY]
        tensor = artifact.get_tensor(selector.PROJECTION_KEY)
        assert tensor.dtype == torch.bfloat16
        assert artifact.metadata()["format"] == selector.PROJECTION_FORMAT
        assert artifact.metadata()[
            "projection_weight_sha256"
        ] == selector.tensor_sha256(tensor)
        assert (
            artifact.metadata()["baseline_weight_sha256"]
            == report["baseline_weight_sha256"]
        )


def test_same_fixture_cannot_enter_validation(tmp_path):
    training = capture(tmp_path, "train", "shared")
    validation = {**capture(tmp_path, "validation", "shared"), "seed": 43}
    with pytest.raises(ValueError, match="one workload and split"):
        selector.read_manifest(manifest(tmp_path, [training, validation]))


def test_rejects_target_probability_on_masked_tokens(tmp_path):
    entry = capture(tmp_path, "train", "test-mask")
    data = {**rows(), "projection_weight": torch.zeros(1, 2, dtype=torch.bfloat16)}
    data["target_probability"][0, -1] = 0.05
    path = tmp_path / entry["path"]
    save_file(data, path, metadata={"format": selector.CAPTURE_FORMAT})
    with pytest.raises(ValueError, match="invalid sampled selector"):
        selector.validated_shard(
            selector.Capture(path, "test-mask", "reasoning", "train", 17)
        )


def test_full_training_exports_authenticated_changed_rows(tmp_path, monkeypatch):
    projection = torch.zeros((1, 128), dtype=torch.bfloat16)
    projection[0, 0] = 0.20
    predecessor = torch.full((8, 1), 0.5, dtype=torch.bfloat16)
    successor = torch.tensor(
        [[0.0], [0.0], [-0.5], [0.5], [0.0], [-0.25], [0.0], [0.0]],
        dtype=torch.bfloat16,
    )
    checkpoint = tmp_path / "checkpoint.safetensors"
    save_file(
        {
            selector.CHECKPOINT_KEY: projection,
            "candidate_selector.predecessor_codebook": predecessor,
            "candidate_selector.successor_codebook": successor,
        },
        checkpoint,
    )
    entries = []
    for split, pred_ids, cand_ids in (
        (
            "train",
            torch.ones(8, dtype=torch.int64),
            torch.tensor([[2, 3, 4]] * 8),
        ),
        (
            "validation",
            torch.tensor([1, 7] * 4),
            torch.tensor([[2, 3, 4], [2, 5, 4]] * 4),
        ),
    ):
        data = rows()
        data["hidden_states"] = F.pad(data["hidden_states"], (0, 126))
        data["predecessor_ids"] = pred_ids
        data["candidate_ids"] = cand_ids
        data["predecessor_codes"] = predecessor[pred_ids]
        data["successor_codes"] = successor[cand_ids]
        data["baseline_logits"] = selector.native_logits(
            data, selector.w4_clip_search(projection)[0], w4=True
        )
        data["projection_weight"] = projection
        name = f"{split}.safetensors"
        save_file(data, tmp_path / name, metadata={"format": selector.CAPTURE_FORMAT})
        entries.append(
            {
                "path": name,
                "fixture": split,
                "workload": "reasoning",
                "split": split,
                "seed": 17,
            }
        )
    output = tmp_path / "full.safetensors"
    report_path = tmp_path / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "trainer",
            str(manifest(tmp_path, entries)),
            "--full-selector",
            "--w4-checkpoint",
            str(checkpoint),
            "--output",
            str(output),
            "--report",
            str(report_path),
            "--learning-rates",
            "0.005",
            "--codebook-learning-rate",
            "0.04",
            "--epochs",
            "3",
            "--threads",
            "1",
        ],
    )
    old_threads = torch.get_num_threads()
    try:
        selector.main()
    finally:
        torch.set_num_threads(old_threads)
    report = json.loads(report_path.read_text())
    assert report["selected"]["parameterization"] == "full_selector"
    assert report["projection_arithmetic"] == "radiance_w4a16"
    assert (
        report["validation_selected"]["weighted_overlap"]
        > report["validation_baseline"]["weighted_overlap"]
    )
    with safe_open(output, framework="pt") as artifact:
        meta = artifact.metadata()
        assert meta["format"] == selector.FULL_SELECTOR_FORMAT
        assert not torch.equal(artifact.get_tensor(selector.PROJECTION_KEY), projection)
        for name, source, trained_ids in (
            ("predecessor", predecessor, [1]),
            ("successor", successor, [2, 3]),
        ):
            ids = artifact.get_tensor(f"{name}_ids")
            weights = artifact.get_tensor(f"{name}_codebook")
            assert ids.dtype == torch.int64
            assert ids.tolist() == trained_ids
            assert weights.dtype == torch.bfloat16
            assert (source[ids] != weights).any()
            assert meta[f"baseline_{name}_rows_sha256"] == selector.tensor_sha256(
                source[ids]
            )


def test_unknown_validation_ids_keep_original_codebooks():
    original = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.bfloat16)
    book = selector.CodebookRows.from_training(torch.tensor([1]), original)
    weights = book.parameter()
    with torch.no_grad():
        weights[0] = 9.0
    observed = torch.tensor([0, 1, 2])
    updated = book.lookup_codes(observed, original[observed], weights)
    assert updated.tolist() == [[1.0], [9.0], [3.0]]
    updated.sum().backward()
    assert weights.grad.coalesce().indices().tolist() == [[0]]
