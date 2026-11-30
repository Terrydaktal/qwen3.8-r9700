"""Distill the final DFlash2 MLP convolution on verified public proposal states."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from dflash_selector_capture import (
    BACKBONE_FORMAT as FORMAT,
)
from dflash_selector_capture import (
    BACKBONE_WEIGHT_KEY as KEY,
)
from safetensors import safe_open
from safetensors.torch import save
from train_dflash_selector_projection import (
    per_row_loss,
    read_manifest,
    validated_shard,
    w4_clip_search,
    write_new,
)
from train_dflash_selector_projection import (
    tensor_sha256 as digest_weight,
)

BOUNDARY_FIELDS = (
    "mlp",
    "previous_mlp",
    "coefficients",
    "convolution_output",
    "residual",
    "candidate_head",
    "candidate_head_offsets",
)


def load_capture(capture):
    if not capture.receipt:
        raise ValueError("backbone training requires an authenticated capture receipt")
    projection, rows = validated_shard(capture)
    with safe_open(capture.path, framework="pt", device="cpu") as archive:
        metadata = archive.metadata()
        rows.update({key: archive.get_tensor(key) for key in BOUNDARY_FIELDS})
        weight = archive.get_tensor("conv_weight")
        norm = archive.get_tensor("norm_weight")
    names = (
        "backbone_format",
        "backbone_source_sha256",
        "conv_weight_sha256",
        "norm_weight_sha256",
        "norm_eps",
        "head_scale",
        "head_soft_cap",
        "live_projection_method",
        "projection_sha256",
    )
    source = {name: metadata.get(name) for name in names}
    if (
        source["backbone_format"] != FORMAT
        or any(
            value is None or value != capture.receipt.get(key)
            for key, value in source.items()
        )
        or digest_weight(weight) != source["conv_weight_sha256"]
        or digest_weight(norm) != source["norm_weight_sha256"]
    ):
        raise ValueError(
            f"backbone capture does not match its receipt for {capture.fixture}"
        )

    count, width = rows["hidden_states"].shape
    offsets = rows["candidate_head_offsets"]
    coefficients = rows["coefficients"]
    head = rows["candidate_head"]
    if (
        weight.shape != (2, width)
        or norm.shape != (width,)
        or coefficients.shape != (count, 2, width // 16)
        or head.ndim != 2
        or head.shape[1] != width
        or offsets.shape != rows["target_probability"].shape
        or offsets.dtype != torch.int64
        or offsets.min() < 0
        or offsets.max() >= len(head)
        or any(
            rows[key].shape != (count, width)
            for key in ("mlp", "previous_mlp", "convolution_output", "residual")
        )
    ):
        raise ValueError("incompatible DFlash2 MLP convolution capture geometry")
    for tensor in (weight, norm, *(rows[name] for name in BOUNDARY_FIELDS[:-1])):
        if tensor.dtype != torch.bfloat16 or not torch.isfinite(tensor).all():
            raise ValueError("expected finite native BF16 backbone tensors")
    return source, projection, weight, norm, rows


class Replay:
    def __init__(self, metadata, projection, base, norm, device):
        self.device = device
        self.base = base.to(device=device, dtype=torch.float32)
        self.norm = norm.to(device)
        self.eps = float(metadata["norm_eps"])
        self.scale = float(metadata["head_scale"])
        self.soft_cap = float(metadata["head_soft_cap"])
        if (
            not all(math.isfinite(x) for x in (self.eps, self.scale, self.soft_cap))
            or min(self.eps, self.scale) <= 0
            or self.soft_cap < 0
        ):
            raise ValueError("invalid backbone normalization or head settings")
        method = metadata["live_projection_method"]
        self.w4 = method == "_W4LinearMethod"
        if not self.w4 and method != "UnquantizedLinearMethod":
            raise ValueError(f"unsupported live selector projection method {method}")
        projection = projection.to(device)
        self.projection = (
            w4_clip_search(projection)[0] if self.w4 else projection.float()
        )

    def convolution(self, batch, weight):
        coefficients = batch["coefficients"].repeat_interleave(16, dim=-1)
        deltas = coefficients + weight.bfloat16()
        return deltas[:, 0] * batch["mlp"] + deltas[:, 1] * batch["previous_mlp"]

    def normalize(self, states):
        states = states.float()
        rms = (states.square().mean(-1, keepdim=True) + self.eps).rsqrt()
        return (states * rms).bfloat16() * self.norm

    def logits(self, batch, hidden):
        unary = (
            torch.bmm(batch["head"], hidden.float().unsqueeze(-1))
            .squeeze(-1)
            .bfloat16()
            .float()
        )
        unary = unary * self.scale
        if self.soft_cap:
            unary = torch.tanh(unary / self.soft_cap) * self.soft_cap
        projected = F.linear(
            hidden.half().float() if self.w4 else hidden.float(), self.projection
        ).bfloat16()
        left = (batch["predecessor_codes"] * projected).float()
        edge = (
            torch.bmm(batch["successor_codes"].float(), left.unsqueeze(-1))
            .squeeze(-1)
            .bfloat16()
        )
        return unary + edge

    def batch(self, rows, indices):
        offsets = rows["candidate_head_offsets"][indices]
        batch = {
            key: value[indices].to(self.device)
            for key, value in rows.items()
            if key not in ("candidate_head", "candidate_head_offsets")
        }
        batch["head"] = rows["candidate_head"][offsets].to(
            self.device, dtype=torch.float32
        )
        return batch

    def scores(self, batch, weight):
        # Anchor the surrogate to the served score at the frozen parameters.
        # The fixed shortlist is sufficient for fitting but the HTTP A/B must
        # let the real drafter choose a fresh shortlist on every iteration.
        with torch.no_grad():
            baseline_conv = self.convolution(batch, self.base)
            residual = batch["residual"].float() + batch["convolution_output"].float()
            baseline_hidden = self.normalize(residual)
            baseline_logits = self.logits(batch, batch["hidden_states"])
        delta = self.convolution(batch, weight).float() - baseline_conv.float()
        changed = self.normalize(residual + delta).float() - baseline_hidden.float()
        hidden = (batch["hidden_states"].float() + changed).bfloat16()
        scores = batch["baseline_logits"] + self.logits(batch, hidden) - baseline_logits
        return (scores / batch["draft_temperature"].unsqueeze(-1)).masked_fill(
            ~batch["candidate_mask"], -torch.inf
        )


@torch.no_grad()
def evaluate(replay, shards, weight, batch_size):
    by_fixture = {}
    overlap_by_position = Counter()
    counts_by_position = Counter()
    for capture, rows in shards:
        results = []
        for indices in torch.arange(len(rows["position"])).split(batch_size):
            batch = replay.batch(rows, indices)
            probs = replay.scores(batch, weight).softmax(-1)
            overlap = torch.minimum(probs, batch["target_probability"]).sum(-1).cpu()
            results.append(overlap)
            position = rows["position"][indices]
            for depth in position.unique().tolist():
                values = overlap[position == depth]
                overlap_by_position[depth] += values.sum().item()
                counts_by_position[depth] += values.numel()
        result = torch.cat(results)
        depth_weights = torch.exp(-0.35 * rows["position"].float())
        by_fixture.setdefault(capture.fixture, []).append(
            (result * depth_weights).sum().item() / depth_weights.sum().item()
        )
    return {
        "overlap": sum(sum(values) / len(values) for values in by_fixture.values())
        / len(by_fixture),
        "position_overlap": {
            depth: total / counts_by_position[depth]
            for depth, total in sorted(overlap_by_position.items())
        },
        "fixtures": len(by_fixture),
        "rows": sum(counts_by_position.values()),
    }


def fit(replay, train, validation, *, batch_size, epochs, learning_rate, seed):
    generator = torch.Generator().manual_seed(seed)
    base = replay.base.clone()
    parameter = torch.nn.Parameter(base.clone())
    optimizer = torch.optim.Adam([parameter], lr=learning_rate)
    baseline = evaluate(replay, validation, base, batch_size)
    best = base
    best_metrics = baseline
    history = []
    for epoch in range(epochs):
        for index in torch.randperm(len(train), generator=generator).tolist():
            _, rows = train[index]
            indices = torch.randperm(len(rows["position"]), generator=generator)
            for chunk in indices.split(batch_size):
                batch = replay.batch(rows, chunk)
                scores = replay.scores(batch, parameter)
                loss = per_row_loss(
                    scores,
                    batch["target_probability"],
                    batch["candidate_mask"],
                    "overlap",
                )
                weights = torch.exp(-0.35 * batch["position"].float())
                objective = (loss * weights).sum() / weights.sum()
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                optimizer.step()
                with torch.no_grad():
                    parameter.copy_(base + (parameter - base).clamp(-0.05, 0.05))

        current = evaluate(replay, validation, parameter.detach(), batch_size)
        history.append({"epoch": epoch + 1, **current})
        print(json.dumps(history[-1], allow_nan=False), flush=True)
        if current["overlap"] > best_metrics["overlap"]:
            best = parameter.detach().clone()
            best_metrics = current
    return best.cpu().bfloat16(), baseline, best_metrics, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=53)
    args = parser.parse_args()
    if (
        min(args.threads, args.batch_size, args.epochs) < 1
        or not 0 < args.learning_rate <= 0.01
    ):
        parser.error("invalid optimizer or batching settings")

    torch.set_num_threads(args.threads)
    shards = {"train": [], "validation": []}
    reference = None
    for capture in read_manifest(args.manifest):
        if capture.split not in shards:
            continue
        source, projection, weight, norm, rows = load_capture(capture)
        if reference is None:
            reference = source
            replay = Replay(source, projection, weight, norm, args.device)
        if source != reference:
            raise ValueError(
                "backbone captures were generated by different workers or weights"
            )
        shards[capture.split].append((capture, rows))
    fitted, original, selected, history = fit(
        replay,
        shards["train"],
        shards["validation"],
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    metadata = {
        "format": FORMAT,
        "backbone_source_sha256": reference["backbone_source_sha256"],
        "conv_weight_sha256": reference["conv_weight_sha256"],
        "norm_weight_sha256": reference["norm_weight_sha256"],
        "candidate_sha256": digest_weight(fitted),
    }
    changed = (fitted != replay.base.cpu()).sum().item()
    report = {
        "validation_baseline": original,
        "validation_selected": selected,
        "epochs": history,
        "train_fixtures": len({capture.fixture for capture, _ in shards["train"]}),
        "train_rows": sum(rows["position"].numel() for _, rows in shards["train"]),
        "changed_weights": changed,
        "artifact": metadata,
    }
    write_new(
        args.report, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    )
    if changed:
        write_new(args.output, save({KEY: fitted}, metadata=metadata))


if __name__ == "__main__":
    main()
