"""Fit the native DFlash2 selector to sampled target probabilities."""

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save

CAPTURE_FORMAT = "qwen-dflash2-selector-sampled-v1"
PROJECTION_FORMAT = "qwen-dflash2-selector-projection-v1"
FULL_SELECTOR_FORMAT = "qwen-dflash2-full-selector-v1"
PROJECTION_KEY = "hidden_projection.weight"
CHECKPOINT_KEY = "candidate_selector.hidden_projection.weight"
W4_GROUP = 128
W4_CLIP_STEPS = 20
FIELDS = (
    "hidden_states",
    "predecessor_codes",
    "successor_codes",
    "unary_logits",
    "target_probability",
    "baseline_logits",
    "candidate_mask",
    "position",
    "draft_temperature",
)
SPLITS = ("train", "validation", "heldout")
CODEBOOK_FIELDS = {
    "predecessor": ("predecessor_ids", "predecessor_codes"),
    "successor": ("candidate_ids", "successor_codes"),
}


@dataclass(frozen=True)
class Capture:
    path: Path
    fixture: str
    workload: str
    split: str
    seed: int
    receipt: dict | None = None


def tensor_sha256(weight):
    return hashlib.sha256(
        weight.detach().cpu().contiguous().view(torch.uint8).numpy()
    ).hexdigest()


def read_manifest(path):
    captures = []
    fixture_splits = {}
    identities = set()
    paths = set()
    entries = json.loads(path.read_text())["shards"]
    for entry in entries:
        capture = Capture(
            (path.parent / entry["path"]).resolve(),
            entry["fixture"],
            entry["workload"],
            entry["split"],
            entry["seed"],
            entry.get("receipt"),
        )
        if (
            capture.split not in SPLITS
            or not isinstance(capture.fixture, str)
            or not capture.fixture
            or not isinstance(capture.workload, str)
            or not capture.workload
            or type(capture.seed) is not int
        ):
            raise ValueError(
                "capture requires a named fixture, workload, split, and integer seed"
            )
        if capture.path in paths or (capture.fixture, capture.seed) in identities:
            raise ValueError("duplicate selector capture")
        if fixture_splits.setdefault(
            capture.fixture, (capture.split, capture.workload)
        ) != (capture.split, capture.workload):
            raise ValueError(
                "a fixture must use one workload and split across all seeds"
            )
        paths.add(capture.path)
        identities.add((capture.fixture, capture.seed))
        captures.append(capture)
    if not all(
        any(capture.split == split for capture in captures) for split in SPLITS[:2]
    ):
        raise ValueError("independent training and validation fixtures are required")
    return captures


def validated_shard(capture, checkpoint_weight=None, checkpoint_codebooks=None):
    if capture.receipt:
        with capture.path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != capture.receipt.get(
                "sha256"
            ):
                raise ValueError(f"capture digest differs for {capture.fixture}")
    with safe_open(capture.path, framework="pt", device="cpu") as archive:
        metadata = archive.metadata() or {}
        if metadata.get("format") != CAPTURE_FORMAT:
            raise ValueError(
                f"unrecognized sampled selector capture {capture.path.name}"
            )
        projection = archive.get_tensor("projection_weight")
        rows = {key: archive.get_tensor(key) for key in FIELDS}
        if checkpoint_codebooks is not None:
            keys = set(archive.keys())
            for id_key, _ in CODEBOOK_FIELDS.values():
                if id_key not in keys:
                    raise ValueError(f"full selector capture lacks {id_key}")
                rows[id_key] = archive.get_tensor(id_key)
    count, candidates = rows["target_probability"].shape
    if capture.receipt and (
        count != capture.receipt.get("rows")
        or any(
            metadata.get(name) != capture.receipt.get(name)
            for name in (
                "selector_source_sha256",
                "projection_sha256",
                "projection_dtype",
            )
        )
        or tensor_sha256(projection) != metadata.get("projection_sha256")
    ):
        raise ValueError(f"capture metadata differs for {capture.fixture}")
    if checkpoint_weight is not None:
        if projection.numel() != 0 and not torch.equal(projection, checkpoint_weight):
            raise ValueError(f"checkpoint projection disagrees with {capture.fixture}")
        projection = checkpoint_weight
    if projection.ndim != 2:
        raise ValueError("packed selector capture requires --w4-checkpoint")
    rank, hidden = projection.shape
    expected = {
        "hidden_states": (count, hidden),
        "predecessor_codes": (count, rank),
        "successor_codes": (count, candidates, rank),
        "unary_logits": (count, candidates),
        "baseline_logits": (count, candidates),
        "candidate_mask": (count, candidates),
        "position": (count,),
        "draft_temperature": (count,),
    }
    if (
        count < 1
        or candidates < 2
        or rank < 1
        or hidden < 1
        or projection.dtype != torch.bfloat16
    ):
        raise ValueError("expected nonempty rows and native BF16 projection weights")
    if any(rows[key].shape != shape for key, shape in expected.items()):
        raise ValueError("sampled selector tensors have incompatible shapes")

    mask = rows["candidate_mask"]
    target = rows["target_probability"]
    temperature = rows["draft_temperature"]
    positions = rows["position"]
    if (
        mask.dtype != torch.bool
        or not mask.any(dim=1).all()
        or not torch.isfinite(projection).all()
        or not torch.isfinite(temperature).all()
        or (temperature <= 0).any()
        or positions.dtype != torch.int64
        or ((positions < 0) | (positions >= 7)).any()
        or not torch.isfinite(target).all()
        or (target < 0).any()
        or (target.sum(dim=1) > 1.0001).any()
        or (target[~mask] != 0).any()
    ):
        raise ValueError("invalid sampled selector support, temperature, or position")
    for key in (
        "hidden_states",
        "predecessor_codes",
        "successor_codes",
        "unary_logits",
        "baseline_logits",
    ):
        value = (
            rows[key]
            if key not in ("unary_logits", "baseline_logits")
            else rows[key][mask]
        )
        if not torch.is_floating_point(value) or not torch.isfinite(value).all():
            raise ValueError(f"invalid selector values for {key}")
    rows["unary_logits"] = rows["unary_logits"].masked_fill(~mask, 0)
    rows["baseline_logits"] = rows["baseline_logits"].masked_fill(~mask, 0)
    if checkpoint_codebooks is not None:
        for name, (id_key, code_key) in CODEBOOK_FIELDS.items():
            token_ids = rows[id_key]
            codes = rows[code_key]
            pinned = checkpoint_codebooks[name]
            if (
                token_ids.shape != codes.shape[:-1]
                or token_ids.dtype != torch.int64
                or (token_ids < 0).any()
                or (token_ids >= pinned.shape[0]).any()
            ):
                raise ValueError(f"invalid {name} token IDs for {capture.fixture}")
            if codes.dtype != pinned.dtype or not torch.equal(pinned[token_ids], codes):
                raise ValueError(
                    f"captured {name} rows disagree with the pinned codebook"
                )
    return projection, rows


@torch.no_grad()
def w4_grid(weight, multiplier):
    """Match Radiance's signed per-group quantization grid and FP16 scale."""
    groups = weight.detach().bfloat16().float().unflatten(-1, (-1, W4_GROUP))
    scales = (groups.abs().amax(-1) * multiplier / 7).clamp_min(1e-12).half().float()
    safe_scales = torch.where(scales == 0, 1, scales)
    quantized = (groups / safe_scales.unsqueeze(-1)).round().clamp(-8, 7)
    product = quantized * scales.unsqueeze(-1)
    return product, (product - groups).square().sum(-1)


@torch.no_grad()
def w4_clip_search(weight):
    """Search the same 20 candidate clip factors as radiance_w4.quantize."""
    best, error = w4_grid(weight, 1.0)
    multiplier = torch.ones_like(error)
    for index in range(1, W4_CLIP_STEPS):
        factor = 1.0 - 0.5 * index / W4_CLIP_STEPS
        current, current_error = w4_grid(weight, factor)
        improves = current_error < error
        multiplier = torch.where(improves, factor, multiplier)
        error = torch.where(improves, current_error, error)
        best = torch.where(improves.unsqueeze(-1), current, best)
    return best.flatten(-2).half().float(), multiplier


def w4_train_weights(weight, multiplier):
    # Refit exact clipping at each epoch and when scoring serialized candidates.
    # Within an epoch retain its per-group factors and recompute the bins and
    # scales at each update. The backward pass uses straight-through rounding.
    product, _ = w4_grid(weight, multiplier)
    quantized = product.flatten(-2).half().float()
    return weight + (quantized - weight).detach()


def native_logits(rows, weight, *, w4=False):
    """Evaluate one reached predecessor per row, rounding at native BF16 boundaries."""
    hidden = rows["hidden_states"]
    if w4:
        projected = F.linear(hidden.half().float(), weight).bfloat16()
    else:
        projected = F.linear(hidden.float(), weight.bfloat16().float()).bfloat16()
    left = (rows["predecessor_codes"] * projected).bfloat16().float()
    edge = (
        torch.bmm(rows["successor_codes"].float(), left.unsqueeze(-1))
        .squeeze(-1)
        .bfloat16()
    )
    return (rows["unary_logits"] + edge).float()


def load_split(
    captures,
    split,
    weight_digest,
    *,
    depth_decay,
    batch_size,
    checkpoint_weight=None,
    checkpoint_codebooks=None,
):
    records = [capture for capture in captures if capture.split == split]
    if not records:
        return None, weight_digest, None
    seeds_per_fixture = Counter(capture.fixture for capture in records)
    fixtures_per_workload = Counter(
        {capture.fixture: capture.workload for capture in records}.values()
    )
    chunks = []
    chunks_by_workload = {}
    projection = None
    offset = 0
    for capture in records:
        current_projection, rows = validated_shard(
            capture, checkpoint_weight, checkpoint_codebooks
        )
        current_digest = tensor_sha256(current_projection)
        if weight_digest is not None and weight_digest != current_digest:
            raise ValueError("selector captures disagree on the frozen projection")
        weight_digest = current_digest
        if projection is None:
            projection = current_projection
        position_weights = torch.exp(-rows["position"].float() * depth_decay)
        group_weight = 1 / (
            len(fixtures_per_workload)
            * fixtures_per_workload[capture.workload]
            * seeds_per_fixture[capture.fixture]
        )
        rows["objective_weight"] = (
            position_weights / position_weights.sum() * group_weight
        )
        end = offset + len(position_weights)
        chunks_by_workload.setdefault(capture.workload, []).append(
            torch.arange(offset, end)
        )
        offset = end
        chunks.append(rows)
    merged = {key: torch.cat([chunk[key] for chunk in chunks]) for key in chunks[0]}
    with torch.no_grad():
        w4 = checkpoint_weight is not None
        effective = w4_clip_search(projection)[0] if w4 else projection
        merged["reference_logits"] = torch.cat(
            [
                native_logits(batch, effective, w4=w4)
                for batch in batches(merged, batch_size)
            ]
        )
    return (merged, chunks_by_workload, records), weight_digest, projection


def batches(rows, batch_size, indices=None):
    count = len(rows["position"])
    if indices is None:
        indices = torch.arange(count)
    for batch in indices.split(batch_size):
        yield {key: value[batch] for key, value in rows.items()}


@dataclass(frozen=True)
class CodebookRows:
    ids: torch.Tensor
    original: torch.Tensor
    lookup: torch.Tensor

    @classmethod
    def from_training(cls, token_ids, checkpoint):
        ids = torch.unique(token_ids, sorted=True)
        lookup = torch.full((len(checkpoint),), len(ids), dtype=torch.long)
        lookup[ids] = torch.arange(len(ids))
        return cls(ids, checkpoint[ids], lookup)

    def parameter(self):
        padding = torch.zeros_like(self.original[:1])
        return torch.nn.Parameter(torch.cat((self.original, padding)).float())

    def lookup_codes(self, ids, codes, weight):
        indices = self.lookup[ids]
        padding = len(self.ids)
        trained = F.embedding(indices, weight, padding_idx=padding, sparse=True)
        return torch.where(
            (indices != padding).unsqueeze(-1), trained.bfloat16(), codes
        )

    def export(self, weight):
        stored = weight[: len(self.ids)].detach().bfloat16()
        changed = (stored != self.original).any(dim=-1)
        return self.ids[changed], stored[changed], self.original[changed]


def logits_for(batch, weights, *, w4=False, codebooks=None):
    # Anchor the CPU response to the exact captured GPU scores. The native
    # calculation supplies the change from the original projection, including
    # the BF16 weight rounding that will also be present in the artifact.
    if codebooks is not None:
        batch = dict(batch)
        for name, (ids, codes) in CODEBOOK_FIELDS.items():
            source, parameter = codebooks[name]
            batch[codes] = source.lookup_codes(batch[ids], batch[codes], parameter)
    changed = native_logits(batch, weights, w4=w4) - batch["reference_logits"]
    scores = (batch["baseline_logits"] + changed) / batch[
        "draft_temperature"
    ].float().unsqueeze(-1)
    return scores.masked_fill(~batch["candidate_mask"], -torch.inf)


def per_row_loss(scores, target, mask, objective):
    log_prob = scores.log_softmax(-1)
    cross_entropy = -(target * log_prob.masked_fill(~mask, 0)).sum(-1)
    if objective == "cross_entropy":
        return cross_entropy
    overlap = torch.minimum(target, log_prob.exp()).sum(-1)
    return 1 - overlap + 0.1 * cross_entropy


@torch.no_grad()
def metrics(dataset, weights, batch_size, *, w4=False, codebooks=None):
    rows, groups, records = dataset
    overlap = []
    native_reference_overlap = []
    effective = w4_clip_search(weights)[0] if w4 else weights
    for batch in batches(rows, batch_size):
        target = batch["target_probability"].float()
        q = logits_for(batch, effective, w4=w4, codebooks=codebooks).softmax(-1)
        overlap.append(torch.minimum(target, q).sum(-1))
        cpu_logits = batch["reference_logits"] / batch["draft_temperature"].unsqueeze(
            -1
        )
        cpu_q = cpu_logits.masked_fill(~batch["candidate_mask"], -torch.inf).softmax(-1)
        exact_logits = batch["baseline_logits"].float() / batch[
            "draft_temperature"
        ].unsqueeze(-1)
        exact_q = exact_logits.masked_fill(
            ~batch["candidate_mask"], -torch.inf
        ).softmax(-1)
        native_reference_overlap.append(torch.minimum(exact_q, cpu_q).sum(-1))
    overlap = torch.cat(overlap)
    reference_agreement = torch.cat(native_reference_overlap)
    return {
        "rows": len(rows["position"]),
        "fixtures": len({r.fixture for r in records}),
        "weighted_overlap": float((overlap * rows["objective_weight"]).sum()),
        "workload_overlap": {
            name: float(overlap[torch.cat(index)].mean())
            for name, index in groups.items()
        },
        "position_overlap": {
            str(position): float(overlap[rows["position"] == position].mean())
            for position in rows["position"].unique().tolist()
        },
        "cpu_native_baseline_probability_overlap": float(reference_agreement.mean()),
    }


def fit(
    train,
    validation,
    original,
    *,
    epochs,
    batch_size,
    seed,
    learning_rates,
    w4=False,
    checkpoint_codebooks=None,
    codebook_learning_rate=0.0002,
):
    train_rows, _, _ = train
    reference = original.float()
    baseline = metrics(validation, reference, batch_size, w4=w4)
    best = None
    best_metrics = None
    best_fit = None
    sweep = []
    training_codebooks = None
    if checkpoint_codebooks is not None:
        training_codebooks = {
            "predecessor": CodebookRows.from_training(
                train_rows["predecessor_ids"], checkpoint_codebooks["predecessor"]
            ),
            "successor": CodebookRows.from_training(
                train_rows["candidate_ids"][train_rows["candidate_mask"]],
                checkpoint_codebooks["successor"],
            ),
        }
    parameterization = "full_selector" if training_codebooks else "full_projection"
    settings = [
        (parameterization, objective, learning_rate)
        for objective in ("cross_entropy", "overlap")
        for learning_rate in learning_rates
    ]
    if training_codebooks is None:
        settings.extend(("row_scale", "overlap", rate) for rate in (0.003, 0.01))
    best_codebooks = None
    for parameterization, objective, learning_rate in settings:
        scales_only = parameterization == "row_scale"
        # Row scales learn one value per projection channel. Both training
        # modes export the same native matrix and inference operation.
        initial = (
            torch.zeros_like(reference[:, :1]) if scales_only else reference.clone()
        )
        parameter = torch.nn.Parameter(initial)
        optimizer = torch.optim.AdamW([parameter], lr=learning_rate, weight_decay=0)
        codebooks = book_optimizer = None
        if training_codebooks is not None:
            codebooks = {
                name: (book, book.parameter())
                for name, book in training_codebooks.items()
            }
            book_optimizer = torch.optim.SparseAdam(
                [value for _, value in codebooks.values()], lr=codebook_learning_rate
            )
        generator = torch.Generator().manual_seed(seed)
        for epoch in range(1, epochs + 1):
            weights = reference * (1 + parameter) if scales_only else parameter
            multiplier = w4_clip_search(weights)[1] if w4 else None
            for batch in batches(
                train_rows,
                batch_size,
                torch.randperm(len(train_rows["position"]), generator=generator),
            ):
                weights = reference * (1 + parameter) if scales_only else parameter
                effective = w4_train_weights(weights, multiplier) if w4 else weights
                scores = logits_for(batch, effective, w4=w4, codebooks=codebooks)
                errors = per_row_loss(
                    scores,
                    batch["target_probability"],
                    batch["candidate_mask"],
                    objective,
                )
                importance = batch["objective_weight"]
                loss = (errors * importance).sum() / importance.sum()
                loss = loss + 200 * (weights - reference).square().mean()
                optimizer.zero_grad(set_to_none=True)
                if book_optimizer is not None:
                    book_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if book_optimizer is not None:
                    book_optimizer.step()
            updated = parameter.detach()
            current = (reference * (1 + updated) if scales_only else updated).to(
                original.dtype
            )
            score = metrics(validation, current, batch_size, w4=w4, codebooks=codebooks)
            variant = {
                "parameterization": parameterization,
                "trainable_parameters": parameter.numel(),
                "objective": objective,
                "learning_rate": learning_rate,
                "epoch": epoch,
                "validation_overlap": score["weighted_overlap"],
            }
            if codebooks is not None:
                variant["codebook_learning_rate"] = codebook_learning_rate
                variant["trainable_parameters"] += sum(
                    book.original.numel() for book, _ in codebooks.values()
                )
            sweep.append(variant)
            if (
                best is None
                or score["weighted_overlap"] > best_metrics["weighted_overlap"]
            ):
                best = current.clone()
                best_metrics = score
                best_fit = variant
                if codebooks is not None:
                    best_codebooks = {
                        name: (book, values.detach().clone())
                        for name, (book, values) in codebooks.items()
                    }
    report = {
        "validation_baseline": baseline,
        "validation_selected": best_metrics,
        "selected": best_fit,
        "sweep": sweep,
    }
    if training_codebooks is not None:
        report["captured_codebook_rows"] = {
            name: len(book.ids) for name, book in training_codebooks.items()
        }
        return (best, best_codebooks), report
    return best, report


def write_new(path, data):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}."
    ) as temporary:
        temporary.write(data)
        temporary.flush()
        os.fsync(temporary.fileno())
        os.link(temporary.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument(
        "--learning-rates", type=float, nargs="+", default=(0.00002, 0.00007)
    )
    parser.add_argument("--depth-decay", type=float, default=0.20)
    parser.add_argument(
        "--w4-checkpoint",
        type=Path,
        help="pinned draft checkpoint with the source BF16 projection",
    )
    parser.add_argument(
        "--full-selector",
        action="store_true",
        help="train both codebooks on their captured token IDs along with the projection",
    )
    parser.add_argument("--codebook-learning-rate", type=float, default=0.0002)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size and threads must be positive")
    if (
        not math.isfinite(args.depth_decay)
        or args.depth_decay < 0
        or any(not math.isfinite(lr) or lr <= 0 for lr in args.learning_rates)
        or not math.isfinite(args.codebook_learning_rate)
        or args.codebook_learning_rate <= 0
    ):
        parser.error(
            "depth decay must be nonnegative and learning rates must be positive"
        )
    if (
        args.output.resolve() == args.report.resolve()
        or args.output.exists()
        or args.report.exists()
    ):
        parser.error("output and report must be different new paths")
    torch.set_num_threads(args.threads)
    checkpoint_weight = None
    checkpoint_codebooks = None
    if args.full_selector and args.w4_checkpoint is None:
        parser.error("--full-selector requires the pinned --w4-checkpoint")
    if args.w4_checkpoint:
        with safe_open(args.w4_checkpoint, framework="pt", device="cpu") as checkpoint:
            checkpoint_weight = checkpoint.get_tensor(CHECKPOINT_KEY)
            if args.full_selector:
                checkpoint_codebooks = {
                    name: checkpoint.get_tensor(f"candidate_selector.{name}_codebook")
                    for name in CODEBOOK_FIELDS
                }
        if checkpoint_weight.ndim != 2 or checkpoint_weight.shape[1] % W4_GROUP:
            parser.error("invalid grouped W4 selector projection")
        if checkpoint_codebooks is not None:
            for weight in checkpoint_codebooks.values():
                if (
                    weight.ndim != 2
                    or weight.shape[1] != checkpoint_weight.shape[0]
                    or weight.dtype != torch.bfloat16
                ):
                    parser.error("invalid native BF16 selector codebook")
    w4 = checkpoint_weight is not None
    captures = read_manifest(args.manifest)
    options = {
        "depth_decay": args.depth_decay,
        "batch_size": args.batch_size,
        "checkpoint_weight": checkpoint_weight,
        "checkpoint_codebooks": checkpoint_codebooks,
    }
    train, digest, original = load_split(captures, "train", None, **options)
    validation, _, _ = load_split(captures, "validation", digest, **options)
    candidate, report = fit(
        train,
        validation,
        original,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        learning_rates=args.learning_rates,
        w4=w4,
        checkpoint_codebooks=checkpoint_codebooks,
        codebook_learning_rate=args.codebook_learning_rate,
    )
    heldout, _, _ = load_split(captures, "heldout", digest, **options)
    report["train_rows"] = len(train[0]["position"])
    report["train_fixtures"] = len({capture.fixture for capture in train[2]})
    report["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    report["baseline_weight_sha256"] = digest
    selected_codebooks = None
    if checkpoint_codebooks is not None:
        candidate, selected_codebooks = candidate
    report["projection_weight_sha256"] = tensor_sha256(candidate)
    report["seed"] = args.seed
    report["depth_decay"] = args.depth_decay
    report["projection_arithmetic"] = "radiance_w4a16" if w4 else "bf16"
    if heldout is not None:
        report["heldout_baseline"] = metrics(heldout, original, args.batch_size, w4=w4)
        report["heldout_selected"] = metrics(
            heldout, candidate, args.batch_size, w4=w4, codebooks=selected_codebooks
        )
    metadata = {
        "format": PROJECTION_FORMAT,
        **{
            name: report[name]
            for name in ("baseline_weight_sha256", "projection_weight_sha256")
        },
    }
    artifact = {PROJECTION_KEY: candidate.contiguous()}
    if selected_codebooks is not None:
        metadata["format"] = FULL_SELECTOR_FORMAT
        report["changed_codebook_rows"] = {}
        for name, (book, values) in selected_codebooks.items():
            ids, trained, baseline = book.export(values)
            artifact[f"{name}_ids"] = ids
            artifact[f"{name}_codebook"] = trained
            metadata[f"baseline_{name}_rows_sha256"] = tensor_sha256(baseline)
            report["changed_codebook_rows"][name] = ids.numel()
    write_new(args.output, save(artifact, metadata))
    write_new(
        args.report, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    )


if __name__ == "__main__":
    main()
