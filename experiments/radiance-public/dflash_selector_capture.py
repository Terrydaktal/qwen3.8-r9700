"""Save selector training rows from the isolated synthetic DFlash2 benchmark."""

import hashlib
import inspect
import math
import os
import re
from functools import wraps
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

BACKBONE_FORMAT = "qwen-dflash2-backbone-mlp-conv-v1"
BACKBONE_WEIGHT_KEY = "layers.4.mlp_conv.base_kernel.output"

FORMAT = "qwen-dflash2-selector-sampled-v1"
MAX_ROUNDS = 512


def _stage(buffers, sources):
    # These copies are part of the disposable worker's draft graph and replay
    # into fixed addresses. One active request may occupy a graph with padding.
    if buffers is None:
        buffers = tuple(torch.empty_like(tensor) for tensor in sources)
    for destination, source in zip(buffers, sources, strict=True):
        destination.copy_(source)
    return buffers


class SelectorCapture:
    def __init__(self, speculator, *, projection_provider=None):
        self.speculator = speculator
        self.selector = speculator.model.model.candidate_selector
        self.steps = speculator.num_speculative_steps
        self.top_k = speculator.selector_top_k
        self.projection_provider = projection_provider
        self.inputs = None
        self.edge_scores = None
        self.configure(0, 0.55)

    def configure(self, round_limit, draft_temperature):
        if (
            type(round_limit) is not int
            or not 0 <= round_limit <= MAX_ROUNDS
            or isinstance(draft_temperature, bool)
            or not isinstance(draft_temperature, (int, float))
            or not math.isfinite(draft_temperature)
            or not 0 <= draft_temperature <= 100
        ):
            raise ValueError("invalid selector training capture settings")
        self.round_limit = round_limit
        self.draft_temperature = draft_temperature
        self.records = []

    def stage_inputs(self, hidden, candidate_ids, unary):
        spec = self.speculator
        if (
            candidate_ids.ndim != 2
            or candidate_ids.shape[-1] != self.top_k
            or candidate_ids.shape != unary.shape
            or hidden.shape[0] != candidate_ids.shape[0]
            or hidden.shape[0] < self.steps
            or hidden.shape[0] % self.steps
        ):
            raise RuntimeError("unexpected native selector input shape")
        anchor = spec.input_buffers.input_ids.index_select(0, spec._anchor_indices[:1])
        self.inputs = _stage(
            self.inputs,
            (
                hidden[: self.steps],
                candidate_ids[: self.steps],
                unary[: self.steps],
                anchor,
                spec.sample_idx_mapping[:1],
                spec.sample_pos[: self.steps],
            ),
        )

    def stage_edges(self, scores):
        if scores.ndim != 4 or scores.shape[1:] != (self.steps, self.top_k, self.top_k):
            raise RuntimeError("unexpected native selector score shape")
        (self.edge_scores,) = _stage(
            (self.edge_scores,) if self.edge_scores is not None else None,
            (scores[0],),
        )

    @torch.no_grad()
    def record(
        self,
        *,
        candidate_ids,
        proposed,
        reached,
        support,
        target_probability,
        realized_logits,
        target_temperature,
        verify_context,
    ):
        if len(self.records) >= self.round_limit:
            return
        rows = reached.nonzero().flatten()
        if not rows.numel():
            return
        if self.inputs is None or self.edge_scores is None or verify_context is None:
            raise RuntimeError("verified proposal has no staged native selector inputs")
        slot, anchor, proposal_positions = verify_context
        hidden, staged_ids, unary, staged_anchor, staged_slot, staged_positions = (
            self.inputs
        )
        depth = candidate_ids.shape[0]
        aligned = (
            (staged_slot[0] == slot)
            & (staged_anchor[0] == anchor)
            & (staged_positions[rows] == proposal_positions[rows]).all()
            & (staged_ids[rows] == candidate_ids[rows]).all()
        )
        if not aligned.item():
            raise RuntimeError("native selector inputs do not match the verified draft")

        # Scores are indexed by the preceding candidate in the sampled path.
        # At slot zero every predecessor is the actual committed anchor.
        choices = (candidate_ids == proposed[:, None]).int().argmax(dim=-1)
        predecessors = torch.cat((anchor.reshape(1), proposed[:-1]))
        previous_indices = torch.cat((choices.new_zeros(1), choices[:-1]))
        baseline = self.edge_scores[:depth][rows, previous_indices[rows]].float()
        effective_temperature = self.draft_temperature or target_temperature
        sampled = realized_logits[rows] * effective_temperature
        mask = support[rows]
        if not torch.allclose(baseline[mask], sampled[mask], rtol=2e-5, atol=2e-5):
            raise RuntimeError("native selector scores do not match the proposal law")

        # Store only reached rows. The token IDs bind the sliced codes to the
        # original codebooks so training can update a row across occurrences.
        n = rows.numel()
        reached_predecessors = predecessors[rows]
        reached_candidates = candidate_ids[rows]
        self.records.append(
            {
                "hidden_states": hidden[rows].cpu(),
                "predecessor_ids": reached_predecessors.to(
                    device="cpu", dtype=torch.int64
                ),
                "candidate_ids": reached_candidates.to(device="cpu", dtype=torch.int64),
                "predecessor_codes": self.selector.predecessor_codebook[
                    reached_predecessors
                ].cpu(),
                "successor_codes": self.selector.successor_codebook[
                    reached_candidates
                ].cpu(),
                "unary_logits": unary[rows].cpu(),
                "target_probability": target_probability[rows].cpu(),
                "baseline_logits": baseline.cpu(),
                "candidate_mask": mask.cpu(),
                "position": rows.cpu(),
                "round": torch.full(
                    (n,), len(self.records), dtype=torch.int64, device="cpu"
                ),
                "draft_temperature": torch.full(
                    (n,), effective_temperature, dtype=torch.float32, device="cpu"
                ),
            }
        )

    @torch.no_grad()
    def write(self, directory, filename):
        """Publish a create-only training shard under the isolated worker's mount."""
        from safetensors.torch import save_file

        directory = Path(directory)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}\.safetensors", filename):
            raise ValueError("invalid selector shard name")
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("selector shard directory must be a real directory")
        stat = directory.stat()
        if stat.st_uid != os.geteuid() or stat.st_mode & 0o077:
            raise ValueError("selector shard directory must be owner-only")
        if not self.records:
            raise RuntimeError("selector capture has no reached sampled rows")

        tensors = {
            name: torch.cat([record[name] for record in self.records]).contiguous()
            for name in self.records[0]
        }
        layer = self.selector.hidden_projection
        native = layer.weight
        projection = (
            self.projection_provider()
            if self.projection_provider is not None
            else native
        )
        expected_shape = (
            tensors["predecessor_codes"].shape[-1],
            tensors["hidden_states"].shape[-1],
        )
        if projection.shape != expected_shape or projection.dtype != torch.bfloat16:
            raise RuntimeError("selector shard needs the pinned BF16 source projection")
        projection = projection.detach().cpu().contiguous()
        tensors["projection_weight"] = projection
        with Path(inspect.getfile(type(self.selector))).open("rb") as source:
            source_sha = hashlib.file_digest(source, "sha256").hexdigest()
        projection_sha = hashlib.sha256(
            projection.view(torch.uint8).numpy()
        ).hexdigest()
        metadata = {
            "format": FORMAT,
            "selector_source_sha256": source_sha,
            "projection_sha256": projection_sha,
            "projection_dtype": str(projection.dtype),
            "projection_storage": "provided_source_bf16"
            if self.projection_provider is not None
            else "native_bf16",
            "live_projection_method": type(
                getattr(layer, "quant_method", None)
            ).__name__,
        }
        self.extend_shard(tensors, metadata)
        path = directory / filename
        with NamedTemporaryFile(
            dir=directory, prefix=".selector-", suffix=".tmp"
        ) as temporary:
            save_file(tensors, temporary.name, metadata=metadata)
            with Path(temporary.name).open("rb") as serialized:
                digest = hashlib.file_digest(serialized, "sha256").hexdigest()
            os.link(temporary.name, path)
        return {
            "path": str(path),
            "sha256": digest,
            "rounds": len(self.records),
            "rows": tensors["position"].numel(),
            **metadata,
        }

    def extend_shard(self, tensors, metadata):
        pass


def install(
    runner, diagnostics, *, projection_provider=None, capture_type=SelectorCapture
):
    """Stage selector input tensors before capturing the isolated worker's graphs."""
    spec = runner.speculator
    capture = capture_type(spec, projection_provider=projection_provider)
    compute_candidates = spec.model.compute_candidates
    sample_path = spec._sample_path

    @wraps(compute_candidates)
    def staged_candidates(hidden):
        candidate_ids, unary = compute_candidates(hidden)
        capture.stage_inputs(hidden, candidate_ids, unary)
        return candidate_ids, unary

    @wraps(sample_path)
    def staged_path(candidate_ids, scores, num_reqs):
        capture.stage_edges(scores)
        return sample_path(candidate_ids, scores, num_reqs)

    spec.model.compute_candidates = staged_candidates
    spec._sample_path = staged_path
    diagnostics.training_capture = capture
    return capture
