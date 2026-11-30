"""Capture and compare a DFlash2 backbone parameter in an isolated worker."""

import hashlib
import inspect
import os
import re
from functools import wraps
from pathlib import Path

import torch
from dflash_selector_capture import (
    BACKBONE_FORMAT as FORMAT,
)
from dflash_selector_capture import (
    BACKBONE_WEIGHT_KEY as KEY,
)
from dflash_selector_capture import (
    SelectorCapture,
    _stage,
    install,
)
from dflash_selector_worker import CAPTURE_ROOT, digest_weight
from dflash_selector_worker import Worker as SelectorWorker
from safetensors import safe_open

ARTIFACT = "backbone.safetensors"


def boundary(model):
    conv = model.layers[-1].mlp_conv
    if len(model.layers) != 5 or conv.taps != 2 or conv.block_size != 8:
        raise ValueError("backbone pilot requires the pinned five-layer D7 drafter")
    return conv, model.norm


def drafter_source_digest(model):
    with Path(inspect.getfile(type(model))).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class BackboneCapture(SelectorCapture):
    def __init__(self, speculator, *, projection_provider=None):
        super().__init__(speculator, projection_provider=projection_provider)
        self.model = speculator.model.model
        self.conv, self.norm = boundary(self.model)
        if not hasattr(self.model, "do_not_compile"):
            raise RuntimeError("pinned DFlash2 compile control is missing")
        # AOT reuse can bypass the hooks even though capture and timing run in
        # different containers. Use this model's normal eager entry point for
        # capture. The target compiler and isolated timing worker stay active.
        self.model.do_not_compile = True
        self.head = speculator.model.lm_head.weight
        processor = speculator.model.candidate_logits_processor
        self.head_scale = processor.scale
        self.head_soft_cap = processor.soft_cap or 0.0
        if self.steps != 7 or self.head.dtype != torch.bfloat16:
            raise ValueError("backbone pilot requires D7 and a BF16 shared LM head")
        if self.norm.weight.dtype != torch.bfloat16 or self.norm.variance_size_override:
            raise ValueError("backbone pilot requires a standard final BF16 RMS norm")
        self.mlp = None
        self.residual = None
        self.normalized = None
        self.boundary = None

        finish = self.conv.finish
        norm_forward = self.norm.forward

        @wraps(finish)
        def finish_and_stage(hidden, coefficients):
            self.mlp = _stage(self.mlp, (hidden[:8], coefficients[:8]))
            return finish(hidden, coefficients)

        @wraps(norm_forward)
        def norm_and_stage(hidden, residual=None):
            if residual is None:
                raise RuntimeError("DFlash2 final norm is missing its residual")
            self.residual = _stage(self.residual, (hidden[:8], residual[:8]))
            normalized, summed_residual = norm_forward(hidden, residual)
            self.normalized = _stage(self.normalized, (normalized[:8],))
            return normalized, summed_residual

        self.conv.finish = finish_and_stage
        self.norm.forward = norm_and_stage

    def stage_inputs(self, hidden, candidate_ids, unary):
        super().stage_inputs(hidden, candidate_ids, unary)
        if self.mlp is None or self.residual is None or self.normalized is None:
            return
        indices = self.speculator.sample_indices[: self.steps].long()
        mlp, coefficients = self.mlp
        output, residual = self.residual
        self.boundary = _stage(
            self.boundary,
            (
                mlp[indices],
                mlp[indices - 1],
                coefficients[indices],
                output[indices],
                residual[indices],
                self.normalized[0][indices],
                indices,
            ),
        )

    def record(self, **kwargs):
        previous = len(self.records)
        super().record(**kwargs)
        if len(self.records) == previous:
            return
        if self.boundary is None:
            raise RuntimeError("DFlash2 backbone capture did not stage its input block")
        mlp, predecessor, coefficients, output, residual, normalized, indices = (
            self.boundary
        )
        record = self.records[-1]
        rows = record["position"].to(indices.device)
        if not torch.equal(indices[rows], rows + 1) or not torch.equal(
            normalized[rows], self.inputs[0][rows]
        ):
            raise RuntimeError(
                "DFlash2 final MLP rows do not match the requested draft positions"
            )
        record.update(
            mlp=mlp[rows].cpu(),
            previous_mlp=predecessor[rows].cpu(),
            coefficients=coefficients[rows].cpu(),
            convolution_output=output[rows].cpu(),
            residual=residual[rows].cpu(),
        )

    def extend_shard(self, tensors, metadata):
        token_ids, offsets = tensors["candidate_ids"].unique(return_inverse=True)
        tensors.update(
            candidate_head=self.head.index_select(
                0, token_ids.to(self.head.device)
            ).cpu(),
            candidate_head_offsets=offsets,
            conv_weight=self.conv.base_kernel[1].detach().cpu(),
            norm_weight=self.norm.weight.detach().cpu(),
        )
        metadata.update(
            backbone_format=FORMAT,
            backbone_source_sha256=drafter_source_digest(self.model),
            conv_weight_sha256=digest_weight(tensors["conv_weight"]),
            norm_weight_sha256=digest_weight(tensors["norm_weight"]),
            norm_eps=repr(float(self.norm.variance_epsilon)),
            head_scale=repr(float(self.head_scale)),
            head_soft_cap=repr(float(self.head_soft_cap)),
        )


class Worker(SelectorWorker):
    def load_model(self, **kwargs):
        result = super().load_model(**kwargs)
        model = self.model_runner.speculator.model.model
        self._backbone_conv, self._backbone_norm = boundary(model)
        self._backbone_base = (
            self._backbone_conv.base_kernel[1].detach().to("cpu", copy=True)
        )
        self._backbone_source_sha = drafter_source_digest(model)
        self._backbone_active = "control"
        self._backbone_candidate = None
        self._backbone_proof = False
        self._backbone_target_sha = None
        diagnostics = self._acceptance_diagnostics
        record = diagnostics.record

        @wraps(record)
        def record_target(target, *args, **kwargs):
            if self._backbone_proof and self._backbone_target_sha is None:
                self._backbone_target_sha = digest_weight(target[0].detach().cpu())
            return record(target, *args, **kwargs)

        diagnostics.record = record_target
        return result

    def _install_selector_capture(self):
        if os.getenv("QWEN_BENCH_BACKBONE_CAPTURE") != "1":
            return None
        return install(
            self.model_runner,
            self._acceptance_diagnostics,
            projection_provider=lambda: self._selector_baseline,
            capture_type=BackboneCapture,
        )

    def qwen_selector_capture_start(self, round_limit):
        if self._selector_capture is None or self._backbone_active != "control":
            raise RuntimeError(
                "backbone capture requires its capture worker in the control arm"
            )
        return super().qwen_selector_capture_start(round_limit)

    def qwen_backbone_proof(self, enable):
        self._backbone_proof = enable
        sha = self._backbone_target_sha
        self._backbone_target_sha = None
        return sha

    def _load_backbone(self, expected_sha):
        path = CAPTURE_ROOT / ARTIFACT
        if not path.is_file() or path.stat().st_size > 4 * self._backbone_base.numel():
            raise ValueError("invalid backbone artifact size")
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != expected_sha:
                raise ValueError("backbone artifact digest differs")
        with safe_open(path, framework="pt", device="cpu") as archive:
            metadata = archive.metadata()
            want = {
                "format": FORMAT,
                "backbone_source_sha256": self._backbone_source_sha,
                "conv_weight_sha256": digest_weight(self._backbone_base),
                "norm_weight_sha256": digest_weight(
                    self._backbone_norm.weight.detach().cpu()
                ),
            }
            if archive.keys() != [KEY] or any(
                metadata.get(key) != value for key, value in want.items()
            ):
                raise ValueError(
                    "backbone artifact targets a different drafter or baseline"
                )
            weight = archive.get_tensor(KEY)
        if weight.shape != self._backbone_base.shape or weight.dtype != torch.bfloat16:
            raise ValueError("invalid backbone weight layout")
        if not torch.isfinite(weight).all() or metadata.get(
            "candidate_sha256"
        ) != digest_weight(weight):
            raise ValueError("invalid backbone weight values")
        return weight

    def qwen_selector_arm(self, arm, expected_sha=None):
        if arm == "control" and expected_sha is None:
            key, weight = "control", self._backbone_base
        elif arm == "candidate" and re.fullmatch(r"[a-f0-9]{64}", expected_sha or ""):
            key = expected_sha
            if self._backbone_candidate is None or self._backbone_candidate[0] != key:
                self._backbone_candidate = key, self._load_backbone(key)
            _, weight = self._backbone_candidate
        else:
            raise ValueError("unknown backbone arm or missing artifact digest")
        if self._selector_capture is not None:
            self._selector_capture.configure(0, 0.55)
        self.qwen_backbone_proof(False)
        self.qwen_acceptance_configure(0.55)
        if self._backbone_active != key:
            with torch.no_grad():
                self._backbone_conv.base_kernel[1].copy_(weight)
            self._backbone_active = key
        return {"arm": arm, "weight_sha256": digest_weight(weight)}
