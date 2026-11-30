"""Capture and compare native selector weights on an isolated retained worker."""

import hashlib
import json
import re
from pathlib import Path

import torch
from dflash_acceptance_worker import Worker as AcceptanceWorker
from safetensors import safe_open
from safetensors.torch import load

ARTIFACT = "selector-projection.safetensors"
CAPTURE_ROOT = Path("/acceptance-state")
WEIGHT_KEY = "hidden_projection.weight"
CHECKPOINT_KEY = f"candidate_selector.{WEIGHT_KEY}"
CODEBOOKS = ("predecessor", "successor")
PROJECTION_FORMAT = "qwen-dflash2-selector-projection-v1"
FULL_FORMAT = "qwen-dflash2-full-selector-v1"


def digest_weight(weight):
    return hashlib.sha256(
        weight.contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def read_artifact(path, expected_sha, baseline):
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != expected_sha:
        raise ValueError("selector artifact digest differs")
    length = int.from_bytes(blob[:8], "little")
    if not 0 < length < len(blob) - 8:
        raise ValueError("invalid selector artifact header length")
    meta = json.loads(blob[8 : 8 + length]).get("__metadata__", {})
    if meta.get("format") not in (PROJECTION_FORMAT, FULL_FORMAT) or meta.get(
        "baseline_weight_sha256"
    ) != digest_weight(baseline):
        raise ValueError("selector artifact targets a different baseline projection")
    weights = load(blob)
    keys = {WEIGHT_KEY}
    if meta["format"] == FULL_FORMAT:
        for name in CODEBOOKS:
            keys.update((f"{name}_ids", f"{name}_codebook"))
    if weights.keys() != keys:
        raise ValueError("unexpected selector tensor inventory")
    weight = weights[WEIGHT_KEY]
    if (
        weight.shape != baseline.shape
        or weight.dtype != baseline.dtype
        or not torch.isfinite(weight).all()
        or meta.get("projection_weight_sha256") != digest_weight(weight)
    ):
        raise ValueError("invalid native selector projection")
    return weight, weights, meta


def load_selector(path, expected_sha, baseline, selector):
    projection, weights, meta = read_artifact(path, expected_sha, baseline)
    patches = []
    if meta["format"] == FULL_FORMAT:
        for name in CODEBOOKS:
            ids = weights[f"{name}_ids"]
            replacement = weights[f"{name}_codebook"]
            table = getattr(selector, f"{name}_codebook")
            if (
                ids.dtype != torch.int64
                or ids.ndim != 1
                or (ids.numel() and (ids[0] < 0 or ids[-1] >= len(table)))
                or not (ids[1:] > ids[:-1]).all()
                or replacement.shape != (len(ids), table.shape[1])
                or replacement.dtype != table.dtype
                or not torch.isfinite(replacement).all()
            ):
                raise ValueError(f"invalid {name} codebook patch")
            indices = ids.to(table.device)
            original = table.index_select(0, indices)
            if meta.get(f"baseline_{name}_rows_sha256") != digest_weight(
                original.cpu()
            ):
                raise ValueError(f"{name} codebook patch targets a different baseline")
            patches.append((table, indices, original, replacement.to(table.device)))
    return projection, patches


class Worker(AcceptanceWorker):
    def load_model(self, **kwargs):
        result = super().load_model(**kwargs)
        speculator = self.model_runner.speculator
        selector = speculator.model.model.candidate_selector
        self._native_selector = selector
        projection = selector.hidden_projection
        self._selector_weight = projection.weight
        self._selector_packed = None
        if self._selector_weight.numel():
            self._selector_baseline = self._selector_weight.detach().to(
                "cpu", copy=True
            )
        else:
            import radiance_w4

            method = projection.quant_method
            if not isinstance(method, radiance_w4._W4LinearMethod):
                raise RuntimeError("unknown loaded selector projection layout")
            checkpoint = Path(speculator.draft_model_config.model) / "model.safetensors"
            with safe_open(checkpoint, framework="pt", device="cpu") as archive:
                baseline = archive.get_tensor(CHECKPOINT_KEY)
            if (
                baseline.shape != (method.N, method.K)
                or baseline.dtype != torch.bfloat16
            ):
                raise RuntimeError(
                    "W4 selector projection differs from the pinned checkpoint geometry"
                )
            self._selector_packed = (method.wq, method.wsz)
            with torch.no_grad():
                prepared = self._pack_projection(baseline)
            if any(
                not torch.equal(live, repacked)
                for live, repacked in zip(self._selector_packed, prepared, strict=True)
            ):
                raise RuntimeError(
                    "pinned BF16 projection does not reproduce loaded W4 buffers"
                )
            self._selector_baseline = baseline
        self._selector_capture = self._install_selector_capture()
        self._selector_arms = {
            "control": (self._selector_baseline, self._packed_copy(), ())
        }
        self._active_selector_arm = "control"
        return result

    def _install_selector_capture(self):
        from dflash_selector_capture import install

        return install(
            self.model_runner,
            self._acceptance_diagnostics,
            projection_provider=lambda: self._selector_baseline,
        )

    def _packed_copy(self):
        if self._selector_packed is not None:
            return tuple(weight.clone() for weight in self._selector_packed)
        return None

    def _pack_projection(self, weight):
        from radiance_w4 import prepare

        return prepare(weight.to(self._selector_packed[0].device))

    def qwen_selector_capture_start(self, round_limit):
        self.qwen_acceptance_configure(0.55, 0)
        self._selector_capture.configure(round_limit, 0.55)
        return {"round_limit": round_limit}

    def qwen_selector_capture_finish(self, filename):
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,94}\.safetensors", filename):
            raise ValueError("invalid selector capture basename")
        result = self._selector_capture.write(CAPTURE_ROOT, filename)
        self._selector_capture.configure(0, 0.55)
        self.qwen_acceptance_configure(0.55)
        return result

    def _use_selector_arm(self, key):
        if self._active_selector_arm == key:
            return
        _, _, previous = self._selector_arms[self._active_selector_arm]
        projection, prepared, patches = self._selector_arms[key]
        with torch.no_grad():
            for table, ids, original, _ in previous:
                table.index_copy_(0, ids, original)
            if prepared is None:
                self._selector_weight.copy_(projection)
            else:
                for live, replacement in zip(
                    self._selector_packed, prepared, strict=True
                ):
                    live.copy_(replacement)
            for table, ids, _, replacement in patches:
                table.index_copy_(0, ids, replacement)
        self._active_selector_arm = key

    def qwen_selector_arm(self, arm, expected_sha=None):
        if arm == "candidate":
            if not isinstance(expected_sha, str) or not re.fullmatch(
                r"[a-f0-9]{64}", expected_sha
            ):
                raise ValueError("candidate needs an artifact digest")
            key = expected_sha
            if expected_sha not in self._selector_arms:
                self._use_selector_arm("control")
                with torch.no_grad():
                    weight, patches = load_selector(
                        CAPTURE_ROOT / ARTIFACT,
                        expected_sha,
                        self._selector_baseline,
                        self._native_selector,
                    )
                    prepared = (
                        self._pack_projection(weight)
                        if self._selector_packed is not None
                        else None
                    )
                self._selector_arms[expected_sha] = (weight, prepared, patches)
        elif arm == "control" and expected_sha is None:
            key = "control"
        else:
            raise ValueError("unknown selector arm")
        self._selector_capture.configure(0, 0.55)
        self.qwen_acceptance_configure(0.55)
        self._use_selector_arm(key)
        weight = self._selector_arms[key][0]
        projection_sha = digest_weight(weight)
        return {
            "arm": arm,
            "weight_sha256": projection_sha,
            "selector_sha256": expected_sha or projection_sha,
        }
