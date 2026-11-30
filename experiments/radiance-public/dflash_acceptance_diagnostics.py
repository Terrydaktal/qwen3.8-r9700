"""Measure probability overlap on the isolated DFlash2 benchmark worker."""

import math
from functools import wraps

import torch


def unique_candidates(candidate_ids):
    indices = torch.arange(candidate_ids.shape[-1], device=candidate_ids.device)
    repeated = (candidate_ids[:, :, None] == candidate_ids[:, None, :]) & (
        indices[:, None] > indices[None, :]
    )
    return ~repeated.any(dim=-1)


def position_probabilities(target_logits, draft_logits, candidate_ids, temperature):
    """Return post-filter target and actual proposal mass in shortlist order."""
    target_logits = target_logits.float()
    draft_logits = draft_logits.float() / temperature
    target_norm = torch.logsumexp(target_logits, dim=-1, keepdim=True)
    draft_norm = torch.logsumexp(draft_logits, dim=-1, keepdim=True)
    scores = draft_logits.gather(1, candidate_ids)
    support = torch.isfinite(scores) & unique_candidates(candidate_ids)
    target = (target_logits.gather(1, candidate_ids) - target_norm).exp()
    proposal = (scores - draft_norm).exp()
    return (
        torch.where(support, target, 0.0),
        torch.where(support, proposal, 0.0),
        scores,
        support,
        target_norm,
        draft_norm,
    )


class Diagnostics:
    def __init__(self, steps, candidates):
        self.steps = steps
        self.candidates = candidates
        self.shadow_candidates = {}
        self.training_capture = None
        self.configure(False)

    def configure(self, enabled, proposal_temperature=0.55, sample_limit=0):
        """Start a fresh isolated capture. Zero proposal temperature means target T."""
        if (
            type(enabled) is not bool
            or isinstance(proposal_temperature, bool)
            or not isinstance(proposal_temperature, (int, float))
            or not math.isfinite(proposal_temperature)
            or not 0 <= proposal_temperature <= 100
            or type(sample_limit) is not int
            or not 0 <= sample_limit <= 4096
        ):
            raise ValueError("invalid DFlash2 acceptance capture settings")
        self.enabled = enabled
        self.proposal_temperature = proposal_temperature
        self.sample_limit = sample_limit
        self.samples = []
        self.totals = None
        self.shadow_totals = {}
        self.skipped_greedy = 0
        return {
            "enabled": enabled,
            "proposal_temperature": proposal_temperature,
            "sample_limit": sample_limit,
        }

    def record_shadow_candidates(self, mode, candidate_ids):
        """Register alternate shortlist IDs in the same draft query graph."""
        if not mode or candidate_ids.shape[-1] != self.candidates:
            raise ValueError("unexpected alternate DFlash2 shortlist")
        rows = candidate_ids.reshape(-1, self.candidates)
        if rows.shape[0] < self.steps or rows.shape[0] % self.steps:
            raise ValueError("unexpected alternate DFlash2 shortlist depth")
        # Replay may pad the draft query graph to multiple requests. The real
        # request is always first, and the verifier hook rejects other batches.
        rows = rows[: self.steps]
        if mode not in self.shadow_candidates:
            self.shadow_candidates[mode] = torch.empty_like(rows)
        self.shadow_candidates[mode].copy_(rows)

    @torch.no_grad()
    def record(
        self,
        target,
        draft,
        candidate_ids,
        proposed,
        emitted,
        temperature,
        *,
        verify_context=None,
    ):
        depth = target.shape[0]
        p, q, scores, support, target_norm, draft_norm = position_probabilities(
            target, draft, candidate_ids, temperature
        )
        positions = torch.arange(depth, device=target.device)
        # The sample count includes one target correction or bonus token. A
        # placeholder ends the proposed chain, without counting as a rejection.
        reached = (positions < emitted) & (proposed >= 0).cumprod(dim=0).bool()
        accepted = reached & (positions < emitted - 1)
        support_mass = p.sum(dim=-1)
        overlap = torch.minimum(p, q).sum(dim=-1)
        matches = (candidate_ids == proposed[:, None]) & support
        proposed_in_support = matches.any(dim=-1)
        valid = (
            torch.isfinite(target_norm[:, 0])
            & torch.isfinite(draft_norm[:, 0])
            & ((q.sum(dim=-1) - 1).abs() < 2e-5)
            & proposed_in_support
        )
        point_mass = support[0].sum() == 1
        present = reached & valid
        totals = torch.stack(
            (
                present,
                present & accepted,
                torch.where(present, support_mass, 0.0),
                torch.where(present, overlap, 0.0),
                reached & ~valid,
            ),
            dim=-1,
        ).double()
        if self.totals is None:
            self.totals = totals.new_zeros((2, self.steps, totals.shape[-1]))
        self.totals[0, :depth].add_(totals * ~point_mass)
        self.totals[1, :depth].add_(totals * point_mass)

        shadow_reached = present & ~point_mass
        for mode, shadow_ids in self.shadow_candidates.items():
            ids = shadow_ids[:depth]
            probabilities = (target.float().gather(1, ids) - target_norm).exp()
            mass = torch.where(unique_candidates(ids), probabilities, 0.0).sum(dim=-1)
            values = torch.stack(
                (shadow_reached, torch.where(shadow_reached, mass, 0.0)), dim=-1
            ).double()
            if mode not in self.shadow_totals:
                self.shadow_totals[mode] = values.new_zeros((self.steps, 2))
            self.shadow_totals[mode][:depth].add_(values)

        if self.training_capture is not None:
            self.training_capture.record(
                candidate_ids=candidate_ids,
                proposed=proposed,
                reached=shadow_reached,
                support=support,
                target_probability=p,
                realized_logits=scores,
                target_temperature=temperature,
                verify_context=verify_context,
            )

        if len(self.samples) < self.sample_limit:
            effective_temperature = self.proposal_temperature or temperature
            # The cached scores are scaled by target T / proposal T so the
            # verifier can recover q using its normal target temperature input.
            # Remove that scaling for offline calibration. No IDs are saved.
            raw_scores = scores * effective_temperature
            self.samples.append(
                (
                    raw_scores,
                    p,
                    support,
                    present & ~point_mass,
                    (accepted & ~point_mass).sum(),
                    matches.int().argmax(dim=-1),
                )
            )

    def snapshot(self):
        all_totals = (
            self.totals.tolist()
            if self.totals is not None
            else [[[0] * 5 for _ in range(self.steps)] for _ in range(2)]
        )
        invalid = sum(row[4] for source in all_totals for row in source)
        if invalid:
            raise RuntimeError(
                f"{int(invalid)} reached draft positions had invalid probability evidence"
            )

        def position_rows(values):
            return [
                {
                    "position": i + 1,
                    "reached": int(reached),
                    "accepted": int(accepted),
                    "target_shortlist_mass": coverage / reached if reached else None,
                    "overlap": overlap / reached if reached else None,
                    "missing_mass": max(0.0, 1.0 - coverage / reached)
                    if reached
                    else None,
                    "selector_loss": max(0.0, (coverage - overlap) / reached)
                    if reached
                    else None,
                }
                for i, (reached, accepted, coverage, overlap, _) in enumerate(values)
            ]

        rounds = []
        for sample in self.samples:
            scores, probabilities, support, reached, accepted, choices = (
                tensor.tolist() for tensor in sample
            )
            rows = []
            for values, masses, valid, observed, choice in zip(
                scores, probabilities, support, reached, choices, strict=True
            ):
                if observed:
                    ranks = [i for i, keep in enumerate(valid) if keep]
                    rows.append(
                        {
                            "logits": [values[i] for i in ranks],
                            "target_probability": [masses[i] for i in ranks],
                            "candidate_ranks": ranks,
                            "proposal_index": ranks.index(choice),
                        }
                    )
            if rows:
                rounds.append({"positions": rows, "accepted": accepted})
        return {
            "positions": position_rows(all_totals[0]),
            "point_mass_positions": position_rows(all_totals[1]),
            "skipped_greedy": self.skipped_greedy,
            "shadow_positions": {
                mode: [
                    {
                        "position": i + 1,
                        "reached": int(reached),
                        "target_shortlist_mass": mass / reached if reached else None,
                    }
                    for i, (reached, mass) in enumerate(totals.tolist())
                ]
                for mode, totals in self.shadow_totals.items()
            },
            "rounds": rounds,
        }


def install(runner):
    """Observe the dense token-level verifier on the single-request worker."""
    spec = runner.speculator
    rejection = runner.rejection_sampler
    if (
        rejection is None
        or not hasattr(rejection, "_verify")
        or not hasattr(spec, "_cached_candidate_ids")
        or spec.draft_logits is None
        or runner.adaptive_verification is not None
    ):
        raise ValueError(
            "acceptance diagnostics require one-request probabilistic DFlash2"
        )
    stats = Diagnostics(spec.num_speculative_steps, spec.selector_top_k)
    verify = rejection._verify

    @wraps(verify)
    def capture(
        logits,
        draft_logits,
        draft_sampled,
        pos,
        cu_num_logits,
        idx_mapping,
        idx_mapping_np,
        expanded_idx_mapping,
        expanded_local_pos,
    ):
        result = verify(
            logits,
            draft_logits,
            draft_sampled,
            pos,
            cu_num_logits,
            idx_mapping,
            idx_mapping_np,
            expanded_idx_mapping,
            expanded_local_pos,
        )
        depth = logits.shape[0] - 1
        if stats.enabled and depth:
            if (
                idx_mapping_np.size != 1
                or not 1 <= depth <= stats.steps
                or rejection.synthetic_conditional_rates is not None
                or rejection.use_block_verification
                or draft_logits is not spec.draft_logits
                or (logits.is_cuda and torch.cuda.is_current_stream_capturing())
            ):
                raise RuntimeError(
                    "acceptance capture requires the dense token-level verifier"
                )
            slot = int(idx_mapping_np[0])
            temperature = float(rejection.sampler.sampling_states.temperature.np[slot])
            if temperature > 0:
                stats.record(
                    result[0][:-1],
                    draft_logits[slot, :depth],
                    spec._cached_candidate_ids[slot, :depth],
                    draft_sampled[1:],
                    result[2][0],
                    temperature,
                    verify_context=(slot, draft_sampled[0], pos[1:])
                    if stats.training_capture is not None
                    else None,
                )
            else:
                stats.skipped_greedy += 1
        return result

    rejection._verify = capture
    return stats
