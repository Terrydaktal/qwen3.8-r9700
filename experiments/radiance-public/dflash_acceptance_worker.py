"""Attach draft acceptance experiments to the isolated November worker."""

import os

from fourteen_worker import Worker as RetainedWorker


class Worker(RetainedWorker):
    def load_model(self, **kwargs):
        result = super().load_model(**kwargs)
        if not self._fourteen_results["sampled_dflash"]:
            raise RuntimeError("acceptance experiments require sampled DFlash2")

        from dflash_acceptance_diagnostics import install as install_diagnostics
        from dflash_draft_head_controls import install as install_head

        self._acceptance_diagnostics = install_diagnostics(self.model_runner)
        mode = os.environ["QWEN_BENCH_DRAFT_HEAD"]
        shadows = ("r128", "r256", "bf16") if mode == "shadow" else ()
        self._acceptance_head = install_head(
            self.model_runner,
            "r80" if shadows else mode,
            shadow_modes=shadows,
            observer=self._acceptance_diagnostics.record_shadow_candidates
            if shadows
            else None,
        )
        return result

    def qwen_acceptance_configure(self, temperature, sample_limit=None):
        self._fourteen_temperature(temperature)
        self._acceptance_diagnostics.configure(
            enabled=sample_limit is not None,
            proposal_temperature=temperature,
            sample_limit=0 if sample_limit is None else sample_limit,
        )
        return self._acceptance_head

    def qwen_acceptance_snapshot(self):
        return self._acceptance_diagnostics.snapshot()
