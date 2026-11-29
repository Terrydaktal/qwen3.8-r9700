"""Isolated RPCs for exact replay on the unmodified serving worker."""

import hashlib
import inspect
from pathlib import Path

from response_end_probe import ResponseEndProbe
from speed_candidate_worker import SpeedCandidateWorker
from target_replay import TargetReplay


class PrefetchQualification(ResponseEndProbe):
    def qwen_prefetch_receipt(self):
        runner = self.model_runner
        width = 1
        if runner.speculator is not None:
            width += self.vllm_config.speculative_config.num_speculative_tokens
        source = Path(inspect.getfile(SpeedCandidateWorker))
        return {
            "worker_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "width": width,
            "graph_mode": str(self.vllm_config.compilation_config.cudagraph_mode),
            "async_scheduling": self.vllm_config.scheduler_config.async_scheduling,
            "target_attention": getattr(
                self, "_qwen_speed_target_attention_candidate", None
            ),
            "target_gemm": getattr(self, "_qwen_speed_target_gemm_candidate", None),
            "draft_attention": getattr(
                self, "_qwen_speed_draft_attention_candidate", None
            ),
            "full_capture_count": len(
                getattr(self, "_qwen_speed_capture_bindings", ())
            ),
        }

    def qwen_prefetch_replay_begin(self, prefix, output):
        receipt = self.qwen_prefetch_receipt()
        width = receipt["width"]
        vocabulary = self.model_runner.model_config.hf_text_config.vocab_size
        if (
            getattr(self, "_qwen_prefetch_replay", None) is not None
            or receipt["async_scheduling"]
            or width not in (1, 8)
            or not 60_000 <= len(prefix) <= 202_000
            or len(output) not in (65, 321)
            or any(
                type(item) is not int or not 0 <= item < vocabulary for item in prefix
            )
            or any(
                type(item) is not int or not 0 <= item < vocabulary for item in output
            )
        ):
            raise ValueError("invalid isolated attention replay")
        if width == 8 and not receipt["full_capture_count"]:
            raise RuntimeError("M8 attention replay requires the serving FULL graph")
        probe = TargetReplay(self.model_runner, width, prefix, output)
        try:
            probe.attach()
        except BaseException:
            probe.hooks.close()
            raise
        self._qwen_prefetch_replay = probe
        return {"width": width, "positions": len(output) - 1}

    def qwen_prefetch_replay_finish(self):
        probe = self._qwen_prefetch_replay
        try:
            return probe.finish()
        finally:
            probe.hooks.close()
            self._qwen_prefetch_replay = None
