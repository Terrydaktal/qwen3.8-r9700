"""Use the retained target operators in an isolated D7/D15 drafter comparison."""

import hashlib
import inspect
import os
from pathlib import Path

from fourteen_retained import after_load, before_load
from host_embedding import EMBEDDING_SHAPE, host_embedding_during_load
from speed_matched_stage_worker import SpeedMatchedStageWorker


def dspine_host_embedding(worker, draft_model_type):
    # Use the serving adapter with the single drafter-type check specialized.
    method = inspect.unwrap(host_embedding_during_load)
    path = Path(inspect.getfile(method))
    pin = "79540dbed326d69313d87cfa2335859fd1401deb63cc556a7dc5e94ab0d87afa"
    if hashlib.sha256(path.read_bytes()).hexdigest() != pin:
        raise ValueError("DSpine requires the pinned host embedding adapter")
    source = (
        inspect.getsource(method)
        .replace(
            "isinstance(draft, DFlash2Qwen3ForCausalLM)",
            "isinstance(draft, draft_model_type)",
        )
        .replace("DFlash2 drafter did not", "DSpine drafter did not")
        .replace("target and DFlash2 share", "target and DSpine share")
    )
    namespace = {**method.__globals__, "draft_model_type": draft_model_type}
    exec(compile(source, str(path), "exec"), namespace)  # noqa: S102
    return namespace[method.__name__](worker)


class Worker(SpeedMatchedStageWorker):
    def load_model(self, **kwargs):
        import torch
        from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3ForCausalLM
        from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
        from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head

        config = self.vllm_config
        spec_config = config.speculative_config
        speculator = self.model_runner.speculator
        if (
            spec_config is None
            or spec_config.method != "dflash"
            or not isinstance(speculator, DFlash2Speculator)
            or speculator.draft_logits is None
        ):
            raise ValueError("comparison requires a probabilistic DFlash runner")

        draft_config = spec_config.draft_model_config
        if config.model_config.max_model_len > draft_config.max_model_len:
            raise ValueError("comparison window exceeds drafter rotary capacity")
        uses_dspine = "DSpineDraftModel" in draft_config.architectures
        steps = spec_config.num_speculative_tokens
        if uses_dspine:
            from vllm.model_executor.models.qwen3_dspine import DSpineQwen3ForCausalLM
            from vllm.v1.worker.gpu.spec_decode.dspine_speculator import (
                DSpineSpeculator,
            )

            if type(speculator) is not DSpineSpeculator or steps not in (7, 15):
                raise ValueError(
                    "DSpine requires its D7 or D15 transition-scoring speculator"
                )
            model_type = DSpineQwen3ForCausalLM
        else:
            if (
                type(speculator) is not DFlash2Speculator
                or "DFlash2DraftModel" not in draft_config.architectures
                or steps != 7
            ):
                raise ValueError("baseline requires the pinned D7 DFlash2 speculator")
            model_type = DFlash2Qwen3ForCausalLM

        before_load(self)
        host_embedding = (
            dspine_host_embedding(self, model_type)
            if uses_dspine
            else host_embedding_during_load(self)
        )
        with host_embedding:
            result = super().load_model(**kwargs)

        target = self.model_runner.model
        language_model = (
            target.get_language_model()
            if hasattr(target, "get_language_model")
            else target
        )
        target_head = get_target_lm_head(target, language_model)
        draft_head = speculator.model.lm_head
        if (
            target_head is None
            or target_head.weight.shape != EMBEDDING_SHAPE
            or target_head.weight.dtype != torch.bfloat16
            or not target_head.weight.is_cuda
            or target_head.weight.data_ptr() != draft_head.weight.data_ptr()
        ):
            raise ValueError("comparison requires the exact shared target BF16 LM head")

        # This optional history heuristic has a fixed seven-proposal kernel.
        prompt_lookup = steps == 7 and os.environ.get("QWEN_BENCH_PROMPT_LOOKUP") != "0"
        after_load(self, speculator_type=type(speculator), prompt_lookup=prompt_lookup)
        self._dspine_configuration = {
            "model": type(speculator.model).__name__,
            "speculator": type(speculator).__name__,
            "draft_attention": "stock_triton" if uses_dspine else "retained_dflash2",
            "steps": steps,
            "prompt_lookup": prompt_lookup and hasattr(self, "_fourteen_lookup"),
            "selector_top_k": speculator.selector_top_k,
            "target_max_model_len": config.model_config.max_model_len,
            "draft_max_model_len": draft_config.max_model_len,
            "target_layer_ids": list(
                draft_config.hf_config.dflash_config["target_layer_ids"]
            ),
            "head_shared": True,
            "head_dtype": str(target_head.weight.dtype),
            "head_shape": list(target_head.weight.shape),
            "retained": dict(self._fourteen_prepared),
            "retained_proposal_hooks": self._fourteen_results["sampled_dflash"],
        }
        return result

    def qwen_dspine_configuration(self):
        return self._dspine_configuration

    def _observe_draft_attention_launch(self, hooks):
        # The retained DFlash2 kernel is qualified for its 2048-token window.
        # DSpine's causal 8192-token window uses the pinned Triton backend.
        if self._dspine_configuration["draft_attention"] == "retained_dflash2":
            super()._observe_draft_attention_launch(hooks)

    def _capture_draft_attention_control(self):
        if self._dspine_configuration["draft_attention"] == "retained_dflash2":
            super()._capture_draft_attention_control()
