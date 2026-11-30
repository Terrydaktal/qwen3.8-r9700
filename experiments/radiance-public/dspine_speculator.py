# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpine proposal adapter for the pinned Coherence V2 DFlash runtime."""

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.qwen3_dspine import normalize_dspine_config
from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator
from vllm.v1.worker.gpu.spec_decode.eagle.utils import get_target_lm_head


class DSpineSpeculator(DFlash2Speculator):
    """Use the existing proposal walk and rejection cache for DSpine scores."""

    _speculator_name = "DSpine"

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        speculative_config = vllm_config.speculative_config
        config = speculative_config.draft_model_config.hf_config
        normalize_dspine_config(config)
        super().__init__(vllm_config, device)
        if self.selector_top_k != config.dflash_config["transition_top_k"]:
            raise ValueError(
                "DSpine requires its checkpoint transition shortlist width"
            )

    def load_draft_model(self, target_model, target_attn_layer_names):
        draft = super().load_draft_model(target_model, target_attn_layer_names)
        target_language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        target_head = get_target_lm_head(target_model, target_language_model)
        if (
            draft.lm_head is not target_head
            or draft.lm_head.weight.dtype != torch.bfloat16
        ):
            raise ValueError("DSpine requires the target's shared BF16 vocabulary head")
        return draft

    def _generate_draft(
        self,
        num_reqs,
        num_tokens_padded,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    ):
        hidden_states, final_pre_injection = self._run_model(
            num_tokens_padded,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp,
            cudagraph_runtime_mode,
        )
        num_sample = num_reqs * self.num_speculative_steps
        sample_indices = self.sample_indices[:num_sample]
        candidate_ids, _ = self.model.compute_candidates(hidden_states[sample_indices])
        candidate_ids = candidate_ids.reshape(
            num_reqs, self.num_speculative_steps, self.selector_top_k
        )
        scores = self.model.compute_transition_scores(
            candidate_ids,
            final_pre_injection[sample_indices].reshape(
                num_reqs, self.num_speculative_steps, -1
            ),
            self.input_buffers.input_ids[self._anchor_indices[:num_reqs]],
        )
        # The walk records the exact score row used for the sampled predecessor.
        # The rejection cache must receive that row, with -inf outside its shortlist.
        self._sample_path(candidate_ids, scores, num_reqs)
        if self.draft_logits is not None:
            self._cache_draft_logits(candidate_ids, num_sample)
