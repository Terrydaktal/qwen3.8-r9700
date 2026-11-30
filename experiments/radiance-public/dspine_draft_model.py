# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tencent DSpine inference adapted for Coherence's pinned vLLM DFlash worker.

The bridge and transition scorer are based on vLLM commit
8070069e849111f3238bb70f88b28d66838f252b. The port preserves the original
BF16 and FP32 arithmetic boundaries and uses the pinned draft model APIs.
"""

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PreTrainedConfig
from vllm.config import VllmConfig
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.qwen3_dflash import (
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix

_BRIDGE_METADATA = (
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
    "selected_prefix_bridge.out.weight",
)


def normalize_dspine_config(config: PreTrainedConfig) -> dict:
    """Normalize the released Tencent checkpoint for the pinned DFlash runner."""
    draft = config.dflash_config
    bridge = draft.get("selected_prefix_code_bridge")
    if bridge is None:
        raise ValueError("DSpine requires a published selected-prefix bridge config")
    expected = {
        "draft_block_causal": True,
        "selected_prefix_terminal": False,
        "selected_prefix_feature_writes": True,
        "selected_prefix_feature_write_mode": "independent",
        "selected_prefix_feature_layers": list(range(1, config.num_hidden_layers + 1)),
    }
    if (
        getattr(config, "is_causal", None) is not True
        or any(draft.get(key) != value for key, value in expected.items())
        or draft.get("selected_prefix_feature_next_token_rows", False)
        or draft.get("selected_prefix_feature_reliability") is not None
    ):
        raise ValueError("DSpine requires independent causal writes at every layer.")
    second = getattr(config, "code_bridge_second_pass", {})
    refine = draft.get("selected_prefix_last_write_refine", {})
    if (
        second.get("mode") != "serial_table"
        or second.get("first_exact") != config.num_hidden_layers - 1
        or refine.get("kind") != "exact_sender"
        or second.get("head_topk") != refine.get("head_topk")
        or second.get("head_topk") != 16
        or refine.get("weight") != 1.0
    ):
        raise ValueError(
            "DSpine requires matching serial last-write refinement settings."
        )
    draft.update(
        block_size=config.block_size,
        transfer_dim=bridge["code_size"],
        message_dim=bridge["rank"],
        transition_top_k=second["head_topk"],
        selector_top_k=second["head_topk"],
        transfer_space_eps=bridge["eps"],
        causal=True,
        sample_from_anchor=False,
    )
    return draft


class AdjacentCausalInjection(nn.Module):
    """BF16 adjacent injection and FP32 last-write refinement."""

    def __init__(
        self,
        *,
        hidden_size: int,
        transfer_dim: int,
        message_dim: int,
        num_layers: int,
        block_size: int,
        params_dtype: torch.dtype,
        eps: float,
        prefix: str,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.transfer_dim = transfer_dim
        self.num_layers = num_layers
        self.block_size = block_size
        self.eps = eps

        def linear(input_size, output_size, name):
            return ReplicatedLinear(
                input_size,
                output_size,
                bias=False,
                params_dtype=params_dtype,
                prefix=maybe_prefix(prefix, name),
                return_bias=False,
            )

        self.readouts = nn.ModuleList(
            linear(hidden_size, transfer_dim, f"readouts.{layer_idx}")
            for layer_idx in range(num_layers)
        )
        self.writes = nn.ModuleList(
            linear(message_dim, hidden_size, f"writes.{layer_idx}")
            for layer_idx in range(num_layers)
        )
        self.message = linear(transfer_dim, message_dim, "message")
        self.receiver_gate = linear(transfer_dim, message_dim, "receiver_gate")
        self.predecessor_gate = linear(transfer_dim, message_dim, "predecessor_gate")
        self.gate_bias = nn.Parameter(
            torch.empty(message_dim, dtype=params_dtype), requires_grad=False
        )

    @staticmethod
    def rms(states: torch.Tensor) -> torch.Tensor:
        return (
            states.float()
            .square()
            .mean(-1, keepdim=True)
            .clamp_min(torch.finfo(torch.float32).tiny)
            .sqrt()
        )

    def project(self, layer_idx: int, hidden_states: torch.Tensor) -> torch.Tensor:
        normalized = hidden_states.float() / (self.rms(hidden_states) + self.eps)
        projected = self.readouts[layer_idx](normalized.to(hidden_states.dtype)).float()
        features = (
            math.sqrt(self.transfer_dim)
            * projected
            / (projected.norm(dim=-1, keepdim=True) + self.eps)
        )
        return features.to(hidden_states.dtype)

    def token_features(
        self, codebook: torch.Tensor, token_ids: torch.Tensor
    ) -> torch.Tensor:
        return (codebook[token_ids.long()].float() * math.sqrt(self.transfer_dim)).to(
            codebook.dtype
        )

    def write(
        self,
        layer_idx,
        receiver_states,
        receiver_features,
        predecessor_features,
        *,
        refine: bool = False,
    ):
        def linear(layer, features):
            if refine:
                return F.linear(features, layer.weight.float())
            return layer(features).float()

        gate = torch.sigmoid(
            self.receiver_gate(receiver_features).float()
            + linear(self.predecessor_gate, predecessor_features)
            + self.gate_bias.float()
        )
        message = linear(self.message, predecessor_features)
        gated_message = gate * message
        if not refine:
            gated_message = gated_message.to(receiver_states.dtype)
        update = linear(self.writes[layer_idx], gated_message)
        result = receiver_states.float() + self.rms(receiver_states) * update
        return result if refine else result.to(receiver_states.dtype)

    def forward(
        self,
        layer_idx: int,
        pre_injection_states: torch.Tensor,
        *,
        anchor_features: torch.Tensor,
    ) -> torch.Tensor:
        blocks = pre_injection_states.reshape(-1, self.block_size, self.hidden_size)
        features = self.project(layer_idx, blocks)
        predecessor = torch.cat((anchor_features[:, None, :], features[:, 1:-1]), dim=1)
        successors = self.write(layer_idx, blocks[:, 1:], features[:, 1:], predecessor)
        return torch.cat((blocks[:, :1], successors), dim=1).reshape_as(
            pre_injection_states
        )


def _score_transitions(
    injection: AdjacentCausalInjection,
    norm: nn.Module,
    lm_head: ParallelLMHead,
    transfer_codebook: torch.Tensor,
    candidate_ids: torch.Tensor,
    final_pre_injection: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    final_layer_idx: int,
) -> torch.Tensor:
    top_k = candidate_ids.shape[-1]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    receiver_features = injection.project(final_layer_idx, final_pre_injection)
    receiver_states = final_pre_injection[:, :, None, :]
    successor_weights = lm_head.weight[candidate_ids.long()].float()
    exact_features = transfer_codebook[predecessor_ids].float() * math.sqrt(
        injection.transfer_dim
    )
    refined = injection.write(
        final_layer_idx,
        receiver_states,
        receiver_features[:, :, None, :],
        exact_features,
        refine=True,
    )
    normalized = (
        refined
        / (refined.square().mean(-1, keepdim=True) + norm.variance_epsilon).sqrt()
        * norm.weight.float()
    )
    return torch.einsum("bnkh,bnjh->bnkj", normalized, successor_weights)


class DSpineQwen3Model(DFlashQwen3Model):
    hf_to_vllm_mapper = DFlashQwen3Model.hf_to_vllm_mapper | WeightsMapper(
        orig_to_new_substr={"transfer_embeddings": "transfer_codebook"},
    )

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        start_layer_id: int = 0,
        prefix: str = "",
    ) -> None:
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        draft_config = normalize_dspine_config(
            speculative_config.draft_model_config.hf_config
        )
        block_size = 1 + speculative_config.num_speculative_tokens
        # The causal attention and predecessor injection cannot see the dropped
        # suffix. The checkpoint weights contain no block-width dimensions.
        if not 2 <= block_size <= int(draft_config["block_size"]):
            raise ValueError("DSpine runtime block exceeds the trained causal block")
        super().__init__(
            vllm_config=vllm_config,
            start_layer_id=start_layer_id,
            prefix=prefix,
        )
        if not all(layer.self_attn.causal for layer in self.layers):
            raise ValueError("DSpine requires causal attention in every draft layer")
        if self.quant_config is not None:
            raise ValueError(
                "DSpine reference adapter requires unquantized draft weights"
            )
        transfer_dim = int(draft_config["transfer_dim"])
        if transfer_dim > self.config.hidden_size:
            raise ValueError("DSpine transfer_dim cannot exceed hidden_size.")
        self.transition_top_k = int(draft_config["transition_top_k"])
        self.injection = AdjacentCausalInjection(
            hidden_size=self.config.hidden_size,
            transfer_dim=transfer_dim,
            message_dim=int(draft_config["message_dim"]),
            num_layers=len(self.layers),
            block_size=block_size,
            params_dtype=vllm_config.model_config.dtype,
            eps=float(draft_config.get("transfer_space_eps", 1e-6)),
            prefix=maybe_prefix(prefix, "injection"),
        )
        self.transfer_codebook = nn.Parameter(
            torch.empty(
                self.config.vocab_size,
                transfer_dim,
                dtype=vllm_config.model_config.dtype,
            ),
            requires_grad=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if input_embeds is None:
            input_embeds = self.embed_input_ids(input_ids)
        if (
            input_ids.ndim != 1
            or input_ids.numel() % self.injection.block_size != 0
            or input_embeds.shape != (input_ids.numel(), self.config.hidden_size)
        ):
            raise ValueError("DSpine expects complete anchor-plus-mask query blocks")
        hidden_states = input_embeds
        residual = None
        anchor_features = self.injection.token_features(
            self.transfer_codebook, input_ids[:: self.injection.block_size]
        )
        final_pre_injection = hidden_states
        for layer_idx, layer in enumerate(self.layers):
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
            )
            pre_injection = (
                hidden_states if residual is None else hidden_states + residual
            )
            if layer_idx == len(self.layers) - 1:
                final_pre_injection = pre_injection
            hidden_states = self.injection(
                layer_idx, pre_injection, anchor_features=anchor_features
            )
            residual = None
        hidden_states = self.norm(hidden_states)
        return hidden_states, final_pre_injection

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = list(weights)
        if not any(name.startswith("selected_prefix_bridge.") for name, _ in weights):
            return super().load_weights(weights)
        self._validate_bridge_metadata(dict(weights))
        mapped = list(self._map_bridge_weights(weights))
        loaded = super().load_weights(mapped)
        required = {"transfer_codebook"} | {
            f"injection.{name}" for name, _ in self.injection.named_parameters()
        }
        if missing := required - loaded:
            raise ValueError(f"Missing DSpine bridge weights: {sorted(missing)}")
        return loaded

    def _validate_bridge_metadata(self, weights: dict[str, torch.Tensor]) -> None:
        if missing := set(_BRIDGE_METADATA[2:]) - weights.keys():
            raise ValueError(f"Missing DSpine bridge metadata: {sorted(missing)}")
        for name in _BRIDGE_METADATA[:-1]:
            if name in weights:
                weight = weights[name]
                if weight.numel() != 1 or weight.item() != 1:
                    raise ValueError(f"Unsupported DSpine checkpoint version: {name}")
        terminal = weights["selected_prefix_bridge.out.weight"]
        if (
            tuple(terminal.shape)
            != (self.injection.transfer_dim, self.injection.message.output_size)
            or terminal.count_nonzero().item()
        ):
            raise ValueError("DSpine requires a zero terminal projection")

    def _map_bridge_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        aliases = {
            "codebook": "transfer_codebook",
            "read_weight": f"injection.readouts.{self.injection.num_layers - 1}.weight",
            "gate.weight": "injection.receiver_gate.weight",
            "gate.bias": "injection.gate_bias",
            "predecessor_gate.weight": "injection.predecessor_gate.weight",
            "prev.weight": "injection.message.weight",
        }
        for name, weight in weights:
            if name in _BRIDGE_METADATA:
                continue
            key = name.removeprefix("selected_prefix_bridge.")
            if key in ("early_read_weights", "feature_write_weights"):
                read = key == "early_read_weights"
                count = self.injection.num_layers - int(read)
                if weight.ndim != 3 or weight.shape[0] != count:
                    raise ValueError(f"Invalid DSpine layer stack: {name}")
                for index, tensor in enumerate(weight):
                    module = "readouts" if read else "writes"
                    yield f"injection.{module}.{index}.weight", tensor
            else:
                yield aliases.get(key, name), weight


class DSpineQwen3ForCausalLM(DFlashQwen3ForCausalLM):
    model_cls = DSpineQwen3Model
    has_own_lm_head = False
    has_own_embed_tokens = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        if vllm_config.parallel_config.tensor_parallel_size != 1:
            raise ValueError(
                "DSpine reference adapter requires tensor parallel size one"
            )
        if vllm_config.model_config.dtype != torch.bfloat16:
            raise ValueError("DSpine reference adapter requires BF16 model activations")
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        target_vocab_size = vllm_config.model_config.get_vocab_size()
        if self.config.draft_vocab_size != target_vocab_size:
            raise ValueError("DSpine requires the full target vocabulary.")

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model(input_ids, positions, inputs_embeds)

    def compute_candidates(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.logits_processor.get_top_k_tokens(
            self.lm_head, hidden_states, self.model.transition_top_k
        )

    def compute_transition_scores(
        self,
        candidate_ids: torch.Tensor,
        final_pre_injection: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        steps = self.model.injection.block_size - 1
        if (
            candidate_ids.ndim != 3
            or candidate_ids.shape[1:] != (steps, self.model.transition_top_k)
            or final_pre_injection.shape
            != (*candidate_ids.shape[:2], self.config.hidden_size)
            or anchor_token_ids.shape != (candidate_ids.shape[0],)
        ):
            raise ValueError(
                "DSpine transition inputs do not match the runtime draft shape"
            )
        if self.lm_head.weight.dtype != torch.bfloat16:
            raise ValueError("DSpine transition refinement requires the BF16 LM head")
        return _score_transitions(
            self.model.injection,
            self.model.norm,
            self.lm_head,
            self.model.transfer_codebook,
            candidate_ids,
            final_pre_injection,
            anchor_token_ids,
            len(self.model.layers) - 1,
        )


EntryClass = DSpineQwen3ForCausalLM
