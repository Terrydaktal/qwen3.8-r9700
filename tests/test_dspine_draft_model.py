import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import ClassVar

import pytest


@pytest.fixture
def adapter(monkeypatch):
    torch = pytest.importorskip("torch")

    class CausalLayer(torch.nn.Module):
        def __init__(self, block_size, causal):
            super().__init__()
            self.block_size = block_size
            self.self_attn = SimpleNamespace(causal=causal)

        def forward(self, *, positions, hidden_states, residual):
            rows = hidden_states.reshape(-1, self.block_size, hidden_states.size(-1))
            return rows.cumsum(dim=1).reshape_as(hidden_states), hidden_states

    class PinnedDFlashModel(torch.nn.Module):
        hf_to_vllm_mapper: ClassVar[dict] = {}

        def __init__(self, *, vllm_config, start_layer_id, prefix):
            super().__init__()
            spec = vllm_config.speculative_config
            self.config = spec.draft_model_config.hf_config
            self.quant_config = None
            self.layers = torch.nn.ModuleList(
                CausalLayer(1 + spec.num_speculative_tokens, spec.layer_causal)
                for _ in range(self.config.num_hidden_layers)
            )
            self.norm = torch.nn.RMSNorm(self.config.hidden_size, dtype=torch.bfloat16)

    def replicated_linear(input_size, output_size, *, params_dtype, **kwargs):
        return torch.nn.Linear(input_size, output_size, bias=False, dtype=params_dtype)

    modules = {
        "transformers": {"PreTrainedConfig": SimpleNamespace},
        "vllm.config": {"VllmConfig": SimpleNamespace},
        "vllm.model_executor.layers.linear": {"ReplicatedLinear": replicated_linear},
        "vllm.model_executor.layers.vocab_parallel_embedding": {
            "ParallelLMHead": torch.nn.Linear,
        },
        "vllm.model_executor.models.qwen3_dflash": {
            "DFlashQwen3ForCausalLM": torch.nn.Module,
            "DFlashQwen3Model": PinnedDFlashModel,
        },
        "vllm.model_executor.models.utils": {
            "WeightsMapper": dict,
            "maybe_prefix": lambda prefix, name: f"{prefix}.{name}",
        },
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    source = (
        Path(__file__).resolve().parents[1]
        / "experiments/radiance-public/dspine_draft_model.py"
    )
    spec = importlib.util.spec_from_file_location("dspine_draft_model", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, torch


def draft_config():
    return SimpleNamespace(
        is_causal=True,
        hidden_size=16,
        vocab_size=32,
        num_hidden_layers=2,
        block_size=16,
        code_bridge_second_pass={
            "mode": "serial_table",
            "first_exact": 1,
            "head_topk": 16,
        },
        dflash_config={
            "draft_block_causal": True,
            "selected_prefix_terminal": False,
            "selected_prefix_feature_writes": True,
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_layers": [1, 2],
            "selected_prefix_code_bridge": {"code_size": 8, "rank": 4, "eps": 1e-6},
            "selected_prefix_last_write_refine": {
                "kind": "exact_sender",
                "head_topk": 16,
                "weight": 1.0,
            },
        },
    )


def runtime_config(torch, depth, layer_causal=True):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=draft_config()),
            num_speculative_tokens=depth,
            layer_causal=layer_causal,
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )


def test_d7_preserves_causal_prefix_and_transition_scores(adapter):
    module, torch = adapter
    full = module.DSpineQwen3Model(vllm_config=runtime_config(torch, 15))
    short = module.DSpineQwen3Model(vllm_config=runtime_config(torch, 7))
    generator = torch.Generator().manual_seed(316)
    with torch.no_grad():
        for parameter in full.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) / 8)
        short.load_state_dict(full.state_dict())
        tokens = torch.randint(32, (2, 16), generator=generator)
        positions = torch.arange(16).expand(2, -1)
        embeddings = torch.randn((2, 16, 16), generator=generator).bfloat16()
        full_rows = full(
            tokens.flatten(), positions.flatten(), embeddings.flatten(0, 1)
        )
        short_rows = short(
            tokens[:, :8].flatten(),
            positions[:, :8].flatten(),
            embeddings[:, :8].flatten(0, 1),
        )
        for actual, reference in zip(short_rows, full_rows, strict=True):
            torch.testing.assert_close(
                actual.reshape(2, 8, -1),
                reference.reshape(2, 16, -1)[:, :8],
                rtol=0,
                atol=0,
            )

        candidate_ids = torch.rand((2, 15, 32), generator=generator).argsort(dim=-1)[
            ..., :16
        ]
        head = SimpleNamespace(
            weight=torch.randn((32, 16), generator=generator).bfloat16()
        )
        norm = SimpleNamespace(weight=full.norm.weight, variance_epsilon=1e-6)
        full_scores = module._score_transitions(
            full.injection,
            norm,
            head,
            full.transfer_codebook,
            candidate_ids,
            full_rows[1].reshape(2, 16, -1)[:, 1:],
            tokens[:, 0],
            1,
        )
        short_scores = module._score_transitions(
            short.injection,
            norm,
            head,
            short.transfer_codebook,
            candidate_ids[:, :7],
            short_rows[1].reshape(2, 8, -1)[:, 1:],
            tokens[:, 0],
            1,
        )
        torch.testing.assert_close(short_scores, full_scores[:, :7], rtol=0, atol=0)


def test_adapter_rejects_incompatible_block_and_attention(adapter):
    module, torch = adapter
    with pytest.raises(ValueError, match="trained causal block"):
        module.DSpineQwen3Model(vllm_config=runtime_config(torch, 16))
    with pytest.raises(ValueError, match="causal attention"):
        module.DSpineQwen3Model(
            vllm_config=runtime_config(torch, 7, layer_causal=False)
        )
    short = module.DSpineQwen3Model(vllm_config=runtime_config(torch, 7))
    with pytest.raises(ValueError, match="complete anchor-plus-mask"):
        short(torch.ones(7, dtype=torch.long), torch.arange(7), torch.zeros(7, 16))
    config = draft_config()
    normalized = module.normalize_dspine_config(config)
    assert normalized["selector_top_k"] == normalized["transition_top_k"] == 16
    assert normalized is module.normalize_dspine_config(config)
    config.is_causal = False
    with pytest.raises(ValueError, match="causal writes"):
        module.normalize_dspine_config(config)
