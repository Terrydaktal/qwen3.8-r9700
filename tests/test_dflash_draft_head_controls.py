from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import MethodType, SimpleNamespace

import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "experiments/radiance-public/dflash_draft_head_controls.py"
)
SPEC = spec_from_file_location("dflash_draft_head_controls", SOURCE)
controls = module_from_spec(SPEC)
SPEC.loader.exec_module(controls)

RERANK = 80


def retained_head(processor, head, hidden, bias):
    assert processor._radiance_topk_only
    return (RERANK, hidden)


class CandidateProcessor:
    _radiance_topk_only = True

    def _apply_head(self, head, hidden, bias):
        return ("bf16", hidden)

    def get_top_k_tokens(self, head, hidden, count):
        return (self._apply_head(head, hidden, None), count)


@pytest.fixture
def worker():
    class Model:
        def __init__(self):
            self.lm_head = object()
            self.candidate_logits_processor = CandidateProcessor()
            self.model = SimpleNamespace(candidate_selector=SimpleNamespace(top_k=16))

        def compute_candidates(self, hidden):
            return self.candidate_logits_processor.get_top_k_tokens(
                self.lm_head, hidden, 16
            )

    def pack(processor, head):
        processor._apply_head = MethodType(retained_head, processor)
        processor._radiance_wq = object()

    def apply_lazy(processor, head, hidden, bias):
        pack(processor, head)
        return processor._apply_head(head, hidden, bias)

    model = Model()
    processor = model.candidate_logits_processor
    processor._apply_head = MethodType(apply_lazy, processor)
    speculator = SimpleNamespace(
        model=model, selector_top_k=16, query_cudagraph_manager=None
    )
    stock = SimpleNamespace(_apply_head_int2=retained_head, _quantize_head_now=pack)
    retained = SimpleNamespace(_apply_head_int2=retained_head, RERANK=80)
    return speculator, stock, retained


@pytest.mark.parametrize(
    ("mode", "width"),
    [("r80", 80), ("r128", 128), ("r256", 256), ("bf16", "bf16")],
)
def test_served_head_uses_requested_route_without_global_mutation(worker, mode, width):
    speculator = worker[0]
    processor = speculator.model.candidate_logits_processor
    target_processor = CandidateProcessor()
    receipt = controls._prepare_head(*worker, mode, (), None)
    assert receipt == {
        "mode": mode,
        "rerank_rows": controls.RERANK_WIDTH[mode],
        "selector_width": 16,
        "shadow_modes": [],
    }
    assert hasattr(processor, "_radiance_wq") == (mode in {"r128", "r256"})
    hidden = object()
    assert speculator.model.compute_candidates(hidden) == ((width, hidden), 16)
    assert RERANK == 80
    assert target_processor._apply_head(None, hidden, None) == ("bf16", hidden)


def test_shadows_observe_same_hidden_rows_and_do_not_supply_served_candidates(worker):
    observations = {}
    receipt = controls._prepare_head(
        *worker, "r80", ("r128", "r256", "bf16"), observations.__setitem__
    )
    hidden = object()
    assert worker[0].model.compute_candidates(hidden) == ((80, hidden), 16)
    assert observations == {
        "r128": (128, hidden),
        "r256": (256, hidden),
        "bf16": ("bf16", hidden),
    }
    assert receipt["shadow_modes"] == ["r128", "r256", "bf16"]


def test_rejects_shadow_without_observer_or_after_capture(worker):
    with pytest.raises(ValueError, match="require a candidate observer"):
        controls._prepare_head(*worker, "r80", ("r128",), None)
    with pytest.raises(ValueError, match="must be distinct"):
        controls._prepare_head(*worker, "r80", ("r80",), lambda name, ids: None)
    speculator = worker[0]
    speculator.query_cudagraph_manager = SimpleNamespace(_graphs_captured=True)
    with pytest.raises(ValueError, match="before capturing"):
        controls._prepare_head(*worker, "r128", (), None)
