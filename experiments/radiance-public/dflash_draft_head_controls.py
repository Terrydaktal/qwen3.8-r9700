"""Startup-only controls for the isolated DFlash2 draft vocabulary head."""

from copy import copy
from types import FunctionType, MethodType

RERANK_WIDTH = {"r80": 80, "r128": 128, "r256": 256, "bf16": None}


def _validate_modes(mode, shadow_modes, observer):
    if any(
        not isinstance(name, str) or name not in RERANK_WIDTH
        for name in (mode, *shadow_modes)
    ):
        raise ValueError("draft head mode must be r80, r128, r256 or bf16")
    if len(set(shadow_modes)) != len(shadow_modes) or mode in shadow_modes:
        raise ValueError(
            "draft head shadow modes must be distinct from the served mode"
        )
    if shadow_modes and not callable(observer):
        raise ValueError("draft head shadow modes require a candidate observer")


def _head_method(processor, retained_head, rerank):
    if rerank is None:
        return MethodType(type(processor)._apply_head, processor)
    if rerank == retained_head.__globals__["RERANK"]:
        return MethodType(retained_head, processor)

    # Every arm uses the same retained candidate kernels. Only the private
    # function namespace changes, so this width cannot reach the target head
    # or another shadow running on the same hidden states.
    head = FunctionType(
        retained_head.__code__,
        dict(retained_head.__globals__, RERANK=rerank),
        retained_head.__name__,
        retained_head.__defaults__,
        retained_head.__closure__,
    )
    return MethodType(head, processor)


def _prepare_head(speculator, stock, retained, mode, shadow_modes, observer):
    _validate_modes(mode, shadow_modes, observer)
    if getattr(speculator, "_coherence_draft_head_receipt", None) is not None:
        raise ValueError("draft head benchmark control is already installed")
    graph = speculator.query_cudagraph_manager
    if graph is not None and graph._graphs_captured:
        raise ValueError("configure the draft head before capturing its graph")

    model = speculator.model
    lm_head = model.lm_head
    processor = model.candidate_logits_processor
    retained_head = retained._apply_head_int2
    if (
        retained.RERANK != RERANK_WIDTH["r80"]
        or stock._apply_head_int2 is not retained_head
        or not processor._radiance_topk_only
    ):
        raise ValueError(
            "draft head experiment requires the retained INT2/R80 baseline"
        )
    selector_width = speculator.selector_top_k
    if selector_width != model.model.candidate_selector.top_k:
        raise ValueError("draft selector width differs between model and speculator")
    active_reranks = [
        RERANK_WIDTH[name]
        for name in (mode, *shadow_modes)
        if RERANK_WIDTH[name] is not None
    ]
    if active_reranks and selector_width > min(active_reranks):
        raise ValueError("draft selector wider than its rerank pool")

    # The baseline keeps its native lazy first use. The alternate INT2 arms
    # and shadows need the packed state before binding additional methods.
    if (
        (shadow_modes or mode != "r80")
        and active_reranks
        and not hasattr(processor, "_radiance_wq")
    ):
        status = stock._quantize_head_now(processor, lm_head)
        if not hasattr(processor, "_radiance_wq"):
            raise ValueError(f"could not initialize retained draft packing: {status}")

    if mode != "r80":
        processor._apply_head = _head_method(
            processor, retained_head, RERANK_WIDTH[mode]
        )
    if shadow_modes:
        shadows = {}
        for name in shadow_modes:
            shadow = copy(processor)
            shadow._apply_head = _head_method(shadow, retained_head, RERANK_WIDTH[name])
            shadows[name] = shadow
        compute_candidates = model.compute_candidates

        def compute_with_shadows(hidden_states):
            candidates = compute_candidates(hidden_states)
            for name, shadow in shadows.items():
                candidate_ids, _ = shadow.get_top_k_tokens(
                    lm_head, hidden_states, selector_width
                )
                observer(name, candidate_ids)
            return candidates

        model.compute_candidates = compute_with_shadows

    receipt = {
        "mode": mode,
        "rerank_rows": RERANK_WIDTH[mode],
        "selector_width": selector_width,
        "shadow_modes": list(shadow_modes),
    }
    speculator._coherence_draft_head_receipt = receipt
    return receipt


def install(runner, mode, *, shadow_modes=(), observer=None):
    """Select a served head and optional diagnostic shadows before graph capture.

    Each shadow scores the primary drafter's exact hidden rows and only hands
    its candidate IDs to the diagnostic. Its shortlist never enters sampling.
    The full head uses the upstream vocabulary path on the shared BF16 weights.
    """
    import radiance_drafthead_candidate as retained
    import torch
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    import radiance_drafthead as stock

    speculator = runner.speculator
    if not isinstance(speculator, DFlash2Speculator) or speculator.draft_logits is None:
        raise ValueError("draft head experiment requires probabilistic DFlash2")
    lm_head = speculator.model.lm_head
    if lm_head.weight.dtype != torch.bfloat16 or lm_head.tp_size != 1:
        raise ValueError("draft head experiment requires the single-rank BF16 weight")
    with torch.inference_mode():
        return _prepare_head(speculator, stock, retained, mode, shadow_modes, observer)
