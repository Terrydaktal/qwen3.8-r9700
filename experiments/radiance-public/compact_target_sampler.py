"""Single-request D7 verification over the exact Global-512 target shortlist.

The qualification driver compares emitted IDs, accepted prefix lengths, and
boundary ties against pinned vLLM. Unsupported sampling settings use vLLM.
"""

import torch
import triton
import triton.language as tl
from vllm.triton_utils import tldevice
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, tl_rand32


@triton.jit
def _verify(
    ids,
    scores,
    q_ids,
    q_logits,
    q_stride,
    q_slots,
    draft,
    pos,
    temp_ptr,
    seed_ptr,
    slot,
    result,
    count,
    K: tl.constexpr,
    Q: tl.constexpr,
    D: tl.constexpr,
    FP64: tl.constexpr,
):
    cols = tl.arange(0, K)
    qcols = tl.arange(0, Q)
    state = tl.load(slot)
    t = tl.load(temp_ptr + state)
    seed = tl.load(seed_ptr + state)
    active = True
    for i in range(D + 1):
        if active:
            token_ids = tl.load(ids + i * K + cols)
            logits = tl.load(scores + i * K + cols)
            position = tl.load(pos + i)
            proposed = tl.load(draft + i + 1, mask=i < D, other=-1)
            accepted = False
            if t == 0.0:
                best = tl.max(logits, 0)
                sampled = tl.min(tl.where(logits == best, token_ids, 2147483647), 0)
                accepted = (i < D) & (proposed == sampled)
            else:
                residual = logits
                if i < D and proposed >= 0:
                    qi = tl.load(q_ids + (state * D + i) * Q + qcols)
                    # A point-mass lookup may leave repeated ids in its reset list.
                    sorted_qi = tl.sort(qi)
                    dup = (qcols > 0) & (
                        sorted_qi == tl.gather(sorted_qi, tl.maximum(qcols - 1, 0), 0)
                    )
                    row = q_logits + state.to(tl.int64) * q_slots + i * q_stride
                    qv = tl.load(row + sorted_qi) / t
                    qv = tl.where(dup, -float("inf"), qv)
                    qm = tl.max(qv, 0)
                    qlse = qm + tl.log(tl.sum(tl.exp(qv - qm), 0))
                    pm = tl.max(logits, 0)
                    plse = pm + tl.log(tl.sum(tl.exp(logits - pm), 0))
                    lp = (
                        tl.max(
                            tl.where(token_ids == proposed, logits, -float("inf")), 0
                        )
                        - plse
                    )
                    lq = tl.load(row + proposed) / t - qlse
                    accepted = (
                        lp > tl.log(tl_rand32(seed, position, includes_zero=False)) + lq
                    )
                    target_lp = logits - plse
                    ratio = tl.exp(tl.load(row + token_ids) / t - qlse - target_lp)
                    residual = tl.where(
                        ratio < 1.0, target_lp + tldevice.log1p(-ratio), -float("inf")
                    )
                if accepted:
                    sampled = proposed.to(tl.int32)
                else:
                    _, best = gumbel_noised_argmax(
                        residual,
                        token_ids,
                        cols < K,
                        seed,
                        position,
                        t,
                        USE_FP64=FP64,
                        APPLY_TEMPERATURE=False,
                    )
                    sampled = tl.sum(tl.where(cols == best, token_ids, 0), 0)
            tl.store(result + i, sampled)
            if not accepted:
                tl.store(count, i + 1)
                active = False


def compact_verify(
    ids,
    scores,
    q_ids,
    draft_logits,
    draft,
    pos,
    slot,
    temperatures,
    seeds,
    *,
    top_k,
    top_p,
    temperature,
    fp64=False,
):
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p

    # Ascending vocab order also preserves dense argmax tie-breaking.
    ids, order = ids.sort(dim=1)
    ids = ids.int().contiguous()
    raw = scores.gather(1, order).to(torch.float32)
    rows, width = raw.shape
    if temperature > 0:
        raw /= temperature
        filtered = apply_top_k_top_p(raw.clone(), top_k, top_p, max_top_k=40)
        if top_p is not None:
            # Native topk may order BF16 cutoff ties differently in dense and
            # compact shapes. Fall back whenever either choice can change support.
            kept = filtered.isfinite()
            if (
                (
                    raw.masked_fill(~kept, float("inf")).amin(1)
                    <= raw.masked_fill(kept, -float("inf")).amax(1)
                )
                .any()
                .item()
            ):
                return None
    else:
        filtered = raw
    result = ids.new_empty((1, rows), dtype=torch.int64)
    count = ids.new_empty((1,), dtype=torch.int32)
    _verify[(1,)](
        ids,
        filtered.contiguous(),
        q_ids,
        draft_logits,
        draft_logits.stride(1),
        draft_logits.stride(0),
        draft,
        pos,
        temperatures,
        seeds,
        slot,
        result,
        count,
        width,
        q_ids.shape[-1],
        rows - 1,
        fp64,
        num_warps=4,
    )
    return result, count


def compact_head_variant(module):
    """Run the same coarse selection/rerank, returning candidate IDs and BF16 logits."""
    import inspect

    if module.GLOBAL_TOPK != 512:
        raise ValueError("compact verification requires Global-512")
    import ast
    from pathlib import Path

    baseline = module._apply_head_global
    # The installed live-row hook is dynamically compiled. At exactly eight
    # live rows it performs precisely the original eight-row selection. Read
    # the pinned module definition, never the synthetic callable's line table.
    full = Path(inspect.getfile(module)).read_text()
    nodes = [node for node in ast.parse(full).body
             if isinstance(node, ast.FunctionDef) and node.name == "_apply_head_global"]
    if len(nodes) != 1:
        raise ValueError("missing unique Global-512 implementation")
    source = ast.get_source_segment(full, nodes[0])
    start = '    logits.fill_(-float("inf"))'
    stop = "    return logits[:rows]"
    if source.count(start) != 1 or source.count(stop) != 1:
        raise ValueError("unsupported Global-512 implementation")
    lo = source.index(start)
    hi = source.index(stop, lo) + len(stop)
    source = (
        source[:lo]
        + "    return ids[:rows], rescored[:rows].to(torch.bfloat16)"
        + source[hi:]
    )
    namespace = {}
    exec(
        compile(source, inspect.getfile(baseline), "exec"),
        baseline.__globals__,
        namespace,
    )
    return namespace[baseline.__name__]


def install(runner, *, sampled=False):
    """Select only fixed-width TP1 Global-512 batches without extra processors."""
    import radiance_verifyhead as vh
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    original = runner.sample
    head = compact_head_variant(vh)
    counts = dict(compact=0, dense=0, cutoff_ties=0)

    def sample(hidden, batch, grammar):
        def dense():
            counts["dense"] += 1
            return original(hidden, batch, grammar)

        if (
            not vh.ENABLED
            or not vh._state["armed"]
            or grammar is not None
            or batch.num_reqs != 1
            or batch.num_tokens != 8
            or batch.num_draft_tokens != 7
            or batch.has_prefill
            or batch.has_structured_output_reqs
            or not vh._batch_is_safe(runner, batch, grammar)
        ):
            return dense()
        sampler, rejection = runner.sampler, runner.rejection_sampler
        if (
            sampler.compute_nans
            or sampler.return_sampling_mask
            or rejection is None
            or rejection.synthetic_conditional_rates is not None
            or rejection.use_block_verification
        ):
            return dense()
        idx = batch.idx_mapping_np[:1]
        ss = sampler.sampling_states
        t = float(ss.temperature.np[idx[0]])
        if t and (not sampled or t != 1.0 or int(ss.top_k.np[idx[0]]) != 40):
            return dense()
        lp, lm_head = vh._find_target_lp(runner.model)
        if (
            lp is not vh._state["lp"]
            or getattr(lp, "scale", None) != 1.0
            or getattr(lp, "soft_cap", None) is not None
            or getattr(lp, "logits_as_input", True)
            or lp.org_vocab_size != lp._radiance_n
            or runner.speculator.draft_logits is None
            or not hasattr(runner.speculator, "_cached_candidate_ids")
        ):
            return dense()
        small = head(lp, lm_head, hidden[batch.logits_indices])
        if not isinstance(small, tuple):
            return dense()
        k, p = ss.get_top_k_top_p(batch.expanded_idx_mapping, idx)
        values = compact_verify(
            *small,
            runner.speculator._cached_candidate_ids,
            runner.speculator.draft_logits,
            batch.input_ids[batch.logits_indices],
            batch.positions[batch.logits_indices],
            batch.idx_mapping,
            ss.temperature.gpu,
            ss.seeds.gpu,
            top_k=k,
            top_p=p,
            temperature=t,
            fp64=sampler.use_fp64_gumbel,
        )
        if values is None:
            counts["cutoff_ties"] += 1
            # Preserve the original dense top-p support using these already
            # rescored values, including the implementation's cutoff tie order.
            ids, scores = small
            logits = scores.new_full((ids.shape[0], lp._radiance_n), -float("inf"))
            logits.scatter_(1, ids.long(), scores)
            out = rejection(logits, batch, runner.speculator.draft_logits)
            return out, out.num_sampled, out.num_rejected
        tokens, n = values
        n, rejected = get_num_sampled_and_rejected(
            n,
            batch.seq_lens,
            batch.cu_num_logits,
            batch.idx_mapping,
            sampler.req_states.prefill_len.gpu,
        )
        out = SamplerOutput(
            sampled_token_ids=tokens,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=n,
            num_rejected=rejected,
        )
        counts["compact"] += 1
        return out, n, rejected

    runner.sample = sample
    return counts
