"""Opt-in single-sequence prefill and indexed-decode data-movement experiments."""

import ctypes
import hashlib
import inspect
import json
from pathlib import Path
from types import MethodType

import torch


def load_tiled_norm(build):
    from stock_fp8_epilogue import StockFP8Epilogue

    build = Path(build)
    binary = build / "prefill_tiled_norm.so"
    manifest = json.loads((build / "prefill-build.json").read_text())
    if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest[binary.name]:
        raise ValueError("tiled norm binary changed")
    library = ctypes.CDLL(str(binary))
    launch = library.qwen_prefill_tiled_norm
    launch.argtypes = [ctypes.c_void_p] * 6 + [
        ctypes.c_int,
        ctypes.c_long,
        ctypes.c_long,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    launch.restype = ctypes.c_int

    def tiled_norm(x, residual, weight, epsilon):
        StockFP8Epilogue.admit(x, 5120, max_rows=2048)
        m = x.shape[0]
        if (
            not 64 < m <= 2048
            or weight.shape != (5120,)
            or not weight.is_contiguous()
            or weight.dtype != x.dtype
            or weight.device != x.device
        ):
            raise ValueError("unsupported tiled prefill weight/shape")
        if residual is not None:
            StockFP8Epilogue.admit(residual, 5120, max_rows=2048)
            if residual.shape != x.shape or residual.device != x.device:
                raise ValueError("unsupported tiled prefill residual")
        tiled = torch.empty(
            ((m + 15) // 16) * 16 * 5120, device=x.device, dtype=torch.uint8
        )
        scale = torch.empty((m, 1), device=x.device, dtype=torch.float32)
        carry = (
            torch.empty_like(x, memory_format=torch.contiguous_format)
            if residual is not None
            else None
        )
        code = launch(
            x.data_ptr(),
            residual.data_ptr() if residual is not None else None,
            weight.data_ptr(),
            tiled.data_ptr(),
            scale.data_ptr(),
            carry.data_ptr() if carry is not None else None,
            m,
            x.stride(0),
            residual.stride(0) if residual is not None else 0,
            epsilon,
            torch.cuda.current_stream().cuda_stream,
        )
        if code:
            raise RuntimeError(f"tiled prefill norm failed: {code}")
        return tiled, scale, carry

    return tiled_norm


def indexed_scan_into(bank, slot, resumed, mixed, a, b, alog, bias, output):
    from prefill_indexed_kernel import indexed_scan
    from prepared_prefill_scan import prepare_inputs

    rows = mixed.shape[0]
    if (
        not 128 <= rows <= 4096
        or bank.dtype != torch.float32
        or bank.shape[1:] != (48, 128, 128)
        or bank.stride()[1:] != (16384, 128, 1)
        or bank.stride(0) < 48 * 128 * 128
    ):
        raise ValueError("unsupported indexed prefill bank")
    if (
        slot.shape != (1,)
        or slot.dtype not in (torch.int32, torch.int64)
        or resumed.shape != (1,)
        or resumed.dtype != torch.bool
    ):
        raise ValueError("unsupported indexed prefill metadata")
    for arg, shape, dtype in (
        (mixed, (rows, 10240), torch.bfloat16),
        (a, (rows, 48), torch.bfloat16),
        (b, (rows, 48), torch.bfloat16),
        (alog, (48,), torch.float32),
        (bias, (48,), torch.bfloat16),
        (output, (rows, 48, 128), torch.bfloat16),
    ):
        if arg.shape != shape or arg.dtype != dtype or arg.stride(-1) != 1:
            raise ValueError("unsupported indexed prefill activation layout")
    if (
        not output.is_contiguous()
        or bank.device.type != "cuda"
        or any(
            arg.device != bank.device
            for arg in (slot, resumed, mixed, a, b, alog, bias, output)
        )
    ):
        raise ValueError(
            "indexed prefill requires a contiguous output on the same device"
        )
    qk = torch.empty((rows, 32, 128), dtype=torch.float32, device=mixed.device)
    gates = torch.empty((rows, 48, 2), dtype=torch.float32, device=mixed.device)
    prepare_inputs[(rows, 48)](
        mixed,
        a,
        b,
        alog,
        bias,
        qk,
        gates,
        128**-0.5,
        mixed.stride(0),
        a.stride(0),
        b.stride(0),
        rows,
        False,
        num_warps=1,
        enable_fp_fusion=True,
        allow_flush_denorm=False,
    )
    indexed_scan[(32, 48)](
        bank,
        mixed,
        qk,
        gates,
        output,
        slot,
        resumed,
        bank.stride(0),
        bank.shape[0],
        rows,
        mixed.stride(0),
        4,
        2,
        False,
        num_warps=1,
        num_stages=3,
        enable_fp_fusion=True,
        allow_flush_denorm=False,
        debug=True,
    )


def install_bank(worker, *, conv_initializer=None):
    from gdn_prefill_direct import _replace_function
    from stock_gdn_prefill_adapter import StockPrefillAdapter

    import radiance_gdn
    from qwen_r9700_lab.conformance_instrumentation import HookSet

    performance = worker._qwen_performance_repairs
    adapter = worker._qwen_persistent_repairs.prefill
    previous = radiance_gdn.forward_core_fused
    if (
        type(adapter) is not StockPrefillAdapter
        or getattr(previous, "__self__", None) is not adapter
        or not performance.manifest["prefill_alignment"]["prepared_scan"]
    ):
        raise ValueError("indexed bank requires the qualified prefill adapter")
    counts = {"indexed_state": 0}
    conv_replacements = ()
    if conv_initializer is not None:
        from prefill_conv_slot import CONV_REPLACEMENT

        conv_replacements = (CONV_REPLACEMENT,)
    updated = _replace_function(
        StockPrefillAdapter.__call__,
        (
            (
                "        return self.original(layer, mixed_qkv, b, a, core_attn_out)",
                "        return previous(layer, mixed_qkv, b, a, core_attn_out)",
            ),
            (
                "    old_conv = ",
                """    if not 128 <= count <= 1024 or not core_attn_out[:count].is_contiguous():
        return previous(layer, mixed_qkv, b, a, core_attn_out)
    old_conv = """,
            ),
            (
                """    selected = ssm_state.index_select(0, md.prefill_state_indices.long())
    initial = t.where(
        md.prefill_has_initial_state[:, None, None, None], selected, t.zeros_like(selected)
    )[0].contiguous()
""",
                "",
            ),
            (
                """    result = self.scan.run(initial, packed, a[:count], b[:count], layer.A_log, layer.dt_bias)
    core_attn_out[:count].view(count, 48, 128).copy_(result.outputs)
    ssm_state.index_copy_(0, md.prefill_state_indices.long(), result.final_state.unsqueeze(0))""",
                """    counts["indexed_state"] += 1
    indexed_scan_into(ssm_state, md.prefill_state_indices, md.prefill_has_initial_state, packed,
                      a[:count], b[:count], layer.A_log, layer.dt_bias, core_attn_out[:count].view(count, 48, 128))""",
            ),
            *conv_replacements,
        ),
        previous=previous,
        counts=counts,
        indexed_scan_into=indexed_scan_into,
        conv_initializer=conv_initializer,
    )
    hooks = HookSet()
    hooks.replace(radiance_gdn, "forward_core_fused", MethodType(updated, adapter))
    performance._indexed_bank_hooks = hooks
    return counts


def hoisted_recurrent(adapter, stable_parameters):
    """Round each immutable FP32 gate parameter once, prior to graph capture."""
    from gdn_prefill_direct import _replace_function

    # Keep strong references to both sides. Unrecognised arguments retain the
    # normal conversion, including transient tensors whose addresses get reused.
    cached = {id(bias): (bias, bias.to(torch.bfloat16)) for bias in stable_parameters}

    def narrow(bias):
        known = cached.get(id(bias))
        return (
            known[1]
            if known is not None and known[0] is bias
            else bias.to(torch.bfloat16)
        )

    return _replace_function(
        type(adapter).__call__,
        (("bias = dt_bias.to(t.bfloat16)", "bias = narrow(dt_bias)"),),
        narrow=narrow,
    )


def install_bias(worker):
    import radiance_gdn
    from qwen_r9700_lab.conformance_instrumentation import HookSet

    captures = inspect.getclosurevars(radiance_gdn.recurrent_update).nonlocals
    adapter = captures.get("recur")
    modules = [
        m
        for m in worker.model_runner.model.modules()
        if type(m).__name__ == "QwenGatedDeltaNetAttention"
    ]
    if adapter is None or len(modules) != 48:
        raise ValueError("bias hoist needs the pinned packed GDN recurrence")
    widened = [radiance_gdn._gate_params(m)[1] for m in modules]
    hooks = HookSet()
    hooks.replace(type(adapter), "__call__", hoisted_recurrent(adapter, widened))
    worker._qwen_performance_repairs._decode_bias_hooks = hooks
    return {"cached_layer_biases": len(widened)}


def install_input_norm(worker, build):
    """Use a distinct three-dimensional byte tensor on the admitted producer/consumer edge."""
    import functools

    import radiance_mxfp4 as gemm
    from qwen_r9700_lab.conformance_instrumentation import HookSet

    perf = worker._qwen_performance_repairs
    if not perf.fp8_stream or not perf.manifest["prefill_alignment"].get("input_tiles"):
        raise ValueError(
            "direct input tiles need the qualified FP8 stream and tiled consumer"
        )
    cores = [
        m
        for m in worker.model_runner.model.modules()
        if type(m).__name__ == "Qwen3_5Model"
    ]
    if len(cores) != 1 or len(cores[0].layers) != 64:
        raise ValueError("unexpected decoder inventory")
    norm = load_tiled_norm(build)
    calls = {"norm": 0, "projection": 0}
    hooks = HookSet()

    @torch.library.custom_op(
        "coherence_prefill::norm_tiles",
        mutates_args=(),
        schema="(Tensor x, Tensor? residual, Tensor weight, float eps) -> (Tensor, Tensor, Tensor?)",
    )
    def produce(
        x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, eps: float
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        data, scale, carry = norm(x, residual, weight, eps)
        calls["norm"] += 1
        return data.reshape(x.shape[0], 320, 16), scale, carry

    @produce.register_fake
    def fake(x, residual, weight, eps):
        return (
            x.new_empty((x.shape[0], 320, 16), dtype=torch.uint8),
            x.new_empty((x.shape[0], 1), dtype=torch.float32),
            torch.empty_like(x, memory_format=torch.contiguous_format)
            if residual is not None
            else None,
        )

    op = gemm.mxfp4_linear_pq
    previous = op._backend_fns.get("cuda", op._init_fn)
    hooks.replace(op, "_backend_fns", dict(op._backend_fns))

    @op.register_kernel("cuda")
    def project(q, scale, weight, weight_scale, ref):
        if q.ndim != 3 or q.shape[1:] != (320, 16) or q.dtype != torch.uint8:
            return previous(q, scale, weight, weight_scale, ref)
        m, n = q.shape[0], weight.shape[0]
        if (
            m % 16
            or not 64 < m <= 2048
            or n not in (14336, 16480, 34816)
            or weight.shape != (n, 2560)
            or weight_scale.shape != (160, n)
            or ref.shape != (n,)
            or scale.numel() != m
            or scale.dtype != torch.float32
            or any(
                t.device != q.device or not t.is_contiguous()
                for t in (q, scale, weight, weight_scale, ref)
            )
            or any(t.dtype != torch.uint8 for t in (weight, weight_scale, ref))
        ):
            raise ValueError("invalid input for the direct tiled projection")
        out = torch.empty((m, n), device=q.device, dtype=torch.bfloat16)
        gemm._ext.launch_at(
            q.data_ptr(),
            weight.data_ptr(),
            weight_scale.data_ptr(),
            ref.data_ptr(),
            scale.data_ptr(),
            out.data_ptr(),
            m,
            n,
            5120,
            torch.cuda.current_stream().cuda_stream,
        )
        calls["projection"] += 1
        return out

    def wrap(module):
        original = module.forward

        @functools.wraps(original)
        def forward(x, residual=None):
            # Keep the logical M visible to all upstream users of q.size(0).
            # Partial tiles would require hidden storage past that extent.
            if not 128 <= x.shape[0] <= 1648 or x.shape[0] % 16:
                return original(x, residual)
            q, scale, carry = produce(
                x, residual, module.weight, module.variance_epsilon
            )
            return ((q, scale), carry) if residual is not None else (q, scale)

        return forward

    for layer in cores[0].layers:
        for name in ("input_layernorm", "post_attention_layernorm"):
            module = getattr(layer, name)
            hooks.replace(module, "forward", wrap(module))
    perf._input_tiled_hooks = hooks
    return calls
