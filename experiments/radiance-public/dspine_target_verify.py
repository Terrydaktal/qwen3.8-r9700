"""Measure FULL target verification and draft device time in isolated arms."""

import functools
import hashlib
import inspect
import textwrap
from pathlib import Path
from types import MethodType

from dspine_benchmark_bindings import Worker as DraftWorker
from optimized_d7_worker import OptimizedWorker
from speed_candidate_worker import SpeedCandidateWorker

from qwen_r9700_lab.conformance_instrumentation import HookSet
from qwen_r9700_lab.conformance_topk import require, summarize_logits


def widen_adapter(adapter, required_sources, extent):
    """Build a private specialization of a verified stock Python adapter."""
    method = type(adapter).__call__
    source_path = Path(inspect.getfile(method))
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    require(
        required_sources.get(source_path.name) == source_hash,
        "M16 specialization requires the pinned stock adapter",
    )
    source = textwrap.dedent(inspect.getsource(method))
    guard = f"or not 1 <= {extent} <= 8\n"
    require(source.count(guard) == 1, "stock width guard changed")
    widened = source.replace(guard, f"or not 1 <= {extent} <= 16\n")
    namespace = {}
    # Run only the pinned local implementation with its width guard specialized.
    exec(compile(widened, str(source_path), "exec"), method.__globals__, namespace)  # noqa: S102
    return MethodType(namespace["__call__"], adapter), source_hash


def install_wide_gdn(worker):
    repairs = worker._qwen_persistent_repairs
    performance = worker._qwen_performance_repairs
    require(
        repairs is not None and repairs.prefill is not None,
        "M16 requires the pinned repaired target GDN",
    )
    require(
        performance is None or performance.lazy_gdn is None,
        "M16 requires full recurrent state slots",
    )
    native = repairs.prefill.native
    sources = repairs.manifest["sources"]
    conv, conv_hash = widen_adapter(repairs.convolution, sources, "max_query_len")
    recur, recur_hash = widen_adapter(repairs.recurrent, sources, "indices.shape[1]")
    original_conv, original_recur = native.conv_update, native.recurrent_update

    @functools.wraps(original_conv)
    def convolution(*args, **kwargs):
        width = args[12] if len(args) > 12 else kwargs["max_query_len"]
        return (conv if width == 16 else original_conv)(*args, **kwargs)

    @functools.wraps(original_recur)
    def recurrence(*args, **kwargs):
        indices = args[10] if len(args) > 10 else kwargs["indices"]
        wide = indices.ndim == 2 and indices.shape[1] == 16
        return (recur if wide else original_recur)(*args, **kwargs)

    hooks = HookSet()
    try:
        hooks.replace(native, "conv_update", convolution)
        hooks.replace(native, "recurrent_update", recurrence)
    except BaseException:
        hooks.close()
        raise
    worker._dspine_wide_gdn = hooks
    return {
        "gdn_m16": "stock corrected convolution and indexed FP32 recurrent scan",
        "gdn_widened_guard_source_sha256": {
            "convolution": conv_hash,
            "recurrent": recur_hash,
        },
        "attention_m16": "pinned native R4D fallback outside the M8-specific attention adapters",
    }


class TargetTiming:
    def __init__(self, runner, width, limit, warmup):
        self.runner = runner
        self.width = width
        self.limit = limit
        self.warmup = warmup
        self.hooks = HookSet()
        self.rounds = []
        self.seen = 0
        self.current = None

    def attach(self):
        runner = self.runner
        prepare = runner.prepare_inputs

        @functools.wraps(prepare)
        def prepare_inputs(*args, **kwargs):
            batch = prepare(*args, **kwargs)
            if batch.num_reqs != 1:
                raise ValueError("verification profiling requires an isolated request")
            self.current = None
            if (
                batch.num_tokens == self.width
                and batch.num_draft_tokens == self.width - 1
            ):
                self.seen += 1
                if self.seen > self.warmup and len(self.rounds) < self.limit:
                    self.current = {}
                    self.rounds.append(self.current)
            return batch

        self.hooks.replace(runner, "prepare_inputs", prepare_inputs)
        self.bind(runner.cudagraph_manager, "run_fullgraph", "target_body")
        self.bind(runner, "sample", "target_head_and_rejection")
        self.bind(runner.speculator, "propose", "drafter")

    def bind(self, owner, method, stage):
        import torch

        original = getattr(owner, method)

        @functools.wraps(original)
        def timed(*args, **kwargs):
            if self.current is None:
                return original(*args, **kwargs)
            if stage in self.current:
                raise RuntimeError(f"duplicate {stage} phase in one round")
            if stage == "target_body" and args[0].num_tokens != self.width:
                raise RuntimeError(
                    "FULL graph width differs from scheduled target width"
                )
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = original(*args, **kwargs)
            end.record()
            self.current[stage] = begin, end
            return result

        self.hooks.replace(owner, method, timed)

    def finish(self):
        import torch

        stages = {"target_body", "target_head_and_rejection", "drafter"}
        if len(self.rounds) != self.limit or any(
            row.keys() != stages for row in self.rounds
        ):
            raise RuntimeError("missing measured width or FULL target graph phase")
        torch.cuda.synchronize()
        return {
            "width": self.width,
            "warmup_rounds": self.warmup,
            "full_width_rounds": self.seen,
            "gpu_ms": [
                {stage: begin.elapsed_time(end) for stage, (begin, end) in row.items()}
                for row in self.rounds
            ],
        }


class TargetReplay:
    """Collect full target rows while feeding the same continuation to each width."""

    def __init__(self, runner, width, prefix, output):
        self.runner = runner
        self.width = width
        self.prefix = len(prefix)
        self.history = prefix + output
        self.output = output
        self.rows = []
        self.prefill_cursor = None
        self.prefill = None
        self.full_graphs = 0
        self.hooks = HookSet()

    def attach(self):
        runner = self.runner
        prepare, sample, logits = (
            runner.prepare_inputs,
            runner.sample,
            runner.model.compute_logits,
        )

        @functools.wraps(prepare)
        def prepare_inputs(*args, **kwargs):
            batch = prepare(*args, **kwargs)
            require(batch.num_reqs == 1, "unexpected concurrent replay request")
            positions = batch.positions[: batch.num_tokens].cpu().tolist()
            start = positions[0]
            end = start + batch.num_tokens
            require(
                positions == list(range(start, end)),
                "target positions are not consecutive",
            )
            inputs = batch.input_ids[: batch.num_tokens].cpu().tolist()
            expected = self.history[start:end] + [0] * max(0, end - len(self.history))
            require(inputs == expected, "target inputs differ from the frozen history")
            if self.prefill is None:
                require(
                    0 <= start < end <= self.prefix
                    and self.prefill_cursor in (None, start),
                    "incomplete prefill or invalid replay cache boundary",
                )
                self.prefill_cursor = end
            else:
                require(
                    start == self.prefix + len(self.rows)
                    and batch.num_tokens == self.width
                    and batch.num_draft_tokens == self.width - 1,
                    "target did not run the prescribed verification width",
                )
            return batch

        def record_logits(*args, **kwargs):
            out = logits(*args, **kwargs)
            require(
                out.ndim == 2
                and out.shape[1] == runner.model_config.hf_text_config.vocab_size,
                "target replay requires unmasked full-vocabulary logits",
            )
            self.logits = out.detach().float().cpu().numpy().copy()
            return out

        def replay_sample(hidden, batch, grammar):
            require(grammar is None, "grammar obscures the full target law")
            self.logits = None
            result, sampled, rejected = sample(hidden, batch, grammar)
            if not int(sampled[0].item()):
                return result, sampled, rejected
            require(self.logits is not None, "missing full target rows")
            if self.prefill is None:
                require(self.prefill_cursor == self.prefix, "prefill was incomplete")
                require(
                    batch.num_draft_tokens == 0 and self.logits.shape[0] == 1,
                    "first sample was not the last prompt position",
                )
                self.prefill = summarize_logits(self.logits[0])
                tokens = self.output[:1]
            else:
                require(
                    self.logits.shape[0] == self.width,
                    "verification logit width differs",
                )
                start = len(self.rows) + 1
                tokens = self.output[start : start + self.width]
                require(
                    len(tokens) == self.width, "replay continued beyond complete blocks"
                )
                self.rows.extend(summarize_logits(row) for row in self.logits)
            result.sampled_token_ids.fill_(-1)
            for index, token in enumerate(tokens):
                result.sampled_token_ids[0, index] = token
            sampled.fill_(len(tokens))
            rejected.fill_(0)
            return result, sampled, rejected

        self.hooks.replace(runner, "prepare_inputs", prepare_inputs)
        self.hooks.replace(runner.model, "compute_logits", record_logits)
        self.hooks.replace(runner, "sample", replay_sample)
        if self.width == 1:
            return
        propose = runner.speculator.propose
        fullgraph = runner.cudagraph_manager.run_fullgraph

        def replay_propose(*args, **kwargs):
            proposals = propose(*args, **kwargs)
            require(
                tuple(proposals.shape) == (1, self.width - 1),
                "unexpected proposal width",
            )
            start = len(self.rows) + 1
            for index in range(self.width - 1):
                offset = start + index
                proposals[0, index] = (
                    self.output[offset] if offset < len(self.output) else 0
                )
            return proposals

        def replay_graph(*args, **kwargs):
            if self.prefill is not None:
                require(args[0].num_tokens == self.width, "unexpected full graph width")
                self.full_graphs += 1
            return fullgraph(*args, **kwargs)

        self.hooks.replace(runner.speculator, "propose", replay_propose)
        self.hooks.replace(runner.cudagraph_manager, "run_fullgraph", replay_graph)

    def finish(self):
        require(
            self.prefill is not None and len(self.rows) == len(self.output) - 1,
            "target replay ended before every requested position",
        )
        require(
            self.width == 1 or self.full_graphs * self.width == len(self.rows),
            "one or more replay rounds did not use the FULL graph",
        )
        return {
            "width": self.width,
            "full_graphs": self.full_graphs,
            "prefill": self.prefill,
            "rows": self.rows,
        }


class ReplayWorker:
    def qwen_dspine_replay_begin(self, prefix, output):
        width = self.full_target_width
        vocab_size = self.model_runner.model_config.hf_text_config.vocab_size
        if (
            not 60_000 <= len(prefix) <= 202_000
            or len(output) not in (17, 33, 65)
            or (len(output) - 1) % width
            or any(
                type(item) is not int or not 0 <= item < vocab_size
                for item in (*prefix, *output)
            )
            or getattr(self, "_dspine_target_probe", None) is not None
        ):
            raise ValueError("invalid frozen synthetic target replay")
        if self.vllm_config.scheduler_config.async_scheduling:
            raise ValueError("forced replay requires ordered sampling")
        probe = TargetReplay(self.model_runner, width, prefix, output)
        try:
            probe.attach()
        except BaseException:
            probe.hooks.close()
            raise
        self._dspine_target_probe = probe
        return {"width": width, "positions": len(output) - 1}

    def qwen_dspine_replay_finish(self):
        probe = self._dspine_target_probe
        try:
            return probe.finish()
        finally:
            probe.hooks.close()
            self._dspine_target_probe = None


class SerialWorker(ReplayWorker, OptimizedWorker):
    full_target_width = 1

    def load_model(self, **kwargs):
        from fourteen_retained import after_load, before_load
        from host_embedding import _offload_target

        if self.vllm_config.speculative_config is not None:
            raise ValueError("serial comparison forbids speculative decoding")
        before_load(self)
        result = super().load_model(**kwargs)
        _, table_bytes, released, _ = _offload_target(self.model_runner.model)
        require(released >= table_bytes, "M1 host embedding was not offloaded")
        after_load(self)
        return result


class Worker(ReplayWorker, DraftWorker):
    def compile_or_warm_up_model(self):
        if self.full_target_width == 8:
            return super().compile_or_warm_up_model()

        # Specialize the pinned FULL capture for the disposable D15 worker.
        method = SpeedCandidateWorker.compile_or_warm_up_model
        pin = "5558b139f33bdbae1539f06272be39fd8dee2abf80a3d76fbf1fbb21fcfda3fc"
        require(
            hashlib.sha256(Path(inspect.getfile(method)).read_bytes()).hexdigest()
            == pin,
            "M16 requires the pinned M8 graph worker",
        )
        source = textwrap.dedent(inspect.getsource(method))
        for before, after in (
            ("[1, 2, 4, 8]", "[1, 2, 4, 16]"),
            ("desc.num_tokens == 8", "desc.num_tokens == 16"),
            ("desc.uniform_token_count == 8", "desc.uniform_token_count == 16"),
            ("exactly eight target rows", "exactly sixteen target rows"),
            (
                "super().compile_or_warm_up_model()",
                "super(SpeedCandidateWorker, self).compile_or_warm_up_model()",
            ),
        ):
            source = source.replace(before, after)
        namespace = {}
        exec(  # noqa: S102
            compile(source, inspect.getfile(method), "exec"),
            method.__globals__,
            namespace,
        )
        return namespace[method.__name__](self)

    def load_model(self, **kwargs):
        result = super().load_model(**kwargs)
        if self.full_target_width == 16:
            self._dspine_configuration.update(install_wide_gdn(self))
        return result

    @property
    def full_target_width(self):
        width = 1 + self.vllm_config.speculative_config.num_speculative_tokens
        if width not in (8, 16):
            raise ValueError("target width comparison requires D7 or D15")
        return width

    def qwen_dspine_timing_begin(self, limit, warmup):
        if (
            type(limit) is not int
            or not 1 <= limit <= 128
            or type(warmup) is not int
            or not 0 <= warmup <= 32
            or getattr(self, "_dspine_target_probe", None) is not None
        ):
            raise ValueError("invalid target timing request or active capture")
        probe = TargetTiming(self.model_runner, self.full_target_width, limit, warmup)
        try:
            probe.attach()
        except BaseException:
            probe.hooks.close()
            raise
        self._dspine_target_probe = probe
        return {"width": self.full_target_width, "rounds": limit}

    def qwen_dspine_timing_finish(self):
        probe = self._dspine_target_probe
        try:
            return probe.finish()
        finally:
            probe.hooks.close()
            self._dspine_target_probe = None
