"""Record full target logits while replaying a fixed continuation."""

import functools

from qwen_r9700_lab.conformance_instrumentation import HookSet
from qwen_r9700_lab.conformance_topk import require, summarize_logits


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
