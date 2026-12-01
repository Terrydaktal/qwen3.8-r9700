"""Check stream selection at the production worker's model-load boundary."""

import json
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def worker_and_runner(monkeypatch):
    window = 327_952
    model_config = SimpleNamespace(max_model_len=window)
    draft = SimpleNamespace(
        method="dflash", num_speculative_tokens=7, draft_model_config=model_config
    )
    rotary = SimpleNamespace(cos_sin_cache=SimpleNamespace(shape=(window + 8,)))
    model = SimpleNamespace(modules=lambda: [rotary])
    runner = SimpleNamespace(
        model=model,
        speculator=SimpleNamespace(model=model),
        main_stream=object(),
        output_copy_stream=object(),
    )

    class ParentWorker:
        def load_model(self):
            self.model_runner = runner

    monkeypatch.setenv("QWEN_EXTENDED_CONTEXT_TOKENS", str(window))
    monkeypatch.setitem(
        sys.modules, "extended_context_prefill", SimpleNamespace(install=lambda _: {})
    )
    monkeypatch.setitem(
        sys.modules, "host_embedding", SimpleNamespace(host_embedding_during_load=nullcontext)
    )
    monkeypatch.setitem(
        sys.modules, "speed_candidate_worker", SimpleNamespace(SpeedCandidateWorker=ParentWorker)
    )
    source = (
        Path(__file__).resolve().parents[1] / "experiments/radiance-public/extended_context_worker.py"
    )
    worker = runpy.run_path(str(source))["ExtendedContextWorker"]()
    worker.vllm_config = SimpleNamespace(model_config=model_config, speculative_config=draft)
    return worker, runner


def test_worker_routes_sampled_output_to_main_stream_on_load(worker_and_runner, capsys):
    worker, runner = worker_and_runner
    main_stream = runner.main_stream
    assert runner.output_copy_stream is not main_stream
    worker.load_model()
    assert runner.main_stream is main_stream
    assert runner.output_copy_stream is main_stream
    label, payload = capsys.readouterr().out.split(": ", 1)
    assert label == "Extended context binding"
    receipt = json.loads(payload)
    assert receipt["sampled_output_copy_stream"] == "main"


@pytest.mark.parametrize("name", ["main_stream", "output_copy_stream"])
@pytest.mark.parametrize("missing", [True, False], ids=["absent", "none"])
def test_worker_rejects_uninitialized_streams(worker_and_runner, name, missing, capsys):
    worker, runner = worker_and_runner
    if missing:
        delattr(runner, name)
    else:
        setattr(runner, name, None)
    with pytest.raises(RuntimeError, match="stream"):
        worker.load_model()
    assert "Extended context binding:" not in capsys.readouterr().out
