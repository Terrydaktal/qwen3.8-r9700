import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "experiments/radiance-public/benchmark_dflash_verify_width.py"
)
SPEC = importlib.util.spec_from_file_location("benchmark_dflash_verify_width", SOURCE)
width_probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(width_probe)


@pytest.mark.parametrize("width", width_probe.WIDTHS)
def test_capture_and_speculation_follow_requested_width(width):
    args = SimpleNamespace(
        width=width,
        max_tokens=256,
        target=Path("target"),
        draft=Path("draft"),
        eager=False,
    )
    config = width_probe.engine_config(args)
    assert config["compilation_config"]["cudagraph_capture_sizes"][-1] == width
    assert config["max_num_seqs"] == 1
    assert not config["enable_prefix_caching"]
    if width == 1:
        assert "speculative_config" not in config
    else:
        assert config["speculative_config"]["num_speculative_tokens"] == width - 1


def test_width_must_be_demonstrated_by_draft_accounting():
    counts = {"drafts": 4, "draft_tokens": 28, "accepted_tokens": 13}
    width_probe.verify_observed_width(8, counts)
    with pytest.raises(ValueError, match="do not establish"):
        width_probe.verify_observed_width(12, counts)
    width_probe.verify_observed_width(12, {**counts, "draft_tokens": 44})
    with pytest.raises(ValueError, match="inconsistent"):
        width_probe.verify_observed_width(12, {**counts, "draft_tokens": 45})
