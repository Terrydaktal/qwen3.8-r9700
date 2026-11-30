"""Install the DSpine adapter into an isolated pinned vLLM benchmark tree."""

from pathlib import Path

SOURCES = Path(__file__).resolve().parent
PATCHES = {
    "transformers_utils/configs/eagle.py": (
        '                if arch.startswith("DFlash") or arch.endswith("DFlash")\n',
        (
            '                if arch.startswith("DFlash")\n'
            '                or arch.endswith("DFlash")\n'
            '                or arch == "DSpineDraftModel"\n'
        ),
    ),
    "model_executor/models/registry.py": (
        '    "DFlash2DraftModel": ("qwen3_dflash2", "DFlash2Qwen3ForCausalLM"),\n',
        (
            '    "DFlash2DraftModel": ("qwen3_dflash2", "DFlash2Qwen3ForCausalLM"),\n'
            '    "DSpineDraftModel": ("qwen3_dspine", "DSpineQwen3ForCausalLM"),\n'
        ),
    ),
    "v1/worker/gpu/spec_decode/__init__.py": (
        '    if speculative_config.method == "dflash":\n',
        (
            '    if speculative_config.method == "dflash":\n'
            '        if "DSpineDraftModel" in speculative_config.draft_model_config.architectures:\n'
            "            from vllm.v1.worker.gpu.spec_decode.dspine_speculator import (\n"
            "                DSpineSpeculator,\n"
            "            )\n"
            "\n"
            "            return DSpineSpeculator(vllm_config, device)\n"
        ),
    ),
}
ADAPTERS = {
    "model_executor/models/qwen3_dspine.py": "dspine_draft_model.py",
    "v1/worker/gpu/spec_decode/dspine_speculator.py": "dspine_speculator.py",
}


def install(vllm_root: Path) -> list[str]:
    """Patch the supplied vllm package directory and return the touched paths."""
    updates = {}
    for relative, (before, after) in PATCHES.items():
        path = vllm_root / relative
        content = path.read_text()
        if content.count(after) == 1:
            updates[path] = content
        elif content.count(before) == 1:
            updates[path] = content.replace(before, after)
        else:
            raise ValueError(f"DSpine install source anchor differs: {path}")
    for relative, source in ADAPTERS.items():
        path = vllm_root / relative
        content = (SOURCES / source).read_text()
        if path.exists() and path.read_text() != content:
            raise ValueError(f"DSpine install would replace another adapter: {path}")
        updates[path] = content
    for path, content in updates.items():
        compile(content, str(path), "exec")
    for path, content in updates.items():
        if not path.exists() or path.read_text() != content:
            path.write_text(content)
    return list(PATCHES) + list(ADAPTERS)
