from extended_context_worker import ExtendedContextWorker
from fourteen_retained import after_load, before_load
from speed_matched_stage_worker import SpeedMatchedStageWorker


class Worker(SpeedMatchedStageWorker, ExtendedContextWorker):
    def load_model(self, **kwargs):
        before_load(self)
        result = super().load_model(**kwargs)
        after_load(self)
        return result

    def qwen_optimized_metadata(self):
        metadata = super().qwen_optimized_metadata()
        metadata["retained_build"] = self._fourteen_prepared
        return metadata

    def qwen_fourteen_counts(self):
        return {
            k: (v.tolist() if hasattr(v, "tolist") else v)
            for k, v in self._fourteen_results.items()
        }

    def qwen_decode_experiment(self, temperatures, block=False):
        """Change sampling controls between requests on the isolated worker."""
        block_control = getattr(self, "_fourteen_block_verification", None)
        if type(block) is not bool or (block and block_control is None):
            raise ValueError("block verification is unavailable in this worker")
        self._fourteen_temperature(temperatures)
        if block_control is not None:
            block_control(block)
        return {"temperatures": temperatures, "block": block}
