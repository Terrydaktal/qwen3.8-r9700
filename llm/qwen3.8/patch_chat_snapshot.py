"""Install the pinned chat storage and streaming-progress runtime repairs."""

import hashlib
import re
from pathlib import Path

STREAMING_CHAT_SHA256 = "f3fb82d6eeb956e0e5e9b8e17e135769b3378421ad0fb7958daaf774adc57079"
ENGINE_CORE_SHA256 = "6fdd067f54e5d42c57ff413e292685f5bdf6f343498d85c9262567f1eb746916"
GPU_WORKER_SHA256 = "50134ca3a147f5470e556437cbd40a13ea05b098efbac6553d5ea2f3e5f7ff57"
V028_STREAMING_CHAT_SHA256 = "a2440b6b76ad87de86bcf6fc7061ad5d02ab67c1c3c89ca7de3eeb29aa12aa2f"
V028_ENGINE_CORE_SHA256 = "f4b1e07b6d91fac1549bc74a5c804e5a88793d663b5dc045c9e455db6550f5ad"
V028_GPU_WORKER_SHA256 = "5e8faf3e00649289c81c2917dd4557a80b0b351c33295d8e0c4b204a304e6552"
V028_STREAMING_PARSER_SHA256 = "d00aba98ad26a2593e022a1faf5d048348d892822f75be40d19cf1dd522570f2"
CORRECTED_STREAMING_PARSER_SHA256 = "2968f7bd2f0d6f76ef8c27bc784fb1111f2e3d93f07491b7861a6e0010589264"
ASYNC_LLM_SHA256 = "bceed0b3f5f0c834fef79525f2462a092f082390f0070526280abc95945837dd"
TIMELINE_IMPORT = (
    "logger = init_logger(__name__)\n",
    "logger = init_logger(__name__)\n"
    "import qwen_radiance_request_timeline as request_timeline\n",
)
TIMELINE_WARMUP = (
    TIMELINE_IMPORT,
    (
        '    @instrument(span_name="Warmup (GPU)")\n',
        '    @instrument(span_name="Warmup (GPU)")\n'
        '    @request_timeline.model_warmup\n',
    ),
)
TIMELINE_SERVING = (
    TIMELINE_IMPORT,
    (
        "        result = await self.render_chat_request(request)\n",
        '        request_timeline.prefix_begin(request, tokenizer, chat_template_kwargs)\n'
        '        with request_timeline.api_render():\n'
        "            result = await self.render_chat_request(request)\n",
    ),
    (
        "        conversation, engine_inputs = result\n",
        "        conversation, engine_inputs = result\n"
        "        engine_inputs = request_timeline.prefix_rendered(self, engine_inputs)\n",
    ),
    (
        '            f"chatcmpl-{self._base_request_id(raw_request, request.request_id)}"\n'
        "        )\n",
        '            f"chatcmpl-{self._base_request_id(raw_request, request.request_id)}"\n'
        "        )\n"
        "        request_timeline.bind_external(request_id)\n",
    ),
    (
        "                    data = chunk.model_dump_json(exclude_unset=True)\n"
        '                    yield f"data: {data}\\n\\n"\n',
        "                    data = chunk.model_dump_json(exclude_unset=True)\n"
        "                    request_timeline.first_api_content(choice_data.delta)\n"
        '                    yield f"data: {data}\\n\\n"\n',
    ),
    (
        "        response = ChatCompletionResponse(\n",
        "        request_timeline.prefix_full_choices(choices)\n"
        "        response = ChatCompletionResponse(\n",
    ),
    (
        "                final_usage_chunk = ChatCompletionStreamResponse(\n",
        "                request_timeline.tool_prefill_usage(final_usage, num_cached_tokens)\n"
        "                final_usage_chunk = ChatCompletionStreamResponse(\n",
    ),
)
EARLY_TOOL_PREFILL_SERVING = (
    (
        "        last_res: RequestOutput | None = None\n",
        (
            "        prefill_breakdown = None\n"
            "        last_res: RequestOutput | None = None\n"
        ),
    ),
    (
        "                    num_cache_creation_tokens = res.num_cache_creation_tokens\n",
        (
            "                    num_cache_creation_tokens = res.num_cache_creation_tokens\n"
            "                    if include_usage and self.enable_prompt_tokens_details:\n"
            "                        prefill_breakdown = request_timeline.tool_prefill_breakdown(\n"
            "                            num_prompt_tokens, num_cached_tokens\n"
            "                        )\n"
        ),
    ),
    (
        (
            "                        # if continuous usage stats are requested, add it\n"
            "                        if include_continuous_usage:\n"
        ),
        (
            "                        # The initial engine result establishes the cached prefix.\n"
            "                        if include_continuous_usage or prefill_breakdown is not None:\n"
        ),
    ),
    (
        (
            "\n                        data = chunk.model_dump_json(exclude_unset=True)\n"
            '                        yield f"data: {data}\\n\\n"\n'
        ),
        (
            "\n                        if prefill_breakdown is not None:\n"
            "                            chunk.usage.prompt_tokens_details = _make_prompt_tokens_details(\n"
            "                                self.enable_prompt_tokens_details, num_cached_tokens,\n"
            "                                num_cache_creation_tokens, mm_token_counts\n"
            "                            )\n"
            "                            chunk.usage.qwen_tool_prefill = prefill_breakdown\n\n"
            "                        data = chunk.model_dump_json(exclude_unset=True)\n"
            '                        yield f"data: {data}\\n\\n"\n'
        ),
    ),
    (
        TIMELINE_SERVING[-1][1],
        (
            "                if prefill_breakdown is None:\n"
            "                    request_timeline.tool_prefill_usage(final_usage, num_cached_tokens)\n"
            "                else:\n"
            "                    final_usage.qwen_tool_prefill = prefill_breakdown\n"
            "                final_usage_chunk = ChatCompletionStreamResponse(\n"
        ),
    ),
)
V028_REASONING_USAGE_SERVING = (
    (
        "        self._include_reasoning_tokens_details = bool(reasoning_parser)\n",
        "        self._include_reasoning_tokens_details = False\n",
    ),
    (
        (
            "                    if parser is not None:\n"
            "                        generated_token_ids[i].extend(output.token_ids)\n"
        ),
        (
            "                    if self._include_reasoning_tokens_details and parser is not None:\n"
            "                        generated_token_ids[i].extend(output.token_ids)\n"
        ),
    ),
    (
        "                total_reasoning_tokens += parser.count_reasoning_tokens(token_ids)\n",
        (
            "                if self._include_reasoning_tokens_details:\n"
            "                    total_reasoning_tokens += parser.count_reasoning_tokens(token_ids)\n"
        ),
    ),
)
V028_GENERATED_BLOCK_SERVING = (
    (
        "        last_res: RequestOutput | None = None\n",
        "        generated_blocks = (\n"
        "            request_timeline.generated_block_usage(parsers[0], request)\n"
        "            if include_continuous_usage and num_choices == 1\n"
        "            else None\n"
        "        )\n"
        "        last_res: RequestOutput | None = None\n",
    ),
    (
        "                    data = chunk.model_dump_json(exclude_unset=True)\n"
        "                    request_timeline.first_api_content(choice_data.delta)\n",
        "                    if generated_blocks is not None:\n"
        "                        blocks = generated_blocks.publish(\n"
        "                            choice_data.delta, output.token_ids, output.text,\n"
        "                            finished=output.finish_reason is not None,\n"
        "                        )\n"
        "                        if blocks is not None:\n"
        "                            chunk.usage.qwen_generated_blocks = blocks\n"
        "                    data = chunk.model_dump_json(exclude_unset=True)\n"
        "                    request_timeline.first_api_content(choice_data.delta)\n",
    ),
    (
        "                final_usage_chunk = ChatCompletionStreamResponse(\n",
        "                if generated_blocks is not None and generated_blocks.published:\n"
        "                    final_usage.qwen_generated_blocks = generated_blocks.published\n"
        "                final_usage_chunk = ChatCompletionStreamResponse(\n",
    ),
)
V028_GENERATED_BLOCK_STOPPED = (
    (
        "                            choice_data.delta, output.token_ids, output.text,\n"
        "                            finished=output.finish_reason is not None,\n",
        "                            choice_data.delta, output.token_ids, output.text,\n"
        "                            finished=output.finish_reason is not None,\n"
        "                            stopped=output.finish_reason == \"stop\",\n",
    ),
)
V028_TOOL_ARGUMENT_PREVIEW_SERVING = (
    (
        "        last_res: RequestOutput | None = None\n",
        "        tool_argument_previews = (\n"
        "            request_timeline.tool_argument_preview_usage(parsers[0], request)\n"
        "            if include_continuous_usage and num_choices == 1\n"
        "            else None\n"
        "        )\n"
        "        last_res: RequestOutput | None = None\n",
    ),
    (
        "                    data = chunk.model_dump_json(exclude_unset=True)\n"
        "                    request_timeline.first_api_content(choice_data.delta)\n",
        "                    if tool_argument_previews is not None:\n"
        "                        previews = tool_argument_previews.publish()\n"
        "                        if previews is not None:\n"
        "                            chunk.usage.qwen_tool_argument_previews = previews\n"
        "                    data = chunk.model_dump_json(exclude_unset=True)\n"
        "                    request_timeline.first_api_content(choice_data.delta)\n",
    ),
)
V028_QUERY_PREFILL_SERVING = (
    (
        "        num_cache_creation_tokens = None\n",
        "        num_cache_creation_tokens = None\n"
        "        query_prefill = None\n",
    ),
    (
        "                    # Send first response for each request.n (index) with\n",
        "                    if include_usage and self.enable_prompt_tokens_details and num_choices == 1:\n"
        "                        query_prefill = request_timeline.query_prefill_breakdown(\n"
        "                            num_prompt_tokens, num_cached_tokens\n"
        "                        )\n"
        "                    # Send first response for each request.n (index) with\n",
    ),
    (
        "                        if include_continuous_usage or prefill_breakdown is not None:\n",
        "                        if (\n"
        "                            include_continuous_usage\n"
        "                            or prefill_breakdown is not None\n"
        "                            or query_prefill is not None\n"
        "                        ):\n",
    ),
    (
        "                        if prefill_breakdown is not None:\n"
        "                            chunk.usage.prompt_tokens_details",
        "                        if prefill_breakdown is not None or query_prefill is not None:\n"
        "                            chunk.usage.prompt_tokens_details",
    ),
    (
        "                            chunk.usage.qwen_tool_prefill = prefill_breakdown\n",
        "                            if prefill_breakdown is not None:\n"
        "                                chunk.usage.qwen_tool_prefill = prefill_breakdown\n"
        "                            if query_prefill is not None:\n"
        "                                chunk.usage.qwen_query_prefill = query_prefill\n",
    ),
    (
        "                final_usage_chunk = ChatCompletionStreamResponse(\n",
        "                if query_prefill is not None:\n"
        "                    final_usage.qwen_query_prefill = query_prefill\n"
        "                final_usage_chunk = ChatCompletionStreamResponse(\n",
    ),
)
V028_TOOL_BATCH_START_SERVING = (
    (
        (
            "                if generated_blocks is not None and generated_blocks.published:\n"
            "                    final_usage.qwen_generated_blocks = generated_blocks.published\n"
        ),
        (
            "                if generated_blocks is not None and generated_blocks.published:\n"
            "                    final_usage.qwen_generated_blocks = generated_blocks.published\n"
            "                    tool_batch_start = generated_blocks.tool_batch_start()\n"
            "                    if tool_batch_start is not None:\n"
            "                        final_usage.qwen_tool_batch_start = tool_batch_start\n"
        ),
    ),
)
V028_TOOL_ARGUMENT_PREVIEW_PARSER_SHA256 = (
    "ede5cb1195444f3a3e076adcd42a4a1504224c06a727ac25699a6009da95b49e"
)
V028_TOOL_ARGUMENT_PREVIEW_PARSER = (
    (
        "    def _handle_tool_end(\n",
        "        previews = getattr(self, \"_qwen_tool_argument_previews\", None)\n"
        "        if previews is not None and slot.name_sent and event.value:\n"
        "            previews.observe(idx, slot.name, event.value, slot.streamed_json)\n"
        "\n"
        "    def _handle_tool_end(\n",
    ),
    (
        "        remaining = self._flush_arg_converter(idx)\n",
        "        previews = getattr(self, \"_qwen_tool_argument_previews\", None)\n"
        "        if previews is not None:\n"
        "            previews.close(idx)\n"
        "        remaining = self._flush_arg_converter(idx)\n",
    ),
)
V028_GENERATED_BLOCK_PARSER = (
    "    def _record_reasoning_tokens(self, events: Sequence[SemanticEvent]) -> None:\n",
    "    def _record_reasoning_tokens(self, events: Sequence[SemanticEvent]) -> None:\n"
    "        generated_blocks = getattr(self, \"_qwen_generated_blocks\", None)\n"
    "        if generated_blocks is not None:\n"
    "            generated_blocks.observe_events(self._qwen_generated_block_kind, events)\n",
)
HF_PREFIX_SHA256 = "b0e83d95fc0aca6e248e28aa727d795bd74da681296634b15a0a0cf68a9feb48"
V028_BASE_RENDERER_SHA256 = (
    "a358921359b241df2e5c08b547897b874a0eb5c73bc9051293bab800511aeedb"
)
V028_BASE_QUERY_ATTRIBUTION = (
    TIMELINE_IMPORT,
    (
        "    def _tokenize_prompt(\n"
        "        self,\n"
        "        prompt: TextPrompt,\n"
        "        params: TokenizeParams,\n"
        "    ) -> TokensPrompt:\n",
        "    def _tokenize_prompt(\n"
        "        self,\n"
        "        prompt: TextPrompt,\n"
        "        params: TokenizeParams,\n"
        "        query_attribution=None,\n"
        "    ) -> TokensPrompt:\n",
    ),
    (
        '        encoding = tokenizer(prompt["prompt"], **kwargs)\n',
        '        encoding = tokenizer(prompt["prompt"], **kwargs)\n'
        '        if query_attribution is not None:\n'
        '            query_attribution(tokenizer, encoding)\n',
    ),
    *(
        (
            f"            prompt = {operation}(prompt, params)\n",
            f"            prompt = {operation}(\n"
            "                prompt, params,\n"
            "                request_timeline.prepare_canonical_query_attribution(prompt),\n"
            "            )\n",
        )
        for operation in ("self._tokenize_prompt", "await self._tokenize_prompt_async")
    ),
)
HF_PREFIX_V1_HOOKS = (
    TIMELINE_IMPORT,
    (
        "        chat_template_kwargs = params.get_apply_chat_template_kwargs()\n",
        "        chat_template_kwargs = params.get_apply_chat_template_kwargs()\n"
        "        request_timeline.prefix_render_params(conversation, chat_template_kwargs)\n",
    ),
    (
        "    resolved_kwargs = resolve_chat_template_kwargs(\n",
        "    chat_template = request_timeline.prefix_template(chat_template, kwargs)\n"
        "    resolved_kwargs = resolve_chat_template_kwargs(\n",
    ),
)
HF_PREFIX_HOOKS = (
    *HF_PREFIX_V1_HOOKS[:2],
    (
        "    resolved_kwargs = resolve_chat_template_kwargs(\n",
        '    continuation_tokenize = kwargs.pop("_coherence_token_encode", None)\n'
        "    chat_template = request_timeline.prefix_template(chat_template, kwargs)\n"
        "    resolved_kwargs = resolve_chat_template_kwargs(\n",
    ),
    (
        "    try:\n"
        "        plain = tokenizer.apply_chat_template(\n"
        "            conversation=conversation,  # type: ignore[arg-type]\n"
        "            tools=tools,  # type: ignore[arg-type]\n"
        "            chat_template=chat_template,\n"
        "            tokenize=tokenize,\n"
        "            **resolved_kwargs,\n"
        "        )\n",
        "    try:\n"
        "        plain = None\n"
        "        if not return_assistant_tokens_mask and (\n"
        "            tokenize or getattr(continuation_tokenize, '_coherence_text_to_tokens', False)\n"
        "        ):\n"
        "            plain = request_timeline.prefix_tokenize(\n"
        "                tokenizer, conversation, tools, chat_template,\n"
        "                resolved_kwargs, tokenize, return_assistant_tokens_mask,\n"
        "                continuation=continuation_tokenize,\n"
        "            )\n"
        "        if plain is None:\n"
        "            plain = tokenizer.apply_chat_template(\n"
        "                conversation=conversation,  # type: ignore[arg-type]\n"
        "                tools=tools,  # type: ignore[arg-type]\n"
        "                chat_template=chat_template,\n"
        "                tokenize=tokenize,\n"
        "                **resolved_kwargs,\n"
        "            )\n",
    ),
)
HF_PREFIX_V2_HOOKS = (
    *HF_PREFIX_HOOKS[:-1],
    (
        HF_PREFIX_HOOKS[-1][0],
        HF_PREFIX_HOOKS[-1][1].replace(
            "        if not return_assistant_tokens_mask and (\n"
            "            tokenize or getattr(continuation_tokenize, '_coherence_text_to_tokens', False)\n"
            "        ):\n",
            "        if tokenize and not return_assistant_tokens_mask:\n",
        ),
    ),
)
TIMELINE_ASYNC = (
    TIMELINE_IMPORT,
    (
        "        # Add the EngineCoreRequest to EngineCore (separate process).\n"
        "        await self.engine_core.add_request_async(request)\n",
        "        # Add the EngineCoreRequest to EngineCore (separate process).\n"
        '        with request_timeline.span("engine_submit"):\n'
        "            await self.engine_core.add_request_async(request)\n",
    ),
    (
        "                if out is not STREAM_FINISHED:\n"
        "                    yield out\n",
        "                if out is not STREAM_FINISHED:\n"
        "                    request_timeline.first_engine_output(out)\n"
        "                    yield out\n",
    ),
)
ASYNC_INPUT_START = "        # Convert Input --> Request.\n"
ASYNC_INPUT_END = "        # We start the output_handler on the first call to add_request() so\n"
ASYNC_INPUT_WRAPPED = '        with request_timeline.span("async_input_process"):\n'
ASYNC_INPUT_BRIDGE = "        request_timeline.internal_id_bridge(request)\n\n"
MEMORY_REPORT_HOOKS = (
    (
        "        enable_gpu_sync_check()\n\n        return CompilationTimes(\n",
        "        enable_gpu_sync_check()\n\n"
        "        # Shared CPU allocator accounting, after all GPU warmup.\n"
        "        from qwen_radiance_memory import start_memory_report\n"
        "        start_memory_report(self.model_runner)\n"
        "        from qwen_radiance_fair_scheduler import prepare_handover_pool\n"
        "        prepare_handover_pool(self.model_runner)\n\n"
        "        return CompilationTimes(\n",
    ),
    (
        "    def shutdown(self) -> None:\n        gc.unfreeze()\n",
        "    def shutdown(self) -> None:\n"
        "        from qwen_radiance_memory import stop_memory_report\n"
        "        stop_memory_report(getattr(self, 'model_runner', None))\n"
        "        gc.unfreeze()\n",
    ),
)
V028_MEMORY_REPORT_HOOKS = (
    (
        "        set_torch_threads_for_runtime()\n\n        return CompilationTimes(\n",
        "        set_torch_threads_for_runtime()\n\n"
        "        # Shared CPU allocator accounting, after all GPU warmup.\n"
        "        from qwen_radiance_memory import start_memory_report\n"
        "        start_memory_report(self.model_runner)\n"
        "        from qwen_radiance_fair_scheduler import prepare_handover_pool\n"
        "        prepare_handover_pool(self.model_runner)\n\n"
        "        return CompilationTimes(\n",
    ),
    MEMORY_REPORT_HOOKS[1],
)
BUFFERED_USAGE_OLD = """                        if output.finish_reason is None and (
                            not request.return_token_ids or hide_stream_metadata
                        ):
                            continue
                        delta_message = DeltaMessage()
"""
BUFFERED_USAGE_NEW = """                        # Report usage while a structured argument is
                        # buffered. Keep the choice index and the existing rules
                        # for hidden reasoning and optional raw token IDs.
                        if (
                            output.finish_reason is None
                            and not include_continuous_usage
                            and (not request.return_token_ids or hide_stream_metadata)
                        ):
                            continue
                        delta_message = DeltaMessage()
"""
FAIR_OUTPUT_OLD = """    # Dynamic speculative decoding: optimal K chosen by scheduler.
    # Number of spec tokens to schedule for the next step.
    num_spec_tokens_to_schedule: int = 0
"""
FAIR_OUTPUT_NEW = (
    FAIR_OUTPUT_OLD
    + """
    # Opaque scheduler/worker handover metadata. None for the stock scheduler.
    qwen_fair: dict | None = None
"""
)
FAIR_RUNNER_OLD = """        if not dummy_run:
            # Update the request states.
"""
FAIR_RUNNER_NEW = """        if not dummy_run:
            # The preceding zero-token frame drained connector stores. Swap the
            # packed cache before request state updates, block zeroing, or loads.
            from qwen_radiance_fair_scheduler import before_forward
            before_forward(self, scheduler_output)
            # Update the request states.
"""
FAIR_PREPARE_OLD = """                self.kv_connector.pre_forward(scheduler_output)
"""
FAIR_PREPARE_NEW = """                self.kv_connector.pre_forward(scheduler_output)
                from qwen_radiance_fair_scheduler import after_forward_prepare
                after_forward_prepare(self, scheduler_output)
"""
TOOL_HANDOVER_SERVING = (
    (
        "        # Streaming response\n        tokenizer = self.renderer.tokenizer\n",
        "        from qwen_radiance_fair_scheduler import prepare_tool_handover\n"
        "        prepare_tool_handover(request)\n"
        "        # Streaming response\n        tokenizer = self.renderer.tokenizer\n",
    ),
    (
        "                        finish_reason_sent[i] = True\n",
        "                        from qwen_radiance_fair_scheduler import report_tool_handover\n"
        "                        report_tool_handover(\n"
        "                            self.engine_client, request,\n"
        "                            bool(tools_streamed[i] or tool_choice_function_name),\n"
        "                        )\n"
        "                        finish_reason_sent[i] = True\n",
    ),
    (
        "            choices.append(choice_data)\n",
        "            from qwen_radiance_fair_scheduler import report_tool_handover\n"
        "            report_tool_handover(\n"
        "                self.engine_client, request, bool(choice_data.message.tool_calls)\n"
        "            )\n"
        "            choices.append(choice_data)\n",
    ),
)
TOOL_HANDOVER_CORE = (
    (
        "    def execute_dummy_batch(self):\n",
        "    def qwen_response_outcome(self, token: str, is_tool: bool) -> bool:\n"
        "        handler = getattr(self.scheduler, 'response_outcome', None)\n"
        "        return bool(handler and handler(token, is_tool))\n\n"
        "    def execute_dummy_batch(self):\n",
    ),
    (
        "        if not model_executed and self.scheduler.has_requests():\n"
        "            time.sleep(0.001)\n",
        "        if not model_executed and self.scheduler.has_requests():\n"
        "            if getattr(self.scheduler, 'grace_status', None) is not None:\n"
        "                # Wake immediately for a quick tool result or parser acknowledgement.\n"
        "                # Otherwise check the grace deadline at 50 Hz, without busy spinning.\n"
        "                try:\n"
        "                    req = self.input_queue.get(timeout=0.02)\n"
        "                except queue.Empty:\n"
        "                    pass\n"
        "                else:\n"
        "                    self._handle_client_request(*req)\n"
        "            else:\n"
        "                time.sleep(0.001)\n",
    ),
)
PRIORITY_CORE = (
    (
        "    def execute_dummy_batch(self):\n",
        "    def qwen_answer_priority(self, value: dict) -> dict:\n"
        "        handler = getattr(self.scheduler, 'answer_priority', None)\n"
        "        if handler is None:\n"
        "            raise ValueError('scheduler does not support chat priority')\n"
        "        return handler(value)\n\n"
        "    def execute_dummy_batch(self):\n",
    ),
    (
        "            if getattr(self.scheduler, 'grace_status', None) is not None:\n",
        "            if (getattr(self.scheduler, 'grace_status', None) is not None\n"
        "                    or getattr(self.scheduler, 'priority_hold', None) is not None):\n",
    ),
)
CACHE_PREVIEW_CORE = (
    (
        "    def execute_dummy_batch(self):\n",
        "    def qwen_check_cache_reuse(self, tokens: list, salt: str, params: dict) -> dict:\n"
        "        from qwen_radiance_response_offload import check_cache_reuse\n"
        "        return check_cache_reuse(self, tokens, salt, params)\n\n"
        "    def execute_dummy_batch(self):\n",
    ),
)

ADMISSION_CORE = (
    (
        "    def execute_dummy_batch(self):\n",
        "    def qwen_idle_for_handoff(self) -> bool:\n"
        "        scheduler = self.scheduler\n"
        "        return (not scheduler.has_requests()\n"
        "                and not scheduler.priorities.remaining()\n"
        "                and not scheduler.tool_handover.remaining())\n\n"
        "    def execute_dummy_batch(self):\n",
    ),
)


def apply_replacements(text, replacements):
    for old, new in replacements:
        if text.count(new) == 1:
            continue
        if text.count(old) != 1:
            raise ValueError("tool handover runtime anchor changed")
        text = text.replace(old, new)
    return text


def tool_handover_core(text):
    for old, new in reversed((*PRIORITY_CORE, *CACHE_PREVIEW_CORE, *ADMISSION_CORE)):
        if text.count(new) == 1:
            text = text.replace(new, old)
    for old, new in TOOL_HANDOVER_CORE:
        if text.count(new) == 1:
            text = text.replace(new, old)
    if hashlib.sha256(text.encode()).hexdigest() not in (
        ENGINE_CORE_SHA256,
        V028_ENGINE_CORE_SHA256,
    ):
        raise ValueError("tool handover engine source differs from the pinned runtime")
    return apply_replacements(
        apply_replacements(text, TOOL_HANDOVER_CORE),
        (*PRIORITY_CORE, *CACHE_PREVIEW_CORE, *ADMISSION_CORE),
    )


def memory_report_worker(text):
    for old, new in reversed(TIMELINE_WARMUP):
        if text.count(new) == 1:
            text = text.replace(new, old)
    # Accept our previous installed hook as well as the new startup preparation,
    # then authenticate the recovered upstream worker before changing it.
    pool_hook = (
        "        from qwen_radiance_fair_scheduler import prepare_handover_pool\n"
        "        prepare_handover_pool(self.model_runner)\n"
    )
    text = text.replace(pool_hook, "")
    for old, new in (*MEMORY_REPORT_HOOKS, *V028_MEMORY_REPORT_HOOKS):
        new = new.replace(pool_hook, "")
        if text.count(new) == 1:
            text = text.replace(new, old)
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest == GPU_WORKER_SHA256:
        hooks = MEMORY_REPORT_HOOKS
    elif digest == V028_GPU_WORKER_SHA256:
        hooks = V028_MEMORY_REPORT_HOOKS
    else:
        raise ValueError("memory report worker source differs from the pinned runtime")
    return apply_replacements(apply_replacements(text, hooks), TIMELINE_WARMUP)


def stream_buffered_tool_usage(text: str) -> str:
    """Let empty parser deltas reach the normal per-choice continuous-usage path."""
    # Upgrade the prior read-only lineage hook to a returned admitted prompt.
    text = text.replace(
        "        conversation, engine_inputs = result\n"
        "        request_timeline.prefix_rendered(self, engine_inputs)\n",
        "        conversation, engine_inputs = result\n"
        "        engine_inputs = request_timeline.prefix_rendered(self, engine_inputs)\n",
    )
    v028_hooks = EARLY_TOOL_PREFILL_SERVING + V028_REASONING_USAGE_SERVING
    block_hooks = (
        V028_GENERATED_BLOCK_SERVING
        + V028_GENERATED_BLOCK_STOPPED
        + V028_TOOL_ARGUMENT_PREVIEW_SERVING
        + V028_QUERY_PREFILL_SERVING
        + V028_TOOL_BATCH_START_SERVING
    )
    for old, new in reversed(block_hooks):
        if text.count(new) == 1:
            text = text.replace(new, old)
    for old, new in reversed(TIMELINE_SERVING + v028_hooks):
        if text.count(new) == 1:
            text = text.replace(new, old)
    # Older authenticated packages already carry the timing-only render hook.
    text = text.replace(
        '        with request_timeline.api_render():\n'
        "            result = await self.render_chat_request(request)\n",
        "        result = await self.render_chat_request(request)\n",
    )
    for old, new in TOOL_HANDOVER_SERVING:
        if text.count(new) == 1:
            text = text.replace(new, old)
    if text.count(BUFFERED_USAGE_NEW) == 1:
        original = text.replace(BUFFERED_USAGE_NEW, BUFFERED_USAGE_OLD)
    else:
        original = text
    digest = hashlib.sha256(original.encode()).hexdigest()
    if digest not in (STREAMING_CHAT_SHA256, V028_STREAMING_CHAT_SHA256) or original.count(
        BUFFERED_USAGE_OLD
    ) != 1:
        raise ValueError("buffered usage chat serving source differs from the pinned runtime")
    updated = apply_replacements(
        apply_replacements(
            original.replace(BUFFERED_USAGE_OLD, BUFFERED_USAGE_NEW), TOOL_HANDOVER_SERVING
        ),
        TIMELINE_SERVING,
    )
    if digest == V028_STREAMING_CHAT_SHA256:
        updated = apply_replacements(updated, v028_hooks)
        updated = apply_replacements(updated, block_hooks)
    return updated


def observe_generated_block_parser(text: str) -> str:
    """Read the semantic events the pinned parser already produces."""
    old, new = V028_GENERATED_BLOCK_PARSER
    original = text.replace(new, old) if text.count(new) == 1 else text
    # The upstream-correctness overlay also changes the tool preamble.
    if hashlib.sha256(original.encode()).hexdigest() not in {
        V028_STREAMING_PARSER_SHA256,
        CORRECTED_STREAMING_PARSER_SHA256,
    }:
        raise ValueError("generated block parser source differs from the pinned runtime")
    return apply_replacements(original, (V028_GENERATED_BLOCK_PARSER,))


def observe_tool_argument_preview_parser(text: str) -> str:
    """Publish bounded display previews without modifying tool argument deltas."""
    original = text
    for old, new in reversed(V028_TOOL_ARGUMENT_PREVIEW_PARSER):
        if original.count(new) == 1:
            original = original.replace(new, old)
    if hashlib.sha256(original.encode()).hexdigest() != V028_TOOL_ARGUMENT_PREVIEW_PARSER_SHA256:
        raise ValueError("tool argument preview parser source differs from the pinned runtime")
    return apply_replacements(original, V028_TOOL_ARGUMENT_PREVIEW_PARSER)


def request_timeline_async(text: str) -> str:
    """Observe API input processing and IPC without altering request IDs."""
    for old, new in reversed(TIMELINE_ASYNC):
        if text.count(new) == 1:
            text = text.replace(new, old)
    if ASYNC_INPUT_WRAPPED in text:
        if text.count(ASYNC_INPUT_WRAPPED) != 1 or text.count(ASYNC_INPUT_BRIDGE) != 1:
            raise ValueError("request timeline input wrapper is ambiguous")
        prefix, _, remainder = text.partition(ASYNC_INPUT_WRAPPED)
        region, _, suffix = remainder.partition(ASYNC_INPUT_BRIDGE)
        lines = region.splitlines(keepends=True)
        if any(line.strip() and not line.startswith("    ") for line in lines):
            raise ValueError("request timeline input indentation changed")
        text = prefix + "".join(line[4:] if line.strip() else line for line in lines) + suffix
    if hashlib.sha256(text.encode()).hexdigest() != ASYNC_LLM_SHA256:
        raise ValueError("request timeline AsyncLLM source differs from the pinned runtime")
    if text.count(ASYNC_INPUT_START) != 1 or text.count(ASYNC_INPUT_END) != 1:
        raise ValueError("request timeline input boundaries changed")
    prefix, _, remainder = text.partition(ASYNC_INPUT_START)
    region, _, suffix = remainder.partition(ASYNC_INPUT_END)
    region = ASYNC_INPUT_START + region
    wrapped = "".join("    " + line if line.strip() else line for line in region.splitlines(keepends=True))
    text = prefix + ASYNC_INPUT_WRAPPED + wrapped + ASYNC_INPUT_BRIDGE + ASYNC_INPUT_END + suffix
    return apply_replacements(text, TIMELINE_ASYNC)


def prefix_renderer(text: str) -> str:
    """Install lineage at the real renderer and Jinja invocation boundaries."""
    for hooks in (HF_PREFIX_HOOKS, HF_PREFIX_V2_HOOKS, HF_PREFIX_V1_HOOKS):
        for old, new in reversed(hooks):
            if new in text:
                text = text.replace(new, old)
    if hashlib.sha256(text.encode()).hexdigest() != HF_PREFIX_SHA256:
        raise ValueError("prefix renderer source differs from the pinned runtime")
    result = text
    for old, new in HF_PREFIX_HOOKS:
        expected = 2 if "params.get_apply_chat_template_kwargs" in old else 1
        if result.count(old) != expected:
            raise ValueError("prefix renderer observation boundary changed")
        result = result.replace(old, new)
    return result


def base_query_attribution(text: str) -> str:
    """Observe the stock tokenizer's existing cold BatchEncoding."""
    for old, new in reversed(V028_BASE_QUERY_ATTRIBUTION):
        text = text.replace(new, old)
    if hashlib.sha256(text.encode()).hexdigest() != V028_BASE_RENDERER_SHA256:
        raise ValueError("query attribution base renderer differs from the pinned runtime")
    return apply_replacements(text, V028_BASE_QUERY_ATTRIBUTION)


def retain_settled_mamba_tail(text: str) -> str:
    """Keep the finished snapshot's two settled states away from live-state reuse."""
    prefix, marker, body = text.partition("class MambaManager(")
    if not marker:
        raise ValueError("snapshot Mamba retention anchor changed: MambaManager")
    replacements = [
        (
            "        super().remove_skipped_blocks(\n"
            "            request_id, processed_computed_tokens, num_prompt_tokens\n"
            "        )\n",
            "        # Retain snapshot states on release; keep allocation's normal window.\n"
            "        release_tokens = processed_computed_tokens\n"
            "        if self.mamba_cache_mode == 'align':\n"
            "            release_tokens = max(0, release_tokens - 3 * self.block_size)\n"
            "        super().remove_skipped_blocks(\n"
            "            request_id, release_tokens, num_prompt_tokens\n"
            "        )\n",
            "# Retain snapshot states on release; keep allocation's normal window.",
        ),
        (
            "                < cdiv(processed_computed_tokens, self.block_size) - 1\n",
            "                # Keep the same bounded snapshot tail as the prefix release path.\n"
            "                < cdiv(processed_computed_tokens, self.block_size) - 4\n",
            "# Keep the same bounded snapshot tail as the prefix release path.",
        ),
    ]
    for old, new, marker in replacements:
        if marker in body:
            continue
        if body.count(old) != 1:
            raise ValueError(f"snapshot Mamba retention anchor changed: {marker}")
        body = body.replace(old, new)
    return prefix + "class MambaManager(" + body


def add_fair_output(text: str) -> str:
    if FAIR_OUTPUT_NEW in text:
        return text
    if text.count(FAIR_OUTPUT_OLD) != 1:
        raise ValueError("fair scheduler output anchor changed")
    return text.replace(FAIR_OUTPUT_OLD, FAIR_OUTPUT_NEW)


def add_fair_runner_hooks(text: str) -> str:
    if FAIR_RUNNER_NEW not in text:
        if text.count(FAIR_RUNNER_OLD) != 1:
            raise ValueError("fair scheduler runner anchor changed")
        text = text.replace(FAIR_RUNNER_OLD, FAIR_RUNNER_NEW)
    # FULL replay prepares the connector at a different indentation from the
    # piecewise/eager branch. Both need the transition/recovery fence after
    # preparation. Match each call site independently so an older, partially
    # patched runner is repaired too.
    prepare = re.compile(
        r"(?m)^(?P<indent> +)self\.kv_connector\.pre_forward\(scheduler_output\)\n"
        r"(?:(?P=indent)from qwen_radiance_fair_scheduler import after_forward_prepare\n"
        r"(?P=indent)after_forward_prepare\(self, scheduler_output(?:, batch_desc\.cg_mode)?\)\n)?"
    )
    if not prepare.search(text):
        raise ValueError("fair scheduler cache-prepare anchor changed")

    def add_prepare_hook(match):
        indent = match["indent"]
        return (
            f"{indent}self.kv_connector.pre_forward(scheduler_output)\n"
            f"{indent}from qwen_radiance_fair_scheduler import after_forward_prepare\n"
            f"{indent}after_forward_prepare(self, scheduler_output, batch_desc.cg_mode)\n"
        )

    return prepare.sub(add_prepare_hook, text)


def transformed_sources(
    package_root: Path,
    cache_source: Path,
    tier_source: Path,
    fair_source: Path | None = None,
) -> dict[Path, str]:
    fair_source = fair_source or tier_source.with_name("radiance_fair_scheduler.py")
    scheduler = (
        package_root / "vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py"
    )
    factory = package_root / "vllm/v1/kv_offload/tiering/factory.py"
    mamba = package_root / "vllm/v1/core/single_type_kv_cache_manager.py"
    serving = package_root / "vllm/entrypoints/openai/chat_completion/serving.py"
    async_llm = package_root / "vllm/v1/engine/async_llm.py"
    output = package_root / "vllm/v1/core/sched/output.py"
    runner = package_root / "vllm/v1/worker/gpu/model_runner.py"
    engine = package_root / "vllm/v1/engine/core.py"
    worker = package_root / "vllm/v1/worker/gpu_worker.py"
    renderer = package_root / "vllm/renderers/hf.py"
    text = scheduler.read_text()
    replacements = [
        (
            "        req_context = _create_req_context(request)\n"
            "        offloading_context = self.manager.on_new_request(req_context)",
            "        req_context = _create_req_context(request)\n"
            "        # Authenticate the cache namespace before any GPU/CPU reuse.\n"
            "        chat = (request.kv_transfer_params or {}).get('qwen_chat')\n"
            "        if chat is not None:\n"
            "            from qwen_radiance_cache import cache_salt\n"
            "            if request.cache_salt != cache_salt(chat):\n"
            "                raise ValueError('chat snapshot cache salt mismatch')\n"
            "        offloading_context = self.manager.on_new_request(req_context)",
            "# Authenticate the cache namespace before any GPU/CPU reuse.",
        ),
        (
            "            num_offloadable_tokens = self._calc_num_offloadable_tokens(\n"
            "                req_status, num_tokens_after_batch\n            )\n",
            "            num_offloadable_tokens = self._calc_num_offloadable_tokens(\n"
            "                req_status, num_tokens_after_batch\n            )\n"
            "            # Record the final head before the settled-tail store cascade.\n"
            "            if req.is_finished():\n"
            "                for tier in getattr(self.manager, 'secondary_tiers', ()):\n"
            "                    if hasattr(tier, 'set_snapshot_head'):\n"
            "                        tier.set_snapshot_head(req_status, num_offloadable_tokens)\n",
            "# Record the final head before the settled-tail store cascade.",
        ),
        (
            "        meta = OffloadingConnectorMetadata(\n"
            "            load_jobs=self._current_batch_load_jobs,\n"
            "            store_jobs=self._build_store_jobs(scheduler_output),\n"
            "            jobs_to_flush=self._current_batch_jobs_to_flush,\n"
            "        )\n",
            "        # A zero-token handover frame must finish every prior GPU\n"
            "        # store before the worker swaps the packed cache image.\n"
            "        store_jobs = self._build_store_jobs(scheduler_output)\n"
            "        fair = getattr(scheduler_output, 'qwen_fair', None)\n"
            "        if fair is not None and fair.get('barrier'):\n"
            "            self._current_batch_jobs_to_flush.update(\n"
            "                job_id for job_id, status in self._jobs.items() if status.is_store\n"
            "            )\n\n"
            "        meta = OffloadingConnectorMetadata(\n"
            "            load_jobs=self._current_batch_load_jobs,\n"
            "            store_jobs=store_jobs,\n"
            "            jobs_to_flush=self._current_batch_jobs_to_flush,\n"
            "        )\n",
            "# A zero-token handover frame must finish every prior GPU",
        ),
    ]
    for old, new, marker in replacements:
        if marker in text:
            continue
        if (
            marker == "# A zero-token handover frame must finish every prior GPU"
            and "        partial_store_jobs = self._build_partial_tail_store_jobs(" in text
        ):
            # v0.28 builds partial-tail jobs separately. Preserve both sets and
            # fence every store before our physical cache-bank handover.
            old = (
                "        normal_store_jobs = self._build_store_jobs(scheduler_output)\n"
                "        meta = OffloadingConnectorMetadata(\n"
            )
            new = (
                "        normal_store_jobs = self._build_store_jobs(scheduler_output)\n"
                "        # A zero-token handover frame must finish every prior GPU\n"
                "        # store, including v0.28 partial-tail stores, before the swap.\n"
                "        fair = getattr(scheduler_output, 'qwen_fair', None)\n"
                "        if fair is not None and fair.get('barrier'):\n"
                "            self._current_batch_jobs_to_flush.update(\n"
                "                job_id for job_id, status in self._jobs.items() "
                "if status.is_store\n"
                "            )\n"
                "        meta = OffloadingConnectorMetadata(\n"
            )
        if text.count(old) != 1:
            raise ValueError(f"chat snapshot scheduler anchor changed: {marker}")
        text = text.replace(old, new)
    factory_text = factory.read_text()
    registration = (
        '\nSecondaryTierFactory.register_tier("qwen_chat_fs", '
        '"qwen_radiance_chat_tier", "ChatFileSystemTierManager")\n'
    )
    if registration not in factory_text:
        factory_text += registration
    serving_text = stream_buffered_tool_usage(serving.read_text())
    parser_sources = {}
    if "request_timeline.generated_block_usage(" in serving_text:
        parser = package_root / "vllm/parser/engine/streaming_parser_engine.py"
        parser_sources[parser] = observe_generated_block_parser(parser.read_text())
    if "request_timeline.tool_argument_preview_usage(" in serving_text:
        parser = package_root / "vllm/parser/engine/parser_engine.py"
        parser_sources[parser] = observe_tool_argument_preview_parser(parser.read_text())
    if "request_timeline.query_prefill_breakdown(" in serving_text:
        base_renderer = package_root / "vllm/renderers/base.py"
        parser_sources[base_renderer] = base_query_attribution(base_renderer.read_text())
    return {
        **parser_sources,
        scheduler: text,
        factory: factory_text,
        mamba: retain_settled_mamba_tail(mamba.read_text()),
        serving: serving_text,
        async_llm: request_timeline_async(async_llm.read_text()),
        renderer: prefix_renderer(renderer.read_text()),
        output: add_fair_output(output.read_text()),
        runner: add_fair_runner_hooks(runner.read_text()),
        engine: tool_handover_core(engine.read_text()),
        worker: memory_report_worker(worker.read_text()),
        package_root / "qwen_radiance_cache.py": cache_source.read_text(),
        package_root / "qwen_radiance_chat_tier.py": tier_source.read_text(),
        package_root / "qwen_radiance_fair_scheduler.py": fair_source.read_text(),
        package_root / "qwen_chat_scheduling.py": cache_source.with_name(
            "chat_scheduling.py"
        ).read_text(),
        package_root / "qwen_radiance_memory.py": cache_source.with_name(
            "radiance_memory.py"
        ).read_text(),
        package_root / "qwen_radiance_cache_telemetry.py": cache_source.with_name(
            "radiance_cache_telemetry.py"
        ).read_text(),
        package_root / "qwen_radiance_request_timeline.py": cache_source.with_name(
            "radiance_request_timeline.py"
        ).read_text(),
        package_root / "qwen_radiance_admission.py": cache_source.with_name(
            "radiance_admission.py"
        ).read_text(),
        package_root / "qwen_radiance_prefix_lineage.py": cache_source.with_name(
            "radiance_prefix_lineage.py"
        ).read_text(),
        package_root / "qwen_radiance_prefix_runtime.py": cache_source.with_name(
            "radiance_prefix_runtime.py"
        ).read_text(),
        package_root / "qwen_radiance_token_continuation.py": cache_source.with_name(
            "radiance_token_continuation.py"
        ).read_text(),
        package_root / "qwen_radiance_token_continuation_runtime.py": cache_source.with_name(
            "radiance_token_continuation_runtime.py"
        ).read_text(),
        package_root / "qwen_radiance_pinned_memory.py": cache_source.with_name(
            "radiance_pinned_memory.py"
        ).read_text(),
        package_root / "qwen_radiance_kfd_trace.py": cache_source.with_name(
            "radiance_kfd_trace.py"
        ).read_text(),
    }


def install(
    package_root: Path,
    cache_source: Path,
    tier_source: Path,
    fair_source: Path | None = None,
) -> None:
    # Validate every transformed source before writing any runtime module.
    sources = transformed_sources(package_root, cache_source, tier_source, fair_source)
    for path, source in sources.items():
        compile(source, str(path), "exec")
    for path, source in sources.items():
        path.write_text(source)
