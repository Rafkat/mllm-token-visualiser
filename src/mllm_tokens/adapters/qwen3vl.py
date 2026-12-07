from mllm_tokens.adapters.qwen_adapter import QwenAdapter
from mllm_tokens.inputs import Message
from mllm_tokens.report import TokenReport


class Qwen3VLAdapter(QwenAdapter):
    def _video_processor_kwargs(self, messages):
        # The video processor's default fps=2 excludes num_frames: clear it.
        kwargs = super()._video_processor_kwargs(messages)
        return {**kwargs, "fps": None} if "num_frames" in kwargs else kwargs

    def analyze(
        self,
        messages: list[Message],
        *,
        add_generation_prompt: bool = True,
        kv_cache_dtype: str = "bfloat16",
    ) -> TokenReport:
        normalized_messages = self._normalize_messages(messages)

        self._check_audio_input(normalized_messages)

        inputs = self.processor.apply_chat_template(
            normalized_messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
            **self._video_processor_kwargs(normalized_messages),
        )

        segments = self._sort_segments(
            self._build_text_segments(messages),
            self._build_grid_segments(messages, inputs, "image"),
            self._build_grid_segments(messages, inputs, "video"),
        )

        input_ids = inputs["input_ids"]

        return self._build_report(
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"].bool(),
            segments=segments,
            kv_cache_dtype=kv_cache_dtype,
            messages=messages,
            media_masks=self._qwen_media_masks(input_ids, ("image", "video")),
            media_properties={
                **self._grid_properties(messages, inputs, "image"),
                **self._grid_properties(messages, inputs, "video"),
            },
            add_generation_prompt=add_generation_prompt,
        )
