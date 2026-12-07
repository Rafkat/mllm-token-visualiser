from typing import Any

from mllm_tokens.adapters.qwen3_5 import Qwen3_5Adapter
from mllm_tokens.inputs import Message
from mllm_tokens.report import TokenReport, TokenSegment


class WeMMVideoAdapter(Qwen3_5Adapter):
    """Tencent WeMM-Video (``WeMMVideoForConditionalGeneration``).

    Its config says ``model_type: qwen3_5`` (the decoder is Qwen3.5's), but it
    adds a Whisper audio encoder and its own processor (``WeMMProcessor``,
    remote code). The processor builds Qwen-style placeholders: image and
    video patch grids (each 2 x 2 block is one token, video frames with
    timestamps) and ``<|audio_pad|>`` runs for audio.
    """

    ASSUMPTIONS = Qwen3_5Adapter.ASSUMPTIONS + (
        "Audio tokens per item come from the processor's media_metadata: the "
        "processor puts a timestamp before each second of audio, so one clip "
        "is several <|audio_pad|> runs; the timestamps count as template "
        "tokens.",
        "Processed with the checkpoint's processor defaults (processor_config "
        "wemm_defaults: video at 2 fps, 4 to 128 frames); video is counted "
        "without its soundtrack (use_audio_in_video=False, the processor "
        "default).",
    )

    def _video_template_kwargs(self, messages):
        # WeMMProcessor (remote code) takes processor arguments directly and
        # rejects processor_kwargs.
        return self._video_processor_kwargs(messages)

    def analyze(
        self,
        messages: list[Message],
        *,
        add_generation_prompt: bool = True,
        kv_cache_dtype: str = "bfloat16",
    ) -> TokenReport:
        normalized_messages = self._normalize_messages(messages)

        inputs = self.processor.apply_chat_template(
            normalized_messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
            **self._video_template_kwargs(normalized_messages),
        )

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"].bool()

        segments = self._sort_segments(
            self._build_text_segments(messages),
            self._build_grid_segments(messages, inputs, "image"),
            self._build_grid_segments(messages, inputs, "video"),
            self._build_audio_segments(messages, inputs),
        )

        return self._build_report(
            input_ids=input_ids,
            attention_mask=attention_mask,
            segments=segments,
            kv_cache_dtype=kv_cache_dtype,
            messages=messages,
            media_masks=self._qwen_media_masks(input_ids, ("image", "video", "audio")),
            media_properties={
                **self._grid_properties(messages, inputs, "image"),
                **self._grid_properties(messages, inputs, "video"),
            },
            add_generation_prompt=add_generation_prompt,
        )

    def _build_audio_segments(
        self, messages: list[Message], inputs: Any
    ) -> tuple[TokenSegment, ...]:
        """One segment per audio item, from the processor's media metadata.

        ``media_metadata`` lists every media item in prompt order, which is
        the order of the messages' items.
        """
        metadata = getattr(inputs, "media_metadata", None) or []
        counts = [
            int(item.get("audio_tokens", 0))
            for item in metadata
            if item.get("type") == "audio"
        ]
        return self._build_segments_from_counts(
            self._build_media_sources(messages, "audio"),
            counts,
            source_name="media_metadata audio items",
        )
