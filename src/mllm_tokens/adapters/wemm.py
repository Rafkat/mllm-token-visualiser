from typing import Any

from mllm_tokens.adapters.base import SOUNDTRACK_OPTION, VIDEO_SAMPLING_OPTIONS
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

    ASSUMPTIONS = Qwen3_5Adapter.KV_ASSUMPTIONS + (
        "Audio tokens per item come from the processor's media_metadata: the "
        "processor puts a timestamp before each second of audio, so one clip "
        "is several <|audio_pad|> runs; the timestamps count as template "
        "tokens.",
        "Processed with the checkpoint's processor defaults (processor_config "
        "wemm_defaults: video at 2 fps, 4 to 128 frames); video is counted "
        "without its soundtrack (use_audio_in_video=False, the processor "
        "default) unless the soundtrack option is given; then the processor "
        "puts each second of the video's audio in that second's frame group, "
        "and its token count comes from media_metadata.",
    )
    OPTIONS = (*VIDEO_SAMPLING_OPTIONS, SOUNDTRACK_OPTION)
    # Measured on WeMM-Video-2B (scripts/frame_count_check.py).
    ACTIVATION_VECTORS_PER_TOKEN = 41.9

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
        soundtracks, soundtrack_warnings = self._soundtrack_keys(messages)
        for message_index, content_index in soundtracks:
            # WeMMProcessor reads use_audio_in_video per video item.
            item = normalized_messages[message_index]["content"][content_index]
            item["use_audio_in_video"] = True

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
            warnings=soundtrack_warnings,
        )

    def _build_audio_segments(
        self, messages: list[Message], inputs: Any
    ) -> tuple[TokenSegment, ...]:
        """One segment per audio item and per video soundtrack, from the
        processor's media metadata.

        ``media_metadata`` lists every media item in prompt order, which is
        the order of the messages' items; a video with its soundtrack has
        type ``video_audio``.
        """
        metadata = getattr(inputs, "media_metadata", None) or []
        sources = sorted(
            self._build_media_sources(messages, "audio")
            + self._build_media_sources(messages, "video"),
            key=lambda source: (source.message_index, source.content_index),
        )
        entries = [
            item
            for item in metadata
            if item.get("type") in ("audio", "video", "video_audio")
        ]
        if len(entries) != len(sources):
            raise ValueError(
                "Cannot match media_metadata with input items: processor "
                f"returned {len(entries)} audio and video entries, but "
                f"{len(sources)} items were provided."
            )
        return tuple(
            TokenSegment(
                message_index=source.message_index,
                content_index=source.content_index,
                role=source.role,
                modality="audio",
                tokens=int(item.get("audio_tokens", 0)),
            )
            for source, item in zip(sources, entries, strict=True)
            if source.modality == "audio" or item.get("type") == "video_audio"
        )
