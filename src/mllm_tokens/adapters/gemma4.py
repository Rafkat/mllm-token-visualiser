from typing import Any

from mllm_tokens.adapters.base import MediaModality, ModelAdapter
from mllm_tokens.inputs import Audio, Message
from mllm_tokens.report import TokenReport, TokenSegment

# Fallback only, for configurations without an ``audio_config`` attribute.
# Official checkpoints set ``audio_config`` for E2B, E4B, and 12B and leave it
# null for 26B-A4B and 31B (checked against their config.json, 2026-11-27).
GEMMA_AUDIO_VARIANTS = ("e2b", "e4b", "12b")
_MISSING = object()


GEMMA_PLACEHOLDERS = {
    "image": "<|image|>",
    "video": "<|video|>",
    "audio": "<|audio|>",
}


class Gemma4Adapter(ModelAdapter):
    ASSUMPTIONS = (
        "Audio support is read from config.audio_config: a checkpoint has an "
        "audio encoder when it is set. Without that attribute it is inferred "
        "from the model ID (e2b, e4b, 12b), with a warning.",
        "The Gemma 4 KV-cache estimate uses config.head_dim (256) for every "
        "layer. Full-attention layers (global_head_dim 512), layers that share "
        "another layer's KV cache, and the sliding window are not modelled, so "
        "the estimate can be too high or too low.",
    )

    def analyze(
        self,
        messages: list[Message],
        *,
        add_generation_prompt: bool = True,
        kv_cache_dtype: str = "bfloat16",
    ) -> TokenReport:
        normalized_messages = self._normalize_messages(messages)

        supports_audio, audio_reason, inferred = self._audio_support()

        if not supports_audio:
            self._check_audio_input(normalized_messages, audio_reason)

        has_audio = any(
            isinstance(item, Audio) for message in messages for item in message.content
        )
        warnings: tuple[str, ...] = ()
        if inferred and has_audio:
            warnings = (
                "Audio support was inferred from the model ID because the config "
                "has no audio_config attribute.",
            )

        inputs = self.processor.apply_chat_template(
            normalized_messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
        )

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"].bool()

        audio_segments = (
            self._build_placeholder_segments(
                messages,
                input_ids,
                attention_mask,
                modality="audio",
                token=getattr(self.processor, "audio_token", "<|audio|>"),
            )
            if supports_audio
            else ()
        )
        segments = self._sort_segments(
            self._build_text_segments(messages),
            self._build_position_segments(messages, inputs, "image"),
            self._build_position_segments(messages, inputs, "video"),
            audio_segments,
        )

        return self._build_report(
            input_ids=input_ids,
            attention_mask=attention_mask,
            segments=segments,
            kv_cache_dtype=kv_cache_dtype,
            messages=messages,
            media_masks=self._gemma_media_masks(input_ids, supports_audio),
            media_properties={
                **self._position_properties(messages, inputs, "image"),
                **self._position_properties(messages, inputs, "video"),
            },
            add_generation_prompt=add_generation_prompt,
            warnings=warnings,
        )

    def _audio_support(self) -> tuple[bool, str, bool]:
        """Return (has an audio encoder, reason, inferred from the model ID)."""
        audio_config = getattr(self.config, "audio_config", _MISSING)
        if audio_config is not _MISSING:
            if audio_config is None:
                return False, "config.audio_config is null: no audio encoder", False
            return True, "config.audio_config is set", False

        normalized = self.model_id.lower()
        supports_audio = any(variant in normalized for variant in GEMMA_AUDIO_VARIANTS)
        reason = (
            "the config has no audio_config and the model ID names no audio "
            "variant (e2b, e4b, 12b)"
        )
        return supports_audio, reason, True

    def _build_position_segments(
        self,
        messages: list[Message],
        inputs: Any,
        modality: MediaModality,
    ) -> tuple[TokenSegment, ...]:
        sources = self._build_media_sources(messages, modality)
        position_key = f"{modality}_position_ids"
        position_ids = inputs.get(position_key)

        if position_ids is None:
            token_counts = []
        else:
            media_processor = getattr(self.processor, f"{modality}_processor")
            pooling_area = media_processor.pooling_kernel_size**2
            valid_positions = position_ids[..., 0] >= 0
            valid_positions = valid_positions.reshape(valid_positions.shape[0], -1)
            token_counts = [
                int(valid_count.item()) // pooling_area
                for valid_count in valid_positions.sum(dim=1)
            ]

        return self._build_segments_from_counts(
            sources,
            token_counts,
            source_name=position_key,
        )

    def _gemma_media_masks(
        self, input_ids: Any, supports_audio: bool
    ) -> dict[str, Any]:
        modalities: tuple[MediaModality, ...] = ("image", "video")
        if supports_audio:
            modalities += ("audio",)

        return {
            modality: self._placeholder_mask(
                input_ids, modality, GEMMA_PLACEHOLDERS[modality]
            )
            for modality in modalities
        }

    def _position_properties(
        self,
        messages: list[Message],
        inputs: Any,
        modality: MediaModality,
    ) -> dict[tuple[int, int], dict[str, Any]]:
        position_ids = inputs.get(f"{modality}_position_ids")
        if position_ids is None:
            return {}

        media_processor = getattr(self.processor, f"{modality}_processor", None)
        pooling = getattr(media_processor, "pooling_kernel_size", None)
        valid = (position_ids[..., 0] >= 0).reshape(position_ids.shape[0], -1)

        properties = {}
        sources = self._build_media_sources(messages, modality)
        for index, source in enumerate(sources[: position_ids.shape[0]]):
            item: dict[str, Any] = {"patches": int(valid[index].sum().item())}
            if isinstance(pooling, int):
                item["pooling_kernel_size"] = pooling
            if modality == "video" and position_ids.ndim == 4:
                item["frames_sampled"] = int(position_ids.shape[1])
            properties[(source.message_index, source.content_index)] = item

        return properties

    def _kv_cache_config(self) -> Any:
        return self.config.text_config
