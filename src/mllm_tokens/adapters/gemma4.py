from dataclasses import dataclass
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
    # The video processor's fixed num_frames=32 overrides fps, so only an
    # exact frame count can be set.
    OPTIONS = ("num_frames",)
    # Measured on gemma-4-E2B-it (scripts/frame_count_check.py).
    ACTIVATION_VECTORS_PER_TOKEN = 77.6
    # Gemma4Processor returns one position row per 16 px patch, pooled into
    # soft tokens by the model (pooling_kernel_size**2 patches per token).
    POSITIONS_ARE_POOLED = False

    ASSUMPTIONS = (
        "Audio support is read from config.audio_config: a checkpoint has an "
        "audio encoder when it is set. Without that attribute it is inferred "
        "from the model ID (e2b, e4b, 12b), with a warning.",
        "Gemma 4 KV cache is summed per layer: full-attention layers use their "
        "own head_dim and KV heads (global_head_dim, num_global_key_value_heads), "
        "layers that reuse another layer's KV cache (num_kv_shared_layers) add "
        "nothing, and sliding-window layers keep at most sliding_window - 1 "
        "positions, as transformers' DynamicCache does. kv_cache_bytes_per_token "
        "is the average over this context.",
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
            **self._video_template_kwargs(normalized_messages),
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
            pooling_area = self._pooling_area(modality)
            token_counts = [
                patches // pooling_area
                for patches, _ in _patches_per_item(inputs, modality)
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

        properties = {}
        sources = self._build_media_sources(messages, modality)
        for source, (patches, frames) in zip(
            sources, _patches_per_item(inputs, modality), strict=False
        ):
            item: dict[str, Any] = {"patches": patches}
            if isinstance(pooling, int) and not self.POSITIONS_ARE_POOLED:
                item["pooling_kernel_size"] = pooling
            if frames is not None:
                item["frames_sampled"] = frames
            properties[(source.message_index, source.content_index)] = item

        return properties

    def _pooling_area(self, modality: MediaModality) -> int:
        """Valid ``*_position_ids`` rows per soft token."""
        if self.POSITIONS_ARE_POOLED:
            return 1
        media_processor = getattr(self.processor, f"{modality}_processor")
        return media_processor.pooling_kernel_size**2

    def _kv_cache_config(self) -> Any:
        return self.config.text_config

    def _kv_cache_layers(self, dtype: str) -> list["KVLayer"]:
        """Cache-owning decoder layers, with bytes per cached position."""
        dtype_bytes = self._dtype_bytes(dtype)
        return [
            layer
            for layer in gemma4_kv_layers(self._kv_cache_config(), dtype_bytes)
            if not layer.shared
        ]

    def _kv_cache_bytes(self, total_tokens: int, dtype: str) -> int:
        return sum(
            layer.bytes_per_position * layer.cached_positions(total_tokens)
            for layer in self._kv_cache_layers(dtype)
        )

    def _kv_cache_bytes_per_token(self, dtype: str) -> int:
        """Bytes per position while the context is shorter than the window."""
        return sum(layer.bytes_per_position for layer in self._kv_cache_layers(dtype))

    def _kv_cache_dimensions(self, dtype: str) -> dict[str, int]:
        config = self._kv_cache_config()
        layers = gemma4_kv_layers(config, self._dtype_bytes(dtype))
        cached = [layer for layer in layers if not layer.shared]
        dims = {
            "cached_layers": len(cached),
            "kv_shared_layers": len(layers) - len(cached),
            "dtype_bytes": self._dtype_bytes(dtype),
        }
        for prefix, sliding in (("full", False), ("sliding", True)):
            group = [layer for layer in cached if (layer.window is not None) == sliding]
            dims[f"{prefix}_attention_layers"] = len(group)
            if group:
                dims[f"{prefix}_head_dim"] = max(layer.head_dim for layer in group)
                dims[f"{prefix}_num_key_value_heads"] = max(
                    layer.num_key_value_heads for layer in group
                )
        if isinstance(config.sliding_window, int):
            dims["sliding_window"] = config.sliding_window
        return dims


class Gemma4UnifiedAdapter(Gemma4Adapter):
    """Gemma 4 12B (``model_type`` ``gemma4_unified``).

    Its processor merges each 3x3 block of 16 px patches into one 48 px patch
    before the model sees it, so every valid ``*_position_ids`` row is one
    soft token (padding rows are -1). Audio is raw 16 kHz samples, one token
    per 640 samples (25 per second), counted from the placeholders. The text
    decoder has the same KV-cache layout fields as the other Gemma 4 models.
    """

    POSITIONS_ARE_POOLED = True
    ACTIVATION_VECTORS_PER_TOKEN = None  # not measured


@dataclass(frozen=True, slots=True)
class KVLayer:
    layer_type: str
    head_dim: int
    num_key_value_heads: int
    shared: bool
    window: int | None
    dtype_bytes: int

    @property
    def bytes_per_position(self) -> int:
        """Keys and values for one cached position of this layer."""
        return 2 * self.num_key_value_heads * self.head_dim * self.dtype_bytes

    def cached_positions(self, total_tokens: int) -> int:
        """Positions kept after a context of ``total_tokens``.

        transformers' DynamicSlidingWindowLayer keeps the last
        ``sliding_window - 1`` positions.
        """
        if self.window is None:
            return total_tokens
        return min(total_tokens, self.window - 1)


def gemma4_kv_layers(config: Any, dtype_bytes: int) -> list[KVLayer]:
    """Per-layer KV-cache shapes of a Gemma 4 text config.

    Mirrors ``Gemma4TextAttention``: full-attention layers use
    ``global_head_dim`` and, with ``attention_k_eq_v``,
    ``num_global_key_value_heads``; the last ``num_kv_shared_layers`` layers
    reuse earlier layers' keys and values. transformers 5.15+ exposes the
    resolved values as ``config.per_layer_config[i]`` and refuses the
    ambiguous global ``head_dim``; older versions only have the global fields.
    """
    layer_types = list(config.layer_types)
    count = len(layer_types)
    sharing = getattr(config, "kv_sharing_modes", None)
    if sharing is None:
        first_shared = count - (getattr(config, "num_kv_shared_layers", 0) or 0)
        sharing = [None if i < first_shared else "reuse" for i in range(count)]
    per_layer = getattr(config, "per_layer_config", None)

    layers = []
    for index, layer_type in enumerate(layer_types):
        sliding = layer_type == "sliding_attention"
        if per_layer is not None:
            head_dim = per_layer[index].head_dim
            num_heads = per_layer[index].num_key_value_heads
        else:
            global_dim = getattr(config, "global_head_dim", None)
            head_dim = global_dim if not sliding and global_dim else config.head_dim
            use_global_heads = not sliding and getattr(
                config, "attention_k_eq_v", False
            )
            num_heads = (
                config.num_global_key_value_heads
                if use_global_heads
                else config.num_key_value_heads
            )
        layers.append(
            KVLayer(
                layer_type=layer_type,
                head_dim=int(head_dim),
                num_key_value_heads=int(num_heads),
                shared=sharing[index] == "reuse",
                window=int(config.sliding_window) if sliding else None,
                dtype_bytes=dtype_bytes,
            )
        )
    return layers


def _patches_per_item(inputs: Any, modality: str) -> list[tuple[int, int | None]]:
    """Valid patches and frame count for each image or video, in order.

    transformers <= 5.18 returns one row per item (videos as
    ``[videos, frames, patches, 2]``). From 5.19, video rows are frames of all
    videos concatenated, with ``num_frames_per_video`` saying how many belong
    to each video.
    """
    position_ids = inputs.get(f"{modality}_position_ids")
    if position_ids is None:
        return []

    valid = (position_ids[..., 0] >= 0).reshape(position_ids.shape[0], -1)
    per_row = [int(count) for count in valid.sum(dim=1)]

    frames_per_video = inputs.get("num_frames_per_video")
    if modality == "video" and frames_per_video is not None and position_ids.ndim == 3:
        result, start = [], 0
        for frames in (int(n) for n in frames_per_video):
            result.append((sum(per_row[start : start + frames]), frames))
            start += frames
        return result

    frames = (
        int(position_ids.shape[1])
        if modality == "video" and position_ids.ndim == 4
        else None
    )
    return [(patches, frames) for patches in per_row]
