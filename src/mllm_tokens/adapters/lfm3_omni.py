from typing import Any

from mllm_tokens.adapters.base import SOUNDTRACK_OPTION
from mllm_tokens.adapters.qwen_adapter import QwenAdapter
from mllm_tokens.inputs import Message
from mllm_tokens.report import TokenReport


class Lfm3OmniAdapter(QwenAdapter):
    """LiquidAI LFM3-Omni (``lfm3_omni``): text, images, video, and audio.

    The checkpoint's processor (``Lfm3OmniProcessor``, remote code) expands
    one placeholder per item: images and video frames are Qwen-style patch
    grids (each 2 x 2 block of 16 px patches is one token), video is sampled
    at 2 fps (4 to 384 frames), and audio comes from 128-bin mel features.
    The decoder mixes ``conv`` layers (a fixed-size state), ``sliding_attention``
    layers (at most ``sliding_window - 1`` cached positions), and
    ``full_attention`` layers.
    """

    OPTIONS = (*QwenAdapter.OPTIONS, SOUNDTRACK_OPTION)
    # Measured on LFM3-Omni-2B (scripts/frame_count_check.py).
    ACTIVATION_VECTORS_PER_TOKEN = 28.8
    ASSUMPTIONS = QwenAdapter.ASSUMPTIONS + (
        "Processed with the checkpoint's processor defaults, as in the model "
        "card: video at 2 fps (4 to 384 frames) without its soundtrack "
        "(use_audio_in_video=False) unless the soundtrack option is given; "
        "then the processor puts each video's audio after its frame groups "
        "(load_audio_from_video and use_audio_in_video).",
        "The processor is loaded without its LiquidCodec audio tokenizer, "
        "which only decodes generated speech and has its own weights.",
        "KV cache: full_attention layers keep every position and "
        "sliding_attention layers at most sliding_window - 1; the fixed-size "
        "state of the conv layers is not included.",
    )

    @classmethod
    def load_processor(
        cls, model_id: str, *, trust_remote_code: bool = False, **kwargs: Any
    ) -> Any:
        if not trust_remote_code:
            return None  # AutoProcessor raises the usual remote-code error
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        base = get_class_from_dynamic_module(
            "processing_lfm3_omni.Lfm3OmniProcessor", model_id
        )

        class WithoutCodec(base):  # type: ignore[misc, valid-type]
            @classmethod
            def get_processor_dict(klass, *args: Any, **options: Any):
                # Skip the codec loading in Lfm3OmniProcessor.get_processor_dict:
                # it downloads the audio tokenizer's weights.
                processor_dict, rest = super(base, klass).get_processor_dict(
                    *args, **options
                )
                processor_dict.pop("audio_tokenizer_subfolder", None)
                return processor_dict, rest

        WithoutCodec.__name__ = WithoutCodec.__qualname__ = base.__name__
        return WithoutCodec.from_pretrained(model_id, trust_remote_code=True, **kwargs)

    def analyze(
        self,
        messages: list[Message],
        *,
        add_generation_prompt: bool = True,
        kv_cache_dtype: str = "bfloat16",
    ) -> TokenReport:
        normalized_messages = self._normalize_messages(messages)
        soundtracks, soundtrack_warnings = self._soundtrack_keys(messages)

        template_kwargs = self._video_template_kwargs(normalized_messages)
        if soundtracks:
            videos = len(self._build_media_sources(messages, "video"))
            if len(soundtracks) != videos:
                # use_audio_in_video pairs every video with an audio clip.
                raise ValueError(
                    "LFM3-Omni counts soundtracks for all videos or none: "
                    + " ".join(soundtrack_warnings)
                )
            template_kwargs = {
                "load_audio_from_video": True,
                "processor_kwargs": {
                    **template_kwargs.get("processor_kwargs", {}),
                    "use_audio_in_video": True,
                },
            }
            soundtrack_warnings = ()

        inputs = self.processor.apply_chat_template(
            normalized_messages,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            return_dict=True,
            return_tensors="pt",
            **template_kwargs,
        )

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"].bool()
        tokens = {
            modality: getattr(self.processor, f"{modality}_token", default)
            for modality, default in (
                ("image", "<|image|>"),
                ("video", "<|video|>"),
                ("audio", "<|audio|>"),
            )
        }

        video_segments = self._build_grid_segments(messages, inputs, "video")
        if soundtracks:
            audio_segments = self._soundtrack_audio_segments(
                messages,
                input_ids,
                attention_mask,
                audio_token=tokens["audio"],
                video_counts=[segment.tokens for segment in video_segments],
                video_token=tokens["video"],
                keys=soundtracks,
            )
        else:
            audio_segments = self._build_placeholder_segments(
                messages,
                input_ids,
                attention_mask,
                modality="audio",
                token=tokens["audio"],
            )

        segments = self._sort_segments(
            self._build_text_segments(messages),
            self._build_grid_segments(messages, inputs, "image"),
            video_segments,
            audio_segments,
        )

        return self._build_report(
            input_ids=input_ids,
            attention_mask=attention_mask,
            segments=segments,
            kv_cache_dtype=kv_cache_dtype,
            messages=messages,
            media_masks={
                modality: self._placeholder_mask(input_ids, modality, token)
                for modality, token in tokens.items()
            },
            media_properties={
                **self._grid_properties(messages, inputs, "image"),
                **self._grid_properties(messages, inputs, "video"),
            },
            add_generation_prompt=add_generation_prompt,
            warnings=soundtrack_warnings,
        )

    def _attention_layers(self) -> tuple[int, int, int | None]:
        """(full_attention layers, sliding_attention layers, sliding window)."""
        config = self._kv_cache_config()
        layer_types = list(getattr(config, "layer_types", None) or [])
        full = layer_types.count("full_attention")
        sliding = layer_types.count("sliding_attention")
        window = getattr(config, "sliding_window", None)
        if not layer_types:
            full, sliding = config.num_hidden_layers, 0
        return full, sliding, window if isinstance(window, int) else None

    def _bytes_per_layer_position(self, dtype: str) -> int:
        config = self._kv_cache_config()
        heads = getattr(config, "num_key_value_heads", config.num_attention_heads)
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        return 2 * heads * head_dim * self._dtype_bytes(dtype)

    def _kv_cache_bytes(self, total_tokens: int, dtype: str) -> int:
        full, sliding, window = self._attention_layers()
        kept = total_tokens if window is None else min(total_tokens, window - 1)
        return self._bytes_per_layer_position(dtype) * (
            full * total_tokens + sliding * kept
        )

    def _kv_cache_bytes_per_token(self, dtype: str) -> int:
        """Bytes per position while the context is shorter than the window."""
        full, sliding, _ = self._attention_layers()
        return self._bytes_per_layer_position(dtype) * (full + sliding)

    def _kv_cache_dimensions(self, dtype: str) -> dict[str, int]:
        dims = super()._kv_cache_dimensions(dtype)
        full, sliding, window = self._attention_layers()
        dims.update(full_attention_layers=full, sliding_attention_layers=sliding)
        dims["cached_layers"] = full + sliding
        if window is not None:
            dims["sliding_window"] = window
        return dims
