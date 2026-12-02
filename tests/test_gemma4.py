from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from mllm_tokens import Audio, Image, Message, Text, TokenSegment, Video
from mllm_tokens.adapters.gemma4 import (
    Gemma4Adapter,
    Gemma4UnifiedAdapter,
    _patches_per_item,
    gemma4_kv_layers,
)

WITH_AUDIO = SimpleNamespace(audio_config=SimpleNamespace(model_type="gemma4_audio"))
WITHOUT_AUDIO = SimpleNamespace(audio_config=None)
NO_AUDIO_ATTRIBUTE = SimpleNamespace()


def make_processor(media: str = "all") -> Mock:
    """Fake processor output for all four modalities, "audio" only, or "none"."""
    tokenizer = Mock()
    tokenizer.encode.side_effect = lambda text, **_: text.split()
    tokenizer.convert_tokens_to_ids.return_value = 42
    processor = Mock(
        tokenizer=tokenizer,
        image_processor=Mock(pooling_kernel_size=2),
        video_processor=Mock(pooling_kernel_size=2),
        audio_token="<|audio|>",
    )
    input_ids = torch.zeros((1, 60), dtype=torch.int64)
    if media != "none":
        input_ids[0, 20:30] = 42
    output = {
        "input_ids": input_ids,
        "attention_mask": torch.ones((1, 60), dtype=torch.int64),
    }
    processor.apply_chat_template.return_value = output
    if media != "all":
        return processor

    image_positions = torch.full((1, 20, 2), -1, dtype=torch.int64)
    image_positions[0, :16] = 0
    video_positions = torch.full((1, 2, 20, 2), -1, dtype=torch.int64)
    video_positions[0, :, :16] = 0
    output["image_position_ids"] = image_positions
    output["video_position_ids"] = video_positions
    return processor


def make_adapter(model_id: str, config, media: str = "audio") -> Gemma4Adapter:
    adapter = Gemma4Adapter(model_id, make_processor(media), config)
    adapter._kv_cache_bytes = Mock(side_effect=lambda total, dtype: total * 1024)
    return adapter


def test_gemma4_builds_all_modality_segments() -> None:
    adapter = make_adapter("google/gemma-4-e4b-it", WITH_AUDIO, media="all")

    report = adapter.analyze(
        [
            Message.user(
                Text("Describe everything"),
                Image("image.jpg"),
                Audio("audio.wav"),
                Video("video.mp4"),
            )
        ]
    )

    assert report.segments == (
        TokenSegment(0, 0, "user", "text", 2),
        TokenSegment(0, 1, "user", "image", 4),
        TokenSegment(0, 2, "user", "audio", 10),
        TokenSegment(0, 3, "user", "video", 8),
    )
    assert report.template_tokens == 36
    assert report.total_tokens == (
        report.text_tokens
        + report.image_tokens
        + report.video_tokens
        + report.audio_tokens
        + report.template_tokens
    )


def test_gemma4_unified_counts_pooled_position_rows_as_tokens() -> None:
    # The 12B processor returns one row per soft token (patches already merged
    # 3x3), so rows are not divided by pooling_kernel_size**2.
    processor = make_processor("all")
    processor.image_processor.pooling_kernel_size = 3
    processor.video_processor.pooling_kernel_size = 3
    adapter = Gemma4UnifiedAdapter("google/gemma-4-12B-it", processor, WITH_AUDIO)
    adapter._kv_cache_bytes = Mock(side_effect=lambda total, dtype: total * 1024)

    report = adapter.analyze(
        [
            Message.user(
                Text("Describe"),
                Image("image.jpg"),
                Audio("audio.wav"),
                Video("video.mp4"),
            )
        ]
    )

    assert report.image_tokens == 16
    assert report.video_tokens == 32
    image, _, video = report.media
    assert image.properties == {"patches": 16}
    assert video.properties == {
        "patches": 32,
        "frames_sampled": 2,
        "tokens_per_frame": 16,
    }


AUDIO_MESSAGE = [Message.user(Text("Transcribe this"), Audio("audio.wav"))]
FALLBACK_WARNING = (
    "Audio support was inferred from the model ID because the config has no "
    "audio_config attribute."
)


def test_audio_config_enables_audio_for_any_model_id() -> None:
    # A local path or renamed fine-tune has no variant name in its ID.
    adapter = make_adapter("/models/my-gemma-finetune", WITH_AUDIO)

    report = adapter.analyze(AUDIO_MESSAGE)

    assert report.audio_tokens == 10
    assert FALLBACK_WARNING not in report.warnings


def test_null_audio_config_rejects_audio_even_for_audio_variant_names() -> None:
    adapter = make_adapter("org/gemma-4-e4b-it-text-only", WITHOUT_AUDIO)

    with pytest.raises(ValueError, match=r"audio \(config.audio_config is null"):
        adapter.analyze(AUDIO_MESSAGE)


def test_null_audio_config_rejects_audio_for_large_checkpoints() -> None:
    adapter = make_adapter("google/gemma-4-31B-it", WITHOUT_AUDIO)

    with pytest.raises(ValueError, match="Not supported input type: audio"):
        adapter.analyze(AUDIO_MESSAGE)


def test_missing_audio_config_falls_back_to_model_id_with_warning() -> None:
    adapter = make_adapter("google/gemma-4-E4B-it", NO_AUDIO_ATTRIBUTE)

    report = adapter.analyze(AUDIO_MESSAGE)

    assert report.audio_tokens == 10
    assert FALLBACK_WARNING in report.warnings


def test_missing_audio_config_and_non_audio_name_rejects_audio() -> None:
    adapter = make_adapter("google/gemma-4-26B-A4B-it", NO_AUDIO_ATTRIBUTE)

    with pytest.raises(ValueError, match="names no audio variant"):
        adapter.analyze(AUDIO_MESSAGE)


def test_fallback_warning_only_appears_with_audio_input() -> None:
    adapter = make_adapter("google/gemma-4-E4B-it", NO_AUDIO_ATTRIBUTE, media="none")

    report = adapter.analyze([Message.user(Text("Hello"))])

    assert FALLBACK_WARNING not in report.warnings


# Gemma 4 KV-cache layouts, from the checkpoints' config.json (text_config).
def e4b_text_config(**overrides):
    values = {
        "num_hidden_layers": 42,
        "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 7,
        "num_kv_shared_layers": 18,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": None,
        "attention_k_eq_v": False,
        "head_dim": 256,
        "global_head_dim": 512,
        "sliding_window": 512,
    }
    return SimpleNamespace(**(values | overrides))


def gemma31b_text_config():
    return e4b_text_config(
        num_hidden_layers=60,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 10,
        num_kv_shared_layers=0,
        num_attention_heads=32,
        num_key_value_heads=16,
        num_global_key_value_heads=4,
        attention_k_eq_v=True,
        sliding_window=1024,
    )


def kv_adapter(text_config) -> Gemma4Adapter:
    return Gemma4Adapter(
        "google/gemma-4", Mock(), SimpleNamespace(text_config=text_config)
    )


def test_e4b_kv_layers_skip_shared_layers_and_use_global_head_dim() -> None:
    layers = gemma4_kv_layers(e4b_text_config(), dtype_bytes=2)
    cached = [layer for layer in layers if not layer.shared]

    # The last 18 of 42 layers reuse earlier caches; 4 of the first 24 are full.
    assert len(cached) == 24
    assert sum(layer.window is None for layer in cached) == 4
    full = next(layer for layer in cached if layer.window is None)
    sliding = next(layer for layer in cached if layer.window is not None)
    assert (full.head_dim, full.num_key_value_heads, full.bytes_per_position) == (
        512,
        2,
        4096,
    )
    assert (sliding.head_dim, sliding.bytes_per_position, sliding.window) == (
        256,
        2048,
        512,
    )


def test_e4b_kv_bytes_cap_sliding_layers_at_window() -> None:
    adapter = kv_adapter(e4b_text_config())

    # Short context: every cached layer grows.
    assert adapter._kv_cache_bytes_per_token("bfloat16") == 4 * 4096 + 20 * 2048
    assert adapter._kv_cache_bytes(100, "bfloat16") == 100 * 57344
    # Long context: sliding layers keep sliding_window - 1 = 511 positions.
    assert adapter._kv_cache_bytes(2220, "bfloat16") == (
        4 * 4096 * 2220 + 20 * 2048 * 511
    )


def test_31b_full_layers_use_global_key_value_heads() -> None:
    adapter = kv_adapter(gemma31b_text_config())

    # 10 full layers: 4 KV heads x 512; 50 sliding layers: 16 KV heads x 256.
    assert adapter._kv_cache_bytes_per_token("bfloat16") == (
        10 * 2 * 4 * 512 * 2 + 50 * 2 * 16 * 256 * 2
    )
    assert adapter._kv_cache_bytes(100_000, "bfloat16") == (
        10 * 8192 * 100_000 + 50 * 16384 * 1023
    )
    dims = adapter._kv_cache_dimensions("bfloat16")
    assert dims == {
        "cached_layers": 60,
        "kv_shared_layers": 0,
        "dtype_bytes": 2,
        "full_attention_layers": 10,
        "full_head_dim": 512,
        "full_num_key_value_heads": 4,
        "sliding_attention_layers": 50,
        "sliding_head_dim": 256,
        "sliding_num_key_value_heads": 16,
        "sliding_window": 1024,
    }


class PerLayer(SimpleNamespace):
    pass


def test_per_layer_config_of_new_transformers_matches_global_fields() -> None:
    # transformers >= 5.15 resolves per-layer values and refuses head_dim.
    old = e4b_text_config()
    new = e4b_text_config(
        per_layer_config=[
            PerLayer(
                head_dim=512 if kind == "full_attention" else 256,
                num_key_value_heads=2,
            )
            for kind in old.layer_types
        ],
        kv_sharing_modes=[None] * 24 + ["reuse"] * 18,
    )
    del new.head_dim, new.global_head_dim, new.num_global_key_value_heads

    assert gemma4_kv_layers(new, 2) == gemma4_kv_layers(old, 2)


def test_report_kv_fields_use_layer_aware_total() -> None:
    adapter = make_adapter("google/gemma-4-e4b-it", WITH_AUDIO)
    adapter.config.text_config = e4b_text_config()
    del adapter._kv_cache_bytes  # use the real per-layer estimate

    report = adapter.analyze(AUDIO_MESSAGE)

    total = report.total_tokens
    assert report.kv_cache_bytes == 57344 * total  # 60 tokens: below the window
    assert report.kv_cache_bytes_per_token == 57344
    assert sum(report.kv_cache_bytes_by_kind().values()) == report.kv_cache_bytes
    assert report.metadata["kv_cache"]["cached_layers"] == 24


@pytest.mark.parametrize(
    ("rows", "frames", "expected"),
    [
        # transformers <= 5.18: [videos, frames, patches, 2]
        (torch.zeros((1, 3, 4, 2)), None, [(12, 3)]),
        # transformers >= 5.19: frames of all videos concatenated
        (torch.zeros((5, 4, 2)), torch.tensor([2, 3]), [(8, 2), (12, 3)]),
    ],
)
def test_video_patches_per_item_handle_both_layouts(rows, frames, expected) -> None:
    inputs = {"video_position_ids": rows}
    if frames is not None:
        inputs["num_frames_per_video"] = frames

    assert _patches_per_item(inputs, "video") == expected
