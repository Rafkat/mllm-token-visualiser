from types import SimpleNamespace

import pytest

from mllm_tokens.adapters.lfm3_omni import Lfm3OmniAdapter
from mllm_tokens.registry import get_adapter_class, resolve_adapter_class


def text_config(**overrides):
    # LFM3-Omni-2B's layer pattern: 13 conv, 6 full_attention and 5
    # sliding_attention layers; four KV heads of 128.
    pattern = (
        ["conv", "conv", "full_attention"]
        + [
            "conv",
            "sliding_attention",
            "conv",
            "full_attention",
        ]
        * 5
        + ["conv"]
    )
    values = {
        "layer_types": pattern,
        "num_hidden_layers": len(pattern),
        "num_attention_heads": 16,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "hidden_size": 2048,
        "sliding_window": 16,
    }
    return SimpleNamespace(**(values | overrides))


def adapter(**overrides):
    config = SimpleNamespace(text_config=text_config(**overrides))
    return Lfm3OmniAdapter("LiquidAI/LFM3-Omni-2B", None, config)


@pytest.mark.parametrize(
    ("positions", "layer_positions"),
    # Measured on a small LFM3 decoder with this layout and a 16-token window
    # (Transformers 5.26 DynamicCache): sliding layers keep 15 positions.
    [(8, 88), (15, 165), (16, 171), (17, 177), (40, 315)],
)
def test_kv_cache_matches_a_measured_cache(positions, layer_positions) -> None:
    per_layer_position = 2 * 4 * 128 * 2  # K and V, bfloat16

    total = adapter()._kv_cache_bytes(positions, "bfloat16")

    assert total == layer_positions * per_layer_position


def test_kv_cache_rate_and_dimensions() -> None:
    lfm3 = adapter(sliding_window=256)

    assert lfm3._kv_cache_bytes_per_token("bfloat16") == 11 * 2048
    dims = lfm3._kv_cache_dimensions("bfloat16")
    assert (dims["full_attention_layers"], dims["sliding_attention_layers"]) == (6, 5)
    assert dims["cached_layers"] == 11 and dims["sliding_window"] == 256


def test_processor_is_loaded_without_the_codec(monkeypatch) -> None:
    import transformers.dynamic_module_utils as dynamic
    from transformers import ProcessorMixin

    class FakeProcessor(ProcessorMixin):
        attributes = []
        codec_loaded = False

        def __init__(self, **kwargs):
            self.kwargs = kwargs

        @classmethod
        def get_processor_dict(cls, *args, **kwargs):
            cls.codec_loaded = True  # the codec download this must skip
            return {}, kwargs

        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            processor_dict, _ = cls.get_processor_dict(model_id)
            return cls(**processor_dict)

    def parent_dict(cls, *args, **kwargs):
        return {"audio_tokenizer_subfolder": "audio_tokenizer", "x": 1}, kwargs

    monkeypatch.setattr(ProcessorMixin, "get_processor_dict", classmethod(parent_dict))
    monkeypatch.setattr(
        dynamic, "get_class_from_dynamic_module", lambda name, model: FakeProcessor
    )

    processor = Lfm3OmniAdapter.load_processor("m", trust_remote_code=True)

    assert processor.kwargs == {"x": 1}
    assert not FakeProcessor.codec_loaded
    assert type(processor).__name__ == "FakeProcessor"
    assert Lfm3OmniAdapter.load_processor("m") is None


def test_registry() -> None:
    config = SimpleNamespace(model_type="lfm3_omni")

    assert resolve_adapter_class("local/path", config) is Lfm3OmniAdapter
    assert get_adapter_class("LiquidAI/LFM3-Omni-2B") is Lfm3OmniAdapter
