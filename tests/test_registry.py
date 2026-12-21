from types import SimpleNamespace

import pytest

from mllm_tokens.adapters.gemma4 import Gemma4Adapter, Gemma4UnifiedAdapter
from mllm_tokens.adapters.minicpmo45 import MiniCPMo45Adapter
from mllm_tokens.adapters.nemotron import NemotronAdapter
from mllm_tokens.adapters.qwen3_5 import Qwen3_5Adapter, Qwen4Adapter
from mllm_tokens.adapters.qwen3omni import Qwen3OmniAdapter
from mllm_tokens.adapters.qwen3vl import Qwen3VLAdapter
from mllm_tokens.registry import get_adapter_class, resolve_adapter_class


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("Qwen/Qwen3-VL-8B-Instruct", Qwen3VLAdapter),
        ("jdopensource/JoyAI-VL-Interaction", Qwen3VLAdapter),
        ("MuyeHuang/DuplexOmni", Qwen3OmniAdapter),
        ("internlm/Sage-Interaction", MiniCPMo45Adapter),
        ("Qwen/qwen3-vl-4b-thinking", Qwen3VLAdapter),
        ("Qwen/Qwen3.5-9B", Qwen3_5Adapter),
        ("Qwen/Qwen3.6-35B-A3B", Qwen3_5Adapter),
        ("Qwen/Qwen3.8-27B", Qwen3_5Adapter),
        ("Qwen/Qwen4-35B-A3B", Qwen4Adapter),
        ("Qwen/Qwen3.8-Flash-Next", Qwen4Adapter),
        ("Qwen/Qwen3-Omni-30B-A3B-Instruct", Qwen3OmniAdapter),
        ("qwen/qwen3-omni-test", Qwen3OmniAdapter),
        ("openbmb/MiniCPM-o-4_5", MiniCPMo45Adapter),
        ("openbmb/minicpm-o-4_5", MiniCPMo45Adapter),
        ("google/gemma-4-e4b-it", Gemma4Adapter),
        ("google/gemma-4-12B-it", Gemma4UnifiedAdapter),
        ("nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8", NemotronAdapter),
    ],
)
def test_get_adapter_class(model_id, expected) -> None:
    assert get_adapter_class(model_id) == expected


def test_unsupported_model() -> None:
    with pytest.raises(ValueError, match="Unsupported model"):
        get_adapter_class("OpenAI/ChatGPT")


@pytest.mark.parametrize(
    ("model_type", "expected"),
    [
        ("qwen3_vl", Qwen3VLAdapter),
        ("qwen3_vl_moe", Qwen3VLAdapter),
        ("qwen3_5", Qwen3_5Adapter),
        ("qwen3_5_moe", Qwen3_5Adapter),
        ("qwen4", Qwen4Adapter),
        ("qwen4_moe", Qwen4Adapter),
        ("qwen4_exp", Qwen4Adapter),
        ("qwen3_omni_moe", Qwen3OmniAdapter),
        ("gemma4", Gemma4Adapter),
        ("gemma4_unified", Gemma4UnifiedAdapter),
        ("NemotronH_Nano_Omni_Reasoning_V3", NemotronAdapter),
    ],
)
def test_resolve_adapter_class_uses_model_type_for_local_paths(
    model_type, expected
) -> None:
    config = SimpleNamespace(model_type=model_type)

    assert resolve_adapter_class("/models/my-finetune", config) == expected


def test_model_type_takes_precedence_over_model_id() -> None:
    config = SimpleNamespace(model_type="gemma4")

    assert resolve_adapter_class("org/qwen3-vl-named", config) == Gemma4Adapter


@pytest.mark.parametrize("version", ["4.5", 4.5])
def test_minicpmo_matches_supported_version(version) -> None:
    config = SimpleNamespace(model_type="minicpmo", version=version)

    assert resolve_adapter_class("/models/minicpm", config) == MiniCPMo45Adapter


def test_minicpmo_rejects_unvalidated_version() -> None:
    config = SimpleNamespace(model_type="minicpmo", version=2.6)

    with pytest.raises(ValueError, match=r"config\.model_type='minicpmo'"):
        resolve_adapter_class("openbmb/MiniCPM-o-2_6", config)


def test_resolve_adapter_class_falls_back_to_model_id() -> None:
    config = SimpleNamespace(model_type="custom_remote_type")

    assert resolve_adapter_class("Qwen/Qwen3-VL-8B-Instruct", config) == Qwen3VLAdapter
    assert resolve_adapter_class("Qwen/Qwen3-VL-8B-Instruct") == Qwen3VLAdapter


def test_resolve_adapter_class_reports_unknown_model_type() -> None:
    config = SimpleNamespace(model_type="llama")

    with pytest.raises(
        ValueError,
        match=r"Unsupported model: '/models/x' \(config\.model_type='llama'\)",
    ):
        resolve_adapter_class("/models/x", config)


def test_qwen3_5_counts_full_attention_layers_only() -> None:
    pattern = ["linear_attention"] * 3 + ["full_attention"]
    by_types = SimpleNamespace(num_hidden_layers=32, layer_types=pattern * 8)
    by_interval = SimpleNamespace(
        num_hidden_layers=40, layer_types=None, full_attention_interval=4
    )
    uniform = SimpleNamespace(num_hidden_layers=12)

    assert Qwen3_5Adapter._num_kv_cache_layers(by_types) == 8
    assert Qwen3_5Adapter._num_kv_cache_layers(by_interval) == 10
    assert Qwen3_5Adapter._num_kv_cache_layers(uniform) == 12


def qwen4_text_config(**overrides):
    # The layout of the small decoder measured with Transformers 5.26: two
    # indexed_attention layers in eight, two KV heads of 256, and an indexer
    # caching one 128-wide key per four positions.
    values = {
        "num_hidden_layers": 8,
        "layer_types": (["linear_attention"] * 3 + ["indexed_attention"]) * 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "hidden_size": 256,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
    }
    return SimpleNamespace(**(values | overrides))


def test_qwen4_kv_cache_matches_a_measured_cache() -> None:
    adapter = Qwen4Adapter(
        "Qwen/Qwen4-35B-A3B", None, SimpleNamespace(text_config=qwen4_text_config())
    )

    # Measured: the cache grows by 4,224 bytes per position (bfloat16).
    assert adapter._kv_cache_bytes_per_token("bfloat16") == 4224
    assert (
        adapter._kv_cache_bytes(128, "bfloat16")
        - adapter._kv_cache_bytes(64, "bfloat16")
        == 64 * 4224
    )
    # 256 positions: keys and values, plus 64 compressed indexer keys.
    assert adapter._kv_cache_bytes(256, "bfloat16") == 256 * 4096 + 64 * 2 * 256


def test_qwen4_without_an_indexer_counts_keys_and_values() -> None:
    config = qwen4_text_config(indexer_compress_ratio=None)
    adapter = Qwen4Adapter("m", None, SimpleNamespace(text_config=config))

    assert adapter._kv_cache_bytes_per_token("bfloat16") == 4096
