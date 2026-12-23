from types import SimpleNamespace

import pytest

from mllm_tokens.fit import _gpu_budget
from mllm_tokens.gpu_memory import estimate_gpu_memory, fixed_state_bytes


def analyzer(hybrid):
    cfg = SimpleNamespace(
        model_type="qwen3_5_text" if hybrid else "qwen3_vl_text",
        hidden_size=2048,
        intermediate_size=6144,
        num_hidden_layers=24 if hybrid else 28,
        num_attention_heads=8 if hybrid else 16,
        num_key_value_heads=2 if hybrid else 8,
        head_dim=256 if hybrid else 128,
        vocab_size=248320 if hybrid else 151936,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 6
        if hybrid
        else [],
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_num_value_heads=16,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    return SimpleNamespace(
        _kv_cache_config=lambda: cfg,
        model_id="toy",
        ACTIVATION_VECTORS_PER_TOKEN=40.8 if hybrid else 28.0,
        kv_cache_bytes=lambda tokens, dtype: tokens * 12_288,
    )


@pytest.mark.parametrize("hybrid,vectors,overhead", [(False, 14, 16), (True, 30, 24)])
def test_text_and_media_are_distinct(hybrid, vectors, overhead):
    model = analyzer(hybrid)
    report = SimpleNamespace(
        total_tokens=15000, video_tokens=0, image_tokens=0, audio_tokens=0
    )
    est = estimate_gpu_memory(model, report, weights=100)
    assert est.activation_confidence == "text-calibrated"
    assert est.activation_bytes == 15000 * 4096 * vectors + overhead * 2**20
    fixed = 19_759_104 if hybrid else 0
    assert est.total_bytes == 100 + 15000 * 12_288 + fixed + est.activation_bytes
    for other in (
        15000,
        SimpleNamespace(**(vars(report) | {"image_tokens": 1})),
        SimpleNamespace(**(vars(report) | {"total_tokens": 15017})),
    ):
        assert (
            estimate_gpu_memory(model, other, weights=0).activation_confidence
            == "extrapolated"
        )
    model._kv_cache_config().hidden_size = 4096
    assert not estimate_gpu_memory(model, report, weights=0).activation_overhead_bytes


def test_recurrent_state_once_in_both_budgets(monkeypatch):
    model = analyzer(True)
    assert fixed_state_bytes(model) == 19_759_104
    monkeypatch.setattr("mllm_tokens.fit.model_weights_bytes", lambda *a: 200)
    estimate = estimate_gpu_memory(model, 500, weights=200, new_tokens=10)
    for delta, expected in [(0, 510), (-1, 509)]:
        budget = _gpu_budget(
            model, "toy", estimate.total_bytes + delta, None, "bfloat16", 10
        )
        assert budget["tokens"] == expected
        assert budget["fixed_state_bytes"] == 19_759_104
    del model._kv_cache_config().linear_conv_kernel_dim
    assert fixed_state_bytes(model) is None
