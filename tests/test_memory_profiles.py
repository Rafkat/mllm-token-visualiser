from types import SimpleNamespace

import pytest

from mllm_tokens.adapters.wemm import WeMMVideoAdapter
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


@pytest.mark.parametrize(
    "layout,limit,bytes_per_token,overhead_mib",
    [
        (("lfm3", 2048, 7680, 24, 16, 4, 128, 128000), 6155, 81920, 16),
        (("gemma4_text", 1536, 6144, 35, 8, 1, 256, 262144), 5049, 107520, 0),
        (None, 6156, 106496, 34),
    ],
)
def test_text_profiles_are_bounded(layout, limit, bytes_per_token, overhead_mib):
    model = analyzer(layout is None)
    cfg = model._kv_cache_config()
    if layout is None:
        # Distinguish WeMM from the regular Qwen3.5 text decoder.
        model._adapter = WeMMVideoAdapter("toy", None, SimpleNamespace(text_config=cfg))
    else:
        (
            cfg.model_type,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cfg.vocab_size,
        ) = layout
        if cfg.model_type == "gemma4_text":
            cfg.layer_types = (["sliding_attention"] * 4 + ["full_attention"]) * 7
            cfg.num_kv_shared_layers = 20
            cfg.sliding_window = 512
            del cfg.head_dim
            cfg.per_layer_config = [
                SimpleNamespace(head_dim=dim, num_key_value_heads=1)
                for dim in [256, 256, 256, 256, 512] * 7
            ]
    report = SimpleNamespace(
        total_tokens=limit, video_tokens=0, image_tokens=0, audio_tokens=0
    )
    estimate = estimate_gpu_memory(model, report, weights=10)
    assert estimate.activation_confidence == "text-calibrated"
    assert estimate.activation_bytes == bytes_per_token * limit + overhead_mib * 2**20
    for options in ({"weights_dtype": "float32"}, {"kv_cache_dtype": "float16"}):
        assert not estimate_gpu_memory(
            model, report, weights=10, **options
        ).text_calibrated
    for key, value in (
        ("total_tokens", limit + 1),
        ("audio_tokens", 1),
        ("image_tokens", 1),
        ("video_tokens", 1),
    ):
        other = SimpleNamespace(**(vars(report) | {key: value}))
        assert not estimate_gpu_memory(model, other, weights=10).text_calibrated
    cfg.vocab_size += 1
    assert not estimate_gpu_memory(model, report, weights=10).text_calibrated
