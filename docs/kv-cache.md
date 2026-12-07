# KV-cache estimation

[Documentation index](README.md) · [Project README](../README.md)

How the decoder KV-cache size is estimated for each model family. Per-model layouts (hybrid, sliding-window, shared layers) are described with each model in [Supported models](models.md).

Every report includes the estimate, for the analysed prompt and per token; `--kv-dtype` (`bfloat16` by default, `float16`, `float32`, or `float8`) sets the cache's element size:

```bash
mllm-tokens analyze google/gemma-4-e4b-it examples/assets/image_sample.jpg "Describe." --kv-dtype float8
mllm-tokens compare examples/assets/image_sample.jpg "Describe." -m google/gemma-4-e4b-it -m Qwen/Qwen3-VL-8B-Instruct
```

In Python:

```python
from mllm_tokens import Analyzer, Image, Message, Text

analyzer = Analyzer.from_pretrained("google/gemma-4-e4b-it")
report = analyzer.analyze(
    [Message.user(Image("examples/assets/image_sample.jpg"), Text("Describe."))]
)
print(report.kv_cache_bytes, report.kv_cache_bytes_per_token)
print(report.kv_cache_bytes_by_kind())  # split in proportion to token counts
print(report.metadata["kv_cache"])  # layers, heads, head size, dtype
print(analyzer.kv_cache_bytes(100_000))  # any context length, same layer layout
```

For a conventional decoder transformer, the approximate cache cost per active context position is:

```text
2 × num_hidden_layers × num_key_value_heads × head_dim × dtype_bytes
```

The factor `2` represents keys and values. Query heads are not used because queries are not retained in the KV cache.

Gemma 4 layers differ, so its estimate is summed layer by layer, following `Gemma4TextAttention` and transformers' `DynamicCache`:

- Full-attention layers use `global_head_dim` (512) and, when `attention_k_eq_v` is set, `num_global_key_value_heads`.
- The last `num_kv_shared_layers` layers reuse earlier layers' keys and values and add nothing (E2B: 20 of 35, E4B: 18 of 42).
- Sliding-window layers keep at most `sliding_window - 1` positions.

This matches the bytes held by a real `DynamicCache` exactly: we checked E2B, E4B, 26B-A4B, 31B, and 12B layouts with transformers 5.14.1 and 5.26.0 (and E2B to 31B also with 5.24.1). Because the total no longer grows linearly, `kv_cache_bytes_per_token` is the average over the analysed context, and `kv_cache_bytes_by_kind()` splits the total in proportion to token counts.

## What each family's estimate counts

| Family | Layers counted | Not included |
|---|---|---|
| Qwen3-VL, MiniCPM-o 4.5 | every decoder layer (the formula above) | |
| Qwen3-Omni | the Thinker text decoder | the Talker's generation cache |
| Qwen3.5 / 3.6 / 3.8, WeMM-Video | `full_attention` layers (one in four) | the fixed-size state of the linear-attention layers |
| Qwen4, Qwen3.8-Flash-Next | `indexed_attention` layers, plus the indexer's compressed keys (one per four positions) | the uncompressed indexer tail (fewer than four positions) |
| Gemma 4 | per layer, as above: sliding-window, shared-KV, and full-attention layers | |
| LFM3-Omni | `full_attention` layers, and `sliding_attention` layers up to their 255-position window | the fixed-size state of the `conv` layers |
| Nemotron 3 Nano Omni | attention layers in `hybrid_override_pattern` (6 of 52) | the recurrent Mamba-2 state |

Gemma 4's layouts were checked against a real `DynamicCache`, and the hybrid Qwen3.5, Qwen4, and LFM3-Omni layouts against the cache Transformers builds for a small model with the same layer pattern; details are with each model in [Supported models](models.md). Where layers have windows, the cache stops growing linearly: `fit --memory` therefore asks the adapter for the cache size at each length (`Analyzer.kv_cache_bytes`) rather than dividing by an average per token.

All values are architectural estimates. They exclude model weights, encoder activations, temporary attention buffers, framework overhead, and allocator fragmentation.

