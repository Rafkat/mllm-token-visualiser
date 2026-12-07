# KV-cache estimation

[Documentation index](README.md) · [Project README](../README.md)

How the decoder KV-cache size is estimated for each model family. Per-model layouts (hybrid, sliding-window, shared layers) are described with each model in [Supported models](models.md).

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
